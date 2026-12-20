"""TelegramAdapter: the Telegram transport (python-telegram-bot 22, long polling).

Long polling needs no public URL, so the bot works from this laptop. It runs as its own process
(``python -m tutor.channels.telegram``) and shares the tutor core's code and database with the web app.

Security and privacy:
- The token comes only from TELEGRAM_BOT_TOKEN in .env (SecretStr); it is never logged, and the log
  formatter redacts it from library log lines (Bot API URLs contain it).
- Optional allowlist (TELEGRAM_ALLOWED_USER_IDS): a bot is public and runs on this machine's models.
- Messages and files pass through Telegram's servers (stated in docs/PRIVACY.md); they are stored
  locally per user like web uploads, and never used for training.
- Uploaded content is untrusted data: it takes the same ingest path as web uploads.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from telegram import InputFile, KeyboardButton, ReplyKeyboardMarkup, ReplyKeyboardRemove, Update
from telegram.constants import ChatAction
from telegram.error import Conflict, NetworkError, TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from tutor.channels.base import ChannelAdapter, TutorPort
from tutor.channels.telegram.bridge import EXPORT_COMMANDS, HELP_TEXT, ChatLog, ChatMessage, TelegramBridge

logger = logging.getLogger(__name__)
MAX_RETRY_SECONDS = 30.0
NO_BUTTONS = ReplyKeyboardRemove()  # sent with every message without buttons: Telegram keeps old ones otherwise
NOT_ALLOWED = "Sorry, this tutor bot is private. Ask its owner to add your Telegram user id: {user_id}"


class TelegramAdapter(ChannelAdapter):
    """Receives Telegram updates by long polling and answers through the TelegramBridge."""

    def __init__(self, tutor: TutorPort, token: str, bridge: TelegramBridge) -> None:
        super().__init__(tutor)
        self._bridge = bridge
        self._log = ChatLog()
        self._app = Application.builder().token(token).build()
        self._app.add_handler(CommandHandler("start", self._on_start))
        self._app.add_handler(CommandHandler("help", self._on_help))
        self._app.add_handler(CommandHandler("whoami", self._on_whoami))
        self._app.add_handler(CommandHandler(list(EXPORT_COMMANDS), self._on_export))
        self._app.add_handler(MessageHandler(filters.Document.ALL | filters.PHOTO, self._on_file))
        self._app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self._on_text))
        self._app.add_error_handler(self._on_error)

    async def start(self) -> None:
        """Connect and start long polling (returns once polling runs in the background).

        Network errors are retried for as long as it takes, so a slow connection at startup cannot kill
        the bot. A rejected token raises InvalidToken. Of the messages sent while the bot was off, only the newest
        is answered: ten impatient /start taps should not produce ten greetings.
        """
        delay = 2.0
        while True:
            try:
                await self._app.initialize()
                with contextlib.suppress(Conflict):  # another poller: reported by _on_polling_error below
                    await self._app.bot.get_updates(offset=-1, timeout=0)  # forgets all but the newest
                break
            except NetworkError as exc:
                logger.warning("cannot reach Telegram (%s); retrying in %.0f s", type(exc).__name__, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, MAX_RETRY_SECONDS)
        await self._app.start()
        await self._app.updater.start_polling(
            allowed_updates=[Update.MESSAGE],  # not edits: an edited old answer is not a new answer
            bootstrap_retries=-1,
            error_callback=self._on_polling_error,
        )
        logger.info("telegram bot polling as @%s", self._app.bot.username)

    async def stop(self) -> None:
        """Stop polling and release the HTTP client."""
        if self._app.updater and self._app.updater.running:
            await self._app.updater.stop()
        if self._app.running:
            await self._app.stop()
        await self._app.shutdown()

    # ------------------------------------------------------------------ handlers

    async def _on_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._guard(update, context):
            await self._reply_to_text(update, "")

    async def _on_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._guard(update, context):
            await update.effective_message.reply_text(HELP_TEXT, reply_markup=NO_BUTTONS)

    async def _on_whoami(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        # Works for everyone (no allowlist check): the owner needs this id for TELEGRAM_ALLOWED_USER_IDS.
        if update.effective_user and update.effective_message:
            await update.effective_message.reply_text(
                f"Your Telegram user id: {update.effective_user.id}", reply_markup=NO_BUTTONS
            )

    async def _on_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._guard(update, context):
            await self._reply_to_text(update, update.effective_message.text or "")

    async def _reply_to_text(self, update: Update, text: str) -> None:
        message = update.effective_message
        reply_to = self._log.replies_to(update.effective_chat.id, message.message_id)
        answer = await self._bridge.on_text(update.effective_user.id, text, reply_to=reply_to, sent_at=message.date)
        await self._send(update, answer)

    async def _on_file(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update, context):
            return
        message = update.effective_message
        if message.document:
            source, filename = message.document, message.document.file_name or "upload"
        else:
            source, filename = message.photo[-1], "photo.jpg"  # largest size Telegram offers
        if self._bridge.upload_too_large(source.file_size):
            await message.reply_text(
                f"That file is too large (max {self._bridge.max_upload_mb} MB).", reply_markup=NO_BUTTONS
            )
            return
        data = bytes(await (await source.get_file()).download_as_bytearray())
        await self._send(update, await self._bridge.on_file(update.effective_user.id, filename, data))

    async def _on_export(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._guard(update, context):
            return
        command = (update.effective_message.text or "").split()[0].lstrip("/").split("@")[0].lower()
        exported = self._bridge.export(update.effective_user.id, command)
        if exported is None:
            await update.effective_message.reply_text(
                "Nothing to export yet for this subject.", reply_markup=NO_BUTTONS
            )
            return
        await update.effective_message.reply_document(
            InputFile(exported.data, filename=exported.filename), reply_markup=NO_BUTTONS
        )

    @staticmethod
    def _on_polling_error(exc: TelegramError) -> None:
        # python-telegram-bot keeps retrying by itself; say what to do when a retry cannot help.
        if isinstance(exc, Conflict):
            logger.error("another process is polling with this bot token; stop it (only one bot may run per token)")
        else:
            logger.warning("telegram polling error: %s; retrying", type(exc).__name__)

    async def _on_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        # Log the type only: error text may echo user content.
        logger.error("telegram handler failed: %s", type(context.error).__name__)
        if isinstance(update, Update) and update.effective_message:
            await update.effective_message.reply_text(
                "Something went wrong on my side. Please try again.", reply_markup=NO_BUTTONS
            )

    # ------------------------------------------------------------------ helpers

    async def _guard(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
        user = update.effective_user
        if user is None or update.effective_message is None:
            return False
        if not self._bridge.is_allowed(user.id):
            await update.effective_message.reply_text(NOT_ALLOWED.format(user_id=user.id), reply_markup=NO_BUTTONS)
            return False
        if not self._log.first_time(update.effective_chat.id, update.effective_message.message_id):
            logger.warning("ignored a repeated telegram update")
            return False
        await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
        return True

    async def _send(self, update: Update, messages: list[ChatMessage]) -> None:
        markup: Any = NO_BUTTONS
        for message in messages:
            if message.buttons:
                rows = [[KeyboardButton(label)] for label in message.buttons]
                markup = ReplyKeyboardMarkup(rows, resize_keyboard=True, one_time_keyboard=True)
            sent = await update.effective_message.reply_text(message.text or "…", reply_markup=markup)
            markup = None if message.buttons or markup is None else NO_BUTTONS  # keep buttons this turn just showed
            if message.question_id:
                self._log.question_shown(update.effective_chat.id, sent.message_id, message.question_id)
