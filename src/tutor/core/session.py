"""Session handling: continuous saving, inactivity-based session boundaries, per-user timezone.

A returning user starts a NEW session after `inactivity_minutes` of silence; nothing is lost
either way, and an explicit "wind up" is never required to preserve work.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tutor.domain.models import DEFAULT_TIMEZONE, UserSettings

logger = logging.getLogger(__name__)


def user_zone(settings: UserSettings) -> ZoneInfo:
    """The user's timezone, falling back to Asia/Kolkata if the stored name is invalid."""
    try:
        return ZoneInfo(settings.timezone)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("invalid timezone in user settings; using default")
        return ZoneInfo(DEFAULT_TIMEZONE)


def local_today(settings: UserSettings, now: datetime) -> date:
    """Today's date in the user's own timezone (drives plans and 'days left')."""
    return now.astimezone(user_zone(settings)).date()


def is_new_session(settings: UserSettings, now: datetime) -> bool:
    """True for a first visit or after the user's inactivity threshold."""
    if settings.last_active_at is None:
        return True
    return now - settings.last_active_at >= timedelta(minutes=settings.inactivity_minutes)


def touch(settings: UserSettings, now: datetime) -> bool:
    """Record activity; return True if this message starts a new session."""
    new_session = is_new_session(settings, now)
    if new_session:
        settings.session_no += 1
    settings.last_active_at = now
    return new_session
