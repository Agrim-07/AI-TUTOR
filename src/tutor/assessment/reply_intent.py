"""Decide whether a message typed while a check question is pending is actually an answer.

Grading a non-answer is worse than useless: it records a wrong verdict and, often, a misconception the
student never had. So before grading, every reply is classified. Deterministic rules come first (fast,
no model, testable):

- MOVE_ON: "next", "skip", "move on", or a topic request ("teach me paging") -> leave the check
  uncounted and do what was asked;
- HELP: "help", "menu" -> explain the options, keep the check open;
- CHATTER: "ok", "hi", "thanks", "lol", a lone "?" -> keep the check open;
- QUESTION_BACK: "what is a TLB?", "can you explain it again?" -> the student is asking, not answering;
- ANSWER: everything else goes to the grader.

The grader then adds a conservative semantic layer (``looks_unrelated`` below): unrelated text counts
as OFF_TOPIC only when the grader says it is not an attempt AND it shares no content word with the
question or lesson, so a real but wrong answer is still graded.

SRP: classification only; the teaching handler decides what to reply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class ReplyKind(StrEnum):
    """What a message typed during a pending check is."""

    ANSWER = "answer"
    MOVE_ON = "move_on"
    HELP = "help"
    CHATTER = "chatter"
    QUESTION_BACK = "question_back"
    OFF_TOPIC = "off_topic"  # decided after the grader's opinion, never by rules alone
    STALE = "stale"  # written before the pending question was shown: never graded


@dataclass(frozen=True)
class ReplyIntent:
    """The classification, plus the topic for a topic request ("teach me paging" -> "paging")."""

    kind: ReplyKind
    topic: str | None = None


NEXT_WORDS = {"next", "next topic", "what next", "continue", "move on", "go on", "next one", "skip"}
NEXT_WORDS |= {"skip this", "skip it", "skip question", "skip the question", "pass", "change topic"}
NEXT_WORDS |= {"another topic", "different topic", "something else", "let's move on", "lets move on"}
HELP_WORDS = {"help", "/help", "menu", "commands", "options", "what can you do", "what can i do", "how does this work"}
CHATTER_WORDS = {
    "ok", "okay", "k", "kk", "hmm", "hm", "hmmm", "lol", "haha", "yes", "no", "yeah", "yep", "nope", "sure",
    "hi", "hello", "hey", "thanks", "thank you", "thx", "ty", "cool", "nice", "wow", "great", "fine",
    "good", "alright", "right", "?", "??", "...", "huh", "what",
}  # fmt: skip
TOPIC_REQUEST = re.compile(
    r"^(?:please\s+|pls\s+|can you\s+|could you\s+|can we\s+|i want to\s+|i'd like to\s+|let'?s\s+)*"
    r"(?:teach(?:\s+me)?|explain|tell\s+me\s+about|study|learn|switch\s+to|go\s+to|move\s+to|jump\s+to)\s+"
    r"(?:about\s+|the\s+topic\s+|topic\s+)?(?P<topic>[^?]{2,80}?)\s*[.!?]*$",
    re.IGNORECASE,
)
# Openers of a question TO the tutor. "Is it ...?" / "Isn't it ...?" are left out on purpose: students
# often phrase a tentative answer that way ("is it because the OS shares the CPU?").
QUESTION_OPENERS = re.compile(
    r"^(?:what|what's|whats|why|how|how's|when|where|who|whom|which|can you|could you|would you|will you|"
    r"do you|does|did|should i|can i|could i|is there|are there|what about|tell me)\b",
    re.IGNORECASE,
)
# "Explain it again", "teach me that": about the pending check, not a new topic -> a request back.
SELF_REFERENCE = re.compile(r"^(?:it|this|that|again|more|the (?:question|answer|gap))\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")
_PLURAL = re.compile(r"(?<=..)(sh|ch|x|ss|z)es$|(?<=[^su])s$")
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "i", "you", "we", "they", "he", "she", "my", "your", "our", "their", "me", "do", "does", "did",
    "not", "no", "yes", "can", "could", "would", "should", "will", "what", "why", "how", "when", "where",
    "which", "who", "about", "like", "just", "very", "really", "there", "here", "have", "has", "had",
}  # fmt: skip


def _normal(text: str) -> str:
    return " ".join(text.lower().strip().strip(" .!").split())


def classify_reply(text: str) -> ReplyIntent:
    """Rule-based classification of one reply typed while a check question is pending."""
    normal = _normal(text)
    if not normal or not any(ch.isalnum() for ch in normal):
        return ReplyIntent(ReplyKind.CHATTER)
    if normal in NEXT_WORDS:
        return ReplyIntent(ReplyKind.MOVE_ON)
    if normal in HELP_WORDS:
        return ReplyIntent(ReplyKind.HELP)
    if normal in CHATTER_WORDS:
        return ReplyIntent(ReplyKind.CHATTER)
    if match := TOPIC_REQUEST.match(text.strip()):
        if SELF_REFERENCE.match(match.group("topic")):
            return ReplyIntent(ReplyKind.QUESTION_BACK)
        return ReplyIntent(ReplyKind.MOVE_ON, topic=match.group("topic").strip())
    if text.strip().endswith("?") and QUESTION_OPENERS.match(normal):
        return ReplyIntent(ReplyKind.QUESTION_BACK)
    return ReplyIntent(ReplyKind.ANSWER)


def content_words(text: str) -> set[str]:
    """Lower-case content words with a crude plural/suffix trim, for overlap checks."""
    words = set()
    for word in _WORD.findall(text.lower()):
        if word in STOPWORDS or len(word) < 3:
            continue
        word = _PLURAL.sub(lambda m: m.group(1) or "", word)  # 'moves' -> 'move', 'crashes' -> 'crash'; 'process' stays
        words.add(word[:6])  # 'conflicts'/'conflicting' -> 'confli'; 'processes' -> 'proces'
    return words


def looks_unrelated(answer: str, *context: str) -> bool:
    """True if the answer shares no content word with the question, rubric or lesson text."""
    mine = content_words(answer)
    if not mine:
        return True
    theirs: set[str] = set()
    for text in context:
        theirs |= content_words(text)
    return not (mine & theirs)
