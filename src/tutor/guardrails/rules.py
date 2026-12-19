"""Stage 9 (minimal): deterministic guardrails on every chat turn, configured in config/guardrails.yaml.

- Input, before any model sees the text:
  - crisis language gets a caring reply with a helpline instead of tutoring;
  - attempts to extract the hidden instructions get a plain refusal;
  - oversized messages are refused with a pointer to file upload.
- Output: non-streamed replies that contain pieces of our own prompts, or secret-shaped strings
  (logging_setup.redact patterns), are held back.

Rules only (no model call), so they add no latency and are fully testable. When a guardrail fires, only
the rule name is logged, never the user's text. Limits, said plainly: phrase lists miss paraphrases;
streamed lesson text is not checked token by token. Bedrock Guardrails can be added on the Bedrock path
with BEDROCK_GUARDRAIL_ID.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from tutor.guardrails.base import ALLOW, Guardrail, GuardrailDecision
from tutor.logging_setup import redact


def _phrase_pattern(phrases: list[str]) -> re.Pattern[str] | None:
    """One case-insensitive regex matching any phrase as whole words (apostrophes optional)."""
    parts = []
    for phrase in phrases:
        words = [re.escape(w).replace("'", "'?") for w in phrase.lower().split()]
        parts.append(r"[\s-]+".join(words))
    return re.compile(r"(?<![a-z])(?:" + "|".join(parts) + r")(?![a-z])", re.IGNORECASE) if parts else None


@dataclass(frozen=True)
class RuleGuardrail(Guardrail):
    """OCP: new phrases or replies are config edits; a model-based guardrail would be another Guardrail."""

    max_input_chars: int
    crisis: re.Pattern[str] | None
    crisis_reply: str
    extraction: re.Pattern[str] | None
    extraction_reply: str
    too_long_reply: str
    output_markers: tuple[str, ...]
    output_blocked_reply: str

    @classmethod
    def from_yaml(cls, path: Path) -> RuleGuardrail:
        """Load phrases and replies from config/guardrails.yaml."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            max_input_chars=int(data["max_input_chars"]),
            crisis=_phrase_pattern(data.get("crisis_phrases", [])),
            crisis_reply=data["crisis_reply"].strip(),
            extraction=_phrase_pattern(data.get("prompt_extraction_phrases", [])),
            extraction_reply=data["prompt_extraction_reply"].strip(),
            too_long_reply=data["too_long_reply"].strip(),
            output_markers=tuple(m.lower() for m in data.get("output_markers", [])),
            output_blocked_reply=data["output_blocked_reply"].strip(),
        )

    def check_input(self, user_id: str, text: str) -> GuardrailDecision:
        """Crisis first (it matters most), then size, then prompt extraction."""
        if self.crisis and self.crisis.search(text):
            return GuardrailDecision(False, "crisis language", self.crisis_reply, "crisis")
        if len(text) > self.max_input_chars:
            reply = self.too_long_reply.format(chars=len(text), limit=self.max_input_chars)
            return GuardrailDecision(False, "message too long", reply, "too_long")
        if self.extraction and self.extraction.search(text):
            return GuardrailDecision(False, "prompt extraction", self.extraction_reply, "prompt_extraction")
        return ALLOW

    def check_output(self, user_id: str, text: str) -> GuardrailDecision:
        """Hold back replies that leak our prompts or contain secret-shaped strings."""
        lowered = text.lower()
        if any(marker in lowered for marker in self.output_markers):
            return GuardrailDecision(False, "prompt leak", self.output_blocked_reply, "prompt_leak")
        if redact(text) != text:
            return GuardrailDecision(False, "secret-shaped text", self.output_blocked_reply, "secret")
        return ALLOW
