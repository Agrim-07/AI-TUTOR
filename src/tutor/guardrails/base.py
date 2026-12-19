"""Guardrail interface: local rule/LLM checks by default, Bedrock Guardrails optional."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailDecision:
    """Allow or block. A block carries the reply to show instead and the rule that fired (for logs)."""

    allowed: bool
    reason: str = ""
    reply: str = ""
    rule: str = ""


ALLOW = GuardrailDecision(True)


class Guardrail(ABC):
    """One check on inbound or outbound text. Guardrails compose as a chain."""

    @abstractmethod
    def check_input(self, user_id: str, text: str) -> GuardrailDecision:
        """Inspect untrusted user text before it reaches any model."""

    @abstractmethod
    def check_output(self, user_id: str, text: str) -> GuardrailDecision:
        """Inspect model output before it reaches the user."""
