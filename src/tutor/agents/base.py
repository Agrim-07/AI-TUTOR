"""Common agent interface. Orchestration (graph/flow) lives in tutor.orchestration, not here."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentInput:
    """What an agent receives: the user, the task and structured context."""

    user_id: str
    task: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentOutput:
    """What an agent returns: text plus structured data for the next agent."""

    text: str
    data: dict[str, Any] = field(default_factory=dict)


class Agent(ABC):
    """Router/Planner, Researcher, Writer, Assessor, Verifier, Presenter all implement this.

    SRP: each agent does one job; the orchestrator decides the order.
    """

    name: str

    @abstractmethod
    async def run(self, request: AgentInput) -> AgentOutput:
        """Perform this agent's single job."""
