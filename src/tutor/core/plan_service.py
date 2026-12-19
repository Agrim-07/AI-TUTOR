"""Study-plan use case: aggregate concepts + mastery into topics, plan, persist."""

from __future__ import annotations

from collections import OrderedDict
from datetime import date

from tutor.analysis.deep_analysis import topic_key
from tutor.domain.models import Concept, ProgressStatus, SubjectRef, UserProfile
from tutor.planning.planner import PlanTopic, StudyPlan, build_plan
from tutor.repositories.base import ArtifactRepository, ConceptRepository, MasteryRepository

PLAN_KIND = "plan"
DEFAULT_TOPIC_MINUTES = 40
DEFAULT_DAILY_MINUTES = 60
DEFAULT_HORIZON_DAYS = 30


class PlanService:
    """Builds and stores the plan for the active subject."""

    def __init__(self, concepts: ConceptRepository, mastery: MasteryRepository, artifacts: ArtifactRepository) -> None:
        self._concepts = concepts
        self._mastery = mastery
        self._artifacts = artifacts

    def build(self, ref: SubjectRef, profile: UserProfile, today: date) -> StudyPlan:
        """Rebuild the plan from current concepts and mastery, and save it."""
        deadline = (
            date.fromisoformat(profile.deadline)
            if profile.deadline
            else date.fromordinal(today.toordinal() + DEFAULT_HORIZON_DAYS)
        )
        plan = build_plan(self._topics(ref), today, deadline, profile.daily_minutes or DEFAULT_DAILY_MINUTES)
        self._artifacts.save(ref, PLAN_KIND, plan.to_dict())
        return plan

    def next_topic(self, ref: SubjectRef, profile: UserProfile, today: date) -> tuple[str, str] | None:
        """Return (topic key, title) of the first planned topic with untaught concepts."""
        untaught = self._untaught_topics(ref)
        for day in self.build(ref, profile, today).days:
            for item in day.items:
                if item.kind != "revise" and item.topic_key in untaught:
                    return item.topic_key, untaught[item.topic_key]
        return None

    def _untaught_topics(self, ref: SubjectRef) -> dict[str, str]:
        progress = {m.concept_id: m.progress for m in self._mastery.for_subject(ref)}
        return {
            topic_key(c): c.topic
            for c in self._concepts.list(ref)
            if progress.get(c.concept_id, ProgressStatus.NOT_STARTED) is ProgressStatus.NOT_STARTED
        }

    def _topics(self, ref: SubjectRef) -> list[PlanTopic]:
        records = {m.concept_id: m for m in self._mastery.for_subject(ref)}
        grouped: OrderedDict[str, list[Concept]] = OrderedDict()
        for concept in self._concepts.list(ref):
            grouped.setdefault(topic_key(concept), []).append(concept)
        topics = []
        for key, members in grouped.items():
            scores = [records[c.concept_id].score if c.concept_id in records else 0.0 for c in members]
            minutes = sum(c.est_minutes for c in members) or DEFAULT_TOPIC_MINUTES
            topics.append(
                PlanTopic(
                    key=key,
                    unit=members[0].unit,
                    title=members[0].topic,
                    weightage=sum(c.weightage for c in members),
                    minutes=minutes,
                    prerequisites=tuple(sorted({p for c in members for p in c.prerequisites})),
                    mastery=sum(scores) / len(scores),
                    attempted=any(c.concept_id in records and records[c.concept_id].attempts for c in members),
                )
            )
        return topics
