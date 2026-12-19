"""PYQ and Solutions PDF content for the active subject (spec: grouped by unit and topic, with source tags).

Only questions mapped IN SCOPE of the target syllabus appear; the 'not in this syllabus' list is never
printed. Near-identical questions appear once, with every paper/year they came from (frequency).
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass

from tutor.domain.models import (
    Concept,
    Provenance,
    ProvenanceKind,
    PYQMatch,
    PYQPaper,
    PYQuestion,
    SubjectRef,
)
from tutor.rendering.base import DocSection
from tutor.repositories.base import ConceptRepository, PYQRepository

PYQ_EMPTY = "No mapped questions yet. Upload a question paper (📎), review it, then press 'Map these questions'."
SOLUTIONS_EMPTY = "No solutions yet. Map your questions, then type 'solutions'."


@dataclass(frozen=True)
class _Group:
    """One de-duplicated question with every place it was asked."""

    text: str
    concept_id: str
    occurrences: list[tuple[PYQuestion, PYQPaper | None]]

    @property
    def marks(self) -> list[int]:
        return sorted({q.marks for q, _ in self.occurrences if q.marks})


class PYQDocuments:
    """Builds DocSections for the PYQ and Solutions PDFs (SRP: content only, no rendering)."""

    def __init__(self, pyqs: PYQRepository, concepts: ConceptRepository, solution_label: str) -> None:
        self._pyqs = pyqs
        self._concepts = concepts
        self._label = solution_label

    def pyq_sections(self, ref: SubjectRef) -> list[DocSection]:
        """Frequency summary, then unit > topic > questions with source tags."""
        groups, concepts, excluded = self._groups(ref)
        if not groups:
            return [DocSection("", PYQ_EMPTY)]
        papers = {p for g in groups.values() for _, p in g.occurrences if p}
        asked = sum(len(g.occurrences) for g in groups.values())
        intro = (
            f"{asked} question(s) from {len(papers)} paper(s) fall within the {ref.subject_code} syllabus; "
            f"repeats across papers and years are listed once with every source. {excluded} question(s) outside "
            "this syllabus are left out (type 'not in syllabus' in chat to review them)."
        )
        counts: Counter[str] = Counter()
        for group in groups.values():
            concept = concepts[group.concept_id]
            counts[f"{concept.unit} > {concept.topic}"] += len(group.occurrences)
        ranking = "\n".join(f"- {name}: asked {_times(n)}" for name, n in counts.most_common())
        sections = [DocSection("How often each topic was asked", f"{intro}\n\n{ranking}")]
        for unit, topics in self._by_unit_topic(groups, concepts).items():
            children = []
            for topic, members in topics.items():
                body = "\n".join(_question_line(group) for group in members)
                provenance = Provenance(ProvenanceKind.USER_MATERIAL, title="your uploaded question papers")
                total = sum(len(g.occurrences) for g in members)
                children.append(DocSection(f"{topic} (asked {_times(total)})", body, provenance))
            sections.append(DocSection(unit, "", children=children))
        return sections

    def solution_sections(self, ref: SubjectRef) -> list[DocSection]:
        """Unit > topic > one answer per (question, marks)."""
        groups, concepts, _ = self._groups(ref)
        solutions = self._pyqs.solutions(ref)
        if not groups:
            return [DocSection("", SOLUTIONS_EMPTY)]
        sections = []
        for unit, topics in self._by_unit_topic(groups, concepts).items():
            children = []
            for topic, members in topics.items():
                answers = []
                for group_id, group in ((self._group_id(g), g) for g in members):
                    for marks in group.marks or [0]:
                        solution = solutions.get((group_id, marks))
                        heading = f"Q. {group.text} [{marks} marks]" if marks else f"Q. {group.text} [marks needed]"
                        if solution is None:
                            note = (
                                "Marks needed: reply 'marks <number>: <marks>' in chat."
                                if not marks
                                else ("Not written yet: type 'solutions' in chat.")
                            )
                            answers.append(DocSection(heading, note))
                            continue
                        provenance = Provenance(
                            ProvenanceKind.MODEL_ONLY, title=f"written by {solution.model_id} | {self._label}"
                        )
                        answers.append(DocSection(heading, solution.content, provenance))
                children.append(DocSection(topic, "", children=answers))
            sections.append(DocSection(unit, "", children=children))
        return sections

    # ------------------------------------------------------------------ grouping

    def _groups(self, ref: SubjectRef) -> tuple[dict[int, _Group], dict[str, Concept], int]:
        concepts = {c.concept_id: c for c in self._concepts.list(ref)}
        papers = {p.paper_id: p for p in self._pyqs.papers(ref)}
        grouped: dict[int, list[PYQuestion]] = defaultdict(list)
        excluded = 0
        for question in self._pyqs.questions(ref):
            if question.match is PYQMatch.NOT_IN_SYLLABUS:
                excluded += 1
            if question.match is not PYQMatch.IN_SCOPE or question.concept_id not in concepts:
                continue
            grouped[question.group_id or question.question_id or 0].append(question)
        groups = {
            gid: _Group(qs[0].text, qs[0].concept_id or "", [(q, papers.get(q.paper_id)) for q in qs])
            for gid, qs in grouped.items()
        }
        return groups, concepts, excluded

    def _by_unit_topic(
        self, groups: dict[int, _Group], concepts: dict[str, Concept]
    ) -> OrderedDict[str, OrderedDict[str, list[_Group]]]:
        """Syllabus order of units and topics (the concept list order)."""
        order = {cid: i for i, cid in enumerate(concepts)}
        out: OrderedDict[str, OrderedDict[str, list[_Group]]] = OrderedDict()
        for group in sorted(groups.values(), key=lambda g: order.get(g.concept_id, 0)):
            concept = concepts[group.concept_id]
            out.setdefault(concept.unit, OrderedDict()).setdefault(concept.topic, []).append(group)
        return out

    @staticmethod
    def _group_id(group: _Group) -> int:
        first = group.occurrences[0][0]
        return first.group_id or first.question_id or 0


def _question_line(group: _Group) -> str:
    sources = "; ".join(
        f"{paper.tag if paper else 'unknown paper'} Q{question.number}"
        + (f", {question.marks} marks" if question.marks else "")
        for question, paper in group.occurrences
    )
    repeat = f" (asked {_times(len(group.occurrences))})" if len(group.occurrences) > 1 else ""
    return f"- {group.text}{repeat}\n  [{sources}]"


def _times(count: int) -> str:
    return "once" if count == 1 else f"{count} times"
