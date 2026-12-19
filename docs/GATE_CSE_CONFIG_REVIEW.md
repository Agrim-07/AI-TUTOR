# GATE CSE config review (config/exams/gate_cse.yaml)

Compared on 19 Dec 2026 against the official GATE 2026 syllabus PDFs published by the organising
institute (IIT Guwahati):

- CS paper: https://gate2026.iitg.ac.in/doc/GATE2026_Syllabus/CS_2026_Syllabus.pdf
- General Aptitude: https://gate2026.iitg.ac.in/doc/GATE2026_Syllabus/GA_2026_Syllabus.pdf
  (linked from https://gate2026.iitg.ac.in/exam-papers-and-syllabus.html)

Text was extracted from the PDFs locally. **The config has not been changed.** Gaps are listed for a
decision. Nothing below is from memory.

## Summary

All 10 technical sections of the official syllabus are present. The gaps are mostly sub-items that were
condensed away. General Aptitude is the most out of date: the official document has four areas, and the
config merges two of them and leaves out several topics.

## Gaps by section

| Section | Official wording the config is missing | Config today |
|---|---|---|
| Engineering Mathematics: Discrete | "partial orders and lattices", "Monoids" | sets relations and functions; groups |
| Engineering Mathematics: Discrete | Graphs: "connectivity, matching, colouring" | graphs (no sub-items) |
| Engineering Mathematics: Discrete | Combinatorics: "counting, recurrence relations, generating functions" | combinatorics (no sub-items) |
| Engineering Mathematics: Probability | "Uniform, normal, exponential, Poisson and binomial distributions"; "Mean, median, mode and standard deviation" | "distributions" (generic); no descriptive statistics |
| Digital Logic | "(fixed and floating point)" under number representations | not stated |
| Compiler Design | Data flow analyses: "constant propagation, liveness analysis, common sub expression elimination" | "Local optimisation and data flow analyses" (no sub-items) |
| General Aptitude: Verbal | "Narrative sequencing"; grammar detail (tenses, articles, adjectives, prepositions, conjunctions, verb-noun agreement); "idioms, and phrases in context" | grammar, vocabulary, reading comprehension |
| General Aptitude: Quantitative | "Numerical computation and estimation" (powers, exponents and logarithms, series); "Mensuration and geometry"; "Elementary statistics and probability"; data graphs, 2-D and 3-D plots, maps and tables | data interpretation; ratios and percentages; permutations and combinations |
| General Aptitude: Analytical | "Logic: deduction and induction, Analogy, Numerical relations and reasoning" | merged into "Analytical and spatial aptitude" (no sub-items) |
| General Aptitude: Spatial | "Transformation of shapes: translation, rotation, scaling, mirroring, assembling, and grouping"; "paper folding, cutting, and patterns in 2 and 3 dimensions" | merged into the above (no sub-items) |

Sections with no gaps: Computer Organization and Architecture, Programming and Data Structures,
Algorithms, Theory of Computation, Operating System, Databases, Computer Networks. These match the
official topic list; only the grouping or wording differs slightly.

## The "paging" example

The official Operating System section says "Memory management and virtual memory" and **does not name
paging** (or segmentation, TLB or page replacement). So the config is not missing an official topic
here. The problem was matching: the learner's word "paging" didn't match the syllabus wording. The new
topic-picker fallback (item 1) now maps "paging" to "Memory management and virtual memory". I'll only
add paging as a sub-item if you approve it as a **non-official** "commonly examined" label with its own
provenance.

## Items the syllabus PDF does not cover (still unverified in the config)

- `pattern` (65 questions, 100 marks, MCQ, MSQ and NAT, negative-marking fractions): this comes from
  the information brochure, not the syllabus PDF. I have not verified it here.
- `weight_hint` per section: these are indicative values from public paper analyses, **not official**.
  They are labelled as such in the file, and Stage 6 PYQ frequencies will replace them.

## Decision needed

1. Align `gate_cse.yaml` sub-items to the official wording above (mechanical, no invented content)?
2. Split General Aptitude into its four official areas?
3. Add non-official "commonly examined" sub-items such as paging, with a distinct provenance label?
