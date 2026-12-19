# Grader comparison: llama3.2:3b vs llama3.1:8b as the assessor

Run on 19 Dec 2026 with `scripts/eval_grader.py --tier small --assessor-model <model>`.

- **Eval set:** `tests/eval/grading_cases.json`, 14 hand-labelled answers across 5 questions.
- **Machine:** RTX 3050 Laptop (4 GB VRAM), 15.7 GB RAM.
- **Fairness:** every other model was unloaded before each run. Only the assessor model changed; the
  rubric, the evidence check in code and the verdict rules were identical.

| | llama3.2:3b (current default) | llama3.1:8b |
|---|---|---|
| Accuracy | **11/14 (79%)** | 10/14 (71%) |
| Median latency per answer (warm) | **2.2 s** | 11.7 s (5.3× slower) |
| Slowest answer | 4.0 s | 13.1 s |
| First call, including model load | 9.2 s | 21.3 s |
| Loaded size / share in VRAM | 2.95 GB / 2.22 GB (75% on GPU) | 5.5 GB / 2.15 GB (**61% on CPU**) |
| Free system RAM, before → after the run | 6.4 → 4.5 GB | 5.9 → **2.5 GB** |

## Where each model was wrong

| Case | Expected | llama3.2:3b | llama3.1:8b |
|---|---|---|---|
| lifo-undo (partial answer) | partly understood | understood | understood |
| os-memory-live-miss (full answer) | understood | partly understood | partly understood |
| os-memory-live-miss (partial answer) | partly understood | misunderstood | misunderstood |
| fcfs-waiting (partial answer) | partly understood | ✓ | understood |

**Three of the four errors are shared by both models.** This points at the rubric for those questions,
or at how strictly code checks the quoted evidence, rather than at model size.

## Recommendation for the demo: keep llama3.2:3b

The 8B model scored lower on this set and was more than five times slower per answer. It also does not
fit the 4 GB GPU: most of it runs on the CPU and leaves about 2.5 GB of free RAM. In a real session the
writer (qwen2.5:7b) must also stay loaded, which would push the machine into swapping. A check question
that takes more than 10 seconds to grade would also hurt the demo.

**The default has not been changed.** `config/model_router.yaml` still maps `assessor` to
`llama3.2:3b`.

## Caveats

- The set has only 14 answers, so one answer is 7 percentage points. Neither result is statistically
  strong.
- Each model ran once, at temperature 0.
- The next accuracy step is to grow the eval set and revisit the shared misses (rubric wording and the
  evidence-overlap threshold), not to use a bigger model. P16 (Learning Detective) stays gated on this.
- `llama3.1:8b` stays on disk (4.9 GB). Remove it with `ollama rm llama3.1:8b` if you don't need it.
