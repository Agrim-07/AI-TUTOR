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

## Update, 19 Dec: paraphrase leniency (item 2)

**Goal:** accept synonyms and paraphrases of the required ideas (for example "clash" for "conflict")
without over-crediting partial or wrong answers.

**Eval set:** 11 new answers in four new cases (`race-clash-synonym`, `paging-paraphrase`,
`cache-everyday-words`, `starvation-paraphrase`). Each case has a full answer in different words, a
partial one, and in three cases a wrong answer that sounds related. The set now has 25 answers.

**What changed in the grader:**

- The prompt asks for meaning in any wording (synonyms, paraphrase, analogies, examples). The examples
  in the prompt are deliberately not taken from the eval set.
- A named misconception is kept only if the model quotes the student's own words that state it, the
  quote is really in the answer, and it is not the same words that earned credit. The live 3B model had
  named "oldest action is undone first" for an answer that said the opposite.
- The grader can flag `not_an_answer` (item 1).

**Results (llama3.2:3b, small tier, temperature 0.1, same 25 answers):**

| Grader | Original 14 | New paraphrase 11 | Total |
|---|---|---|---|
| Before (one run) | 9/14 | 5/11 | **14/25 (56%)** |
| After (three runs) | 8, 8, 9 /14 | 7, 7, 7 /11 | **15, 15, 16 /25 (60–64%)** |

- **Honest reading:** a small gain, mostly on the paraphrase cases. With 25 answers, one answer is
  4 points, so the change is near run-to-run noise. On the original 14 the result is flat.
- **The user's own example now passes:** "the two threads would clash over the counter" was
  "misunderstood" before and is "partly understood" (correct) in all three runs.
- **Tried and rejected:** a second "re-check" pass on ideas the first pass missed. It over-credited:
  a partial answer became "understood" and a wrong one "partly understood". It scored 13/25 with a
  strict re-check prompt, worse than without it. It is not in the code.
- **Remaining errors** are mostly answers one level off, in both directions. A 3B judge is the limit
  here. The next steps are a larger eval set and a stronger assessor model when hardware or Bedrock
  allows: on Bedrock the `assessor` role uses `BEDROCK_FAST_MODEL_ID`, with no code change.

**Also fixed while measuring:**

- Ollama calls now cap output at `LLM_MAX_OUTPUT_TOKENS` (default 2048). Without the cap, JSON mode
  sometimes made the 3B model emit whitespace until the context was full, which stalled two eval
  runs for over 8 minutes.
- `scripts/eval_grader.py` now counts a failed model call as a wrong answer and keeps going.

## 20 Dec: replies, evidence and misconceptions

- **Only a reply to the pending question is graded.** Each question carries an id. The web page and the
  Telegram channel say which question a message replies to. Anything written earlier is refused, nothing
  is recorded, and the question is shown again. One user's turns run one at a time.
- **Evidence goes to the idea it shows.** Live case: "Register A will move to Register C" was credited to
  "the instruction set defines how the microprocessor performs operations". Credit now moves to an
  uncredited idea that shares at least 2 more content words with the quote. It is moved, never added.
- **A misconception needs a word-for-word quote** from the same answer, sharing a content word with the
  misconception it supports.
- **Measured:** old and new rules on the same recorded llama3.2:3b outputs (default tier), two rounds:
  16/25 and 17/25 under both. The rules fix the live cases; they do not make the grader more accurate.
- **Still open:** with a single required idea, or a paraphrase that shares no words with any idea, a
  quote that does not fit can still earn credit.

## 20 Dec: each idea graded on its own, with an evidence fit check

**Live case:** "Register A will move to Register C instead of Register B" earned credit for "the
instruction set defines how the microprocessor performs operations". The two ideas it does show were
marked missing.

**The grader now:**

1. One call judges the whole rubric and looks for misconceptions, as before.
2. Each idea that call did not credit is checked in a call of its own, which sees only that idea.
3. A quote counts only if it fits its idea about as well as the rubric idea it fits best (embedding
   similarity, tolerance 0.07). Without embeddings, step 2 is skipped.

**New measurements:** verdict accuracy alone can hide this bug, so partial answers now list the ideas they
show (`shows`), and `eval_grader.py` reports ideas wrongly credited and missed. The MOV answer is in the
set (26 answers). `grading_holdout.json` has 15 more answers, written after the rule and its tolerance
were fixed. It is no longer unseen: use new answers to judge the next change.

**Results (llama3.2:3b, default tier, three runs each):**

| | Before | After |
|---|---|---|
| Main set, verdicts | 17, 17, 16 /26 | **19, 20, 19 /26** |
| Main set, ideas right | 43, 43, 42 /53 | 43, 45, 43 /53 |
| Main set, ideas wrongly credited | 1, 2, 2 | **5, 4, 5 (worse)** |
| Main set, ideas missed | 9, 8, 9 | 5, 4, 5 |
| Main set, wrong answers caught | 6, 6, 6 /7 | **5, 5, 5 /7 (worse)** |
| Held-out set, verdicts | 8, 9, 9 /15 | **13, 13, 13 /15** |
| Held-out set, ideas right | 26, 27, 27 /33 | 31, 31, 30 /33 |
| MOV answer, ideas credited | none | the right two, 3 of 3 runs |

- **Cost:** the grader is more generous. "The OS keeps sliding processes together to close the gaps" is
  wrong and is now "partly understood". "Undo removes your first action first" was already "partly
  understood" and now often passes as "understood".
- **Time:** about 5 s per answer (median, models loaded), up from about 4 s.
- **Tried and rejected:** a fixed similarity threshold (0.5 to 0.7) lost more good paraphrases than it
  removed bad credit. Single-idea calls without the fit check credited 14 ideas wrongly. Skipping step 2
  after a confirmed misconception changed nothing.
- **Known limits:** the fit check compares ideas within one rubric, so it cannot help when there is only one
  required idea. It also cannot tell a statement from its opposite. Both sets are small and were labelled
  by the same author who wrote the rule.
