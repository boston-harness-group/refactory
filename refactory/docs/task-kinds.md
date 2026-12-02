# Task kinds

A task kind names the shape of the answer and the defaults that follow from it.
Every TOML card declares `kind` (or the `task from` command infers it); the kind
selects the scorer, the split strategy and the checks `task check` runs.

## The four kinds

### classification

A label drawn from a small, closed set.

| property | value |
|---|---|
| **Answer shape** | one of *N* string labels |
| **Default scorer** | `exact_match` — score 1 when the reply matches the label exactly |
| **Default split** | stratified by the answer field (each label in every split at roughly the same proportion); `val = 0.2, test = 0.2, seed = 0` |
| **`task check` checks** | reference scoring, determinism, leaks, IDs/split, label balance (runs when `kind = "classification"`) |
| **Example dataset** | Banking77 — 480 messages, 12 labels (`answer_match`, stratified val=0.33 test=0.33). The Banking77 card predates `task from` and uses `answer_match` instead of the default `exact_match`. |

### exact-answer

Free-form text with one right answer.

| property | value |
|---|---|
| **Answer shape** | a string; there is exactly one correct value per item |
| **Default scorer** | `answer_match` — extracts the final answer, strips formatting and prefixes, compares case-insensitively; `"4.0"` equals `"4"` |
| **Default split** | plain seeded shuffle (not stratified); `val = 0.2, test = 0.2, seed = 0` |
| **`task check` checks** | reference scoring, determinism, leaks, IDs/split |
| **Example dataset** | a 5-question QA set (the README example) |

### numeric

A number within a tolerance.

| property | value |
|---|---|
| **Answer shape** | a number (int or float) |
| **Default scorer** | `numeric_close` — score 1 when `|reply − answer| ≤ max(abs_tol, rel_tol · |answer|)`; defaults `abs_tol = 1e-6`, `rel_tol = 1e-4` (settable in the card under `[scorer_options]`) |
| **Default split** | plain seeded shuffle (not stratified); `val = 0.2, test = 0.2, seed = 0` |
| **`task check` checks** | reference scoring, determinism, leaks, IDs/split |
| **Example dataset** | a table of physics constants, each row an input description and a numeric answer |

### score-only

No gold answer; a custom scorer gives 0..1.

| property | value |
|---|---|
| **Answer shape** | none — there is no `answer` field |
| **Default scorer** | none — `--scorer module:fn` is required |
| **Default split** | none when there is 1 item; plain seeded shuffle otherwise |
| **`task check` checks** | reference scoring (SKIP unless the scorer returns a reference), determinism, IDs/split, scorer-callable (calls the scorer once on an empty reply to check it doesn't raise) |
| **Example dataset** | `discovery_math/circle_packing` — a single item scored by a custom validator |

## Metrics

The mean score across items is the loop's optimisation objective. For
classification tasks, `task check` also shows the label balance (the
distribution of correct labels, with a warning when any label holds more
than 1.5× its fair share).

**FUTURE work (not built):** per-label accuracy, confusion matrices and
other per-kind breakdowns. These would be useful for analysis after a run,
but the outer loop is frozen and consumes only the mean score.

## Admission rule for benchmark datasets

A dataset admitted to the benchmark suite must satisfy all of:

1. **`task check` has no FAIL** — every check passes or warns.
2. **A declared kind** — the card states `kind = "classification"` (or
   `exact-answer`, `numeric`, `score-only`).
3. **A recorded source and license** — the card has `[meta]` with `source`
   (path, URL or HF id) and `license` (SPDX identifier, or `"unknown"`
   with a note).
4. **Splits large enough to measure a gain** — at least 10 items in the
   val split and 10 in the test split (20 total held-out minimum). With
   fewer, a single lucky or unlucky item swings the score by ≥ 5pp, so a
   measured gain is not distinguishable from noise. Single-item tasks
   (score-only, no split) are exempt.
