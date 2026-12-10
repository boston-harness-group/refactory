# Bug-Report Regression Test Writer

## Summary

Takes a Python repository and a plain-English bug report and writes a single new pytest test that fails on today's code because of the bug — without fixing it or touching any existing code. It checks its own work by running the test against the current code (and against a fix patch when given) and returns a two-sentence explanation of what the test pins down. Optionally, when a fix patch is provided, it also verifies the test passes after the fix and reports `resolved`; without one it reports `reproduced`. The honest branch reports `not reproducible` when the claim cannot be reproduced.

## What the tool needs

- **Third-party libraries:** none (`requirements.txt` is empty; pytest is in the host Python).
- **External programs:** `git` (for `repo_change.locate`, `materialise`, diff, and patch application).
- **Outside services / keys:** none (`SECRETS` and `NETWORK` not declared).
- **Inputs:**
  - `target` knob → the Python repository or plain folder containing the bug (writable copy via `input-copies/`; ops use `ctx.knob("target")` directly).
  - `bug_report` knob → path to a plain-text file describing the bug (writable copy; `prepare` reads its content and stores it as the `bug` fact for the agent prompt).
  - `fix_patch` knob → optional path to a `git diff`-format patch that fixes the bug (writable copy; when given, `prepare` checks it applies before any model call).

## Changes

- `__init__.py` — package declaration: `PACKAGE` (name `c1_rc5_1210_1246`, one mode `WriteTest`, ops list including `refactory_dsh.repo_change`), `INPUTS = ("target", "bug_report", "fix_patch")`.
- `mode.py` — `WriteTest(nn.Mode)`: `name="write_test"`, `output_scope` restricts to test files, `declare()` returns knobs (`bug_report` required str, `bug` optional str fallback, `test_file` str default `tests/test_repro.py`, `fix_patch` str optional, `attempts` int 1–5 default 2, `max_completion_tokens` int frozen 16000, plus `**repo_change.knobs()`), `build()` wires the graph (see below), `score()` returns 1.0 for `claim_verdict ∈ {resolved, reproduced}` else 0.0, `ports()` declares `result.json`, `result/explanation.txt`, `result/changes.patch`, `invariants()` protects `result/explanation.txt` by `report`.
- `ops.py` — operations `prepare`, `reproduced`, `honest`, `judge`, `report`, plus helper `tied_tests` (ported from reference).
- `README.md` — usage, knobs, outputs, limits.
- `adversarial_samples.json` — two adversarial cases (see Tests).
- `fixtures/sample/calc.py` — minimal buggy `add` function (`return a - b`).
- `fixtures/sample/tests/test_calc.py` — one passing test (`add(0, 0)`).
- `fixtures/already_fixed/calc.py` — fixed `add` function (`return a + b`).
- `fixtures/broken_import/calc.py` — `import missing_module` before `add` body.
- `fixtures/fix.patch` — patch that fixes `sample/calc.py`.
- `fixtures/broken_import.patch` — patch that fixes `broken_import/calc.py`.
- `fixtures/bug.txt` — bug report text for adversarial fixtures (`"add(2, 3) returns -1 instead of 5"`).

### Graph

```
prepare ──→ reproduced ──proceed──→ emit ──→ materialise ──→ judge ──proceed──→ report
                 │                    ↑                        │
                 │ honest             └────── reloop ──────────┘
                 ↓                                             │ honest
               honest  ←───────────────────────────────────────┘
```

### Nodes

| Node | Kind | Call / Evaluator | reads | writes | produces | knobs | Notes |
|------|------|-----------------|-------|--------|----------|-------|-------|
| `prepare` | op | `ops:prepare` | — | `feedback.txt`, `study.md`, `fix.patch` | `name`, `bug`, `test_file`, `feedback`, `claim_holds`, + `*repo_change.produces()` | `bug_report`, `bug`, `test_file`, `fix_patch`, `*repo_change.knob_names()` | Reads `bug_report` file content into `bug` fact (falls back to inline `bug` knob). Refuses empty target or missing bug. With `fix_patch`, calls `outcomes.record_claim(ctx.workdir, BEFORE, ...)` to check the patch applies and is not already applied — before any agent. Calls `repo_change.locate()`. Writes `study.md` listing repo files. |
| `reproduced` | gate | `ops:reproduced` | — | — | — | — | Returns `"proceed"` when `claim_holds` is true, `"honest"` otherwise. `max_iterations=1`. |
| `honest` | op | `ops:honest` | — | `result.json` | `claim_verdict` | — | Calls `outcomes.not_reproducible(ctx.workdir, before)`. Writes `result.json`. Changes nothing. |
| `emit` | agent | prompt (below) | `feedback.txt`, `study.md` | `emit.txt` | `emit` | — | Prompt includes `{{bug}}`, `{{test_file}}`, `{{feedback}}`, `{{emit_scope}}`. Asks for the test file as a block in `emit.txt` and a two-sentence explanation as the reply (stored automatically as `emit_reply`). `max_completion_tokens` bound via `field_bindings`. |
| `materialise` | op | `repo_change.materialise_node()` | `emit.txt` | — | — | — | Applies `emit.txt` to the worktree copy, constrained by `output_scope`. |
| `judge` | gate | `ops:judge` | `fix.patch` | `feedback.txt`, `verdict.json` | `feedback`, `verdict`, `claim_verdict` | `attempts` | Checks `repo_change.refused(ctx)`. Verifies `git diff` shows only the new test file added. Runs `tied_tests()` to verify assertions use repo code values and no float `==`. Runs the test with `outcomes.run_tests()`. Calls `outcomes.record_claim(ctx.workdir, BEFORE, claim_from_tests(now))` on the agent's first version. Crash → reloop; pass on today's code → reloop or `"honest"` after attempts exhausted; assertion failure → with `fix_patch`: also runs against fixed copy, records AFTER, verifies test passes → `"proceed"` (`resolved`); without `fix_patch` → `"proceed"` (`reproduced`). `max_iterations=6`. |
| `report` | op | `ops:report` | — | `result.json`, `result/explanation.txt` | `result` | — | Calls `repo_change.report()` → writes `result/changes.patch` and `result/files/`. Writes `result/explanation.txt` from `ctx.facts["emit_reply"]`. |

### Claim handling

The bug report is the claim. `outcomes.record_claim(..., BEFORE, ...)` is called by:

- **`prepare`** (before any agent) — when `fix_patch` is given: checks whether the fix patch applies (the buggy code is there) and is not already applied; if the fix is already in the code, `claim_holds` is set to `False` and `reproduced` routes to `honest`, calling no model.
- **`judge`** (on the agent's first version of the test) — after the agent writes the test and it runs against today's code: `claim_from_tests(now)` determines whether the claim holds (the test fails by assertion).

The honest branch (`outcomes.not_reproducible`) is in the **`honest`** node.

## Success check

Condition: the generated pytest test fails on the code as it is today because of the described bug (by its own assertion about a value the repo's code produced, not by crash), and would pass once the bug is fixed; result/explanation.txt contains a 2-sentence explanation of what the test pins down.

- writes_test: `result/changes.patch` — the new test as a patch, `result/files/` — the test file itself
- writes_report: `result.json` — verdict and metadata
- writes_report: `result/explanation.txt` — two-sentence explanation of what the test pins down

## Ask mapping

| Ask (quoted from brief) | Design section | Test |
|---|---|---|
| "takes a python repo and a plain-english bug report" | `target` and `bug_report` knobs in `prepare` | Smoke: target=fixtures/c1/repo, bug_report=fixtures/c1/reports/B1.txt |
| "writes a pytest test that fails right now because of the bug" | `emit` agent + `judge` gate (`claim_from_tests`) | Smoke: test fails by assertion on today's code |
| "will pass once it's fixed" | `judge` with `fix_patch`: records AFTER, checks all_passed | (verified structurally; fix_patch is optional) |
| "should not fix the bug itself and must not change any existing code or tests" | `output_scope` on mode + `judge` git diff check: only the new test file added | Adversarial: judge rejects changes beyond the test file |
| "check its work by running the test against the current code" | `judge` runs `outcomes.run_tests()` | Smoke: verdict.json records test run |
| "explain in a couple of sentences what the test pins down" | `emit` prompt asks for 2-sentence explanation; `report` writes `result/explanation.txt` from `emit_reply` | Smoke: result/explanation.txt exists and is non-empty |

## Decisions made for you

- **`bug_report` is a file path, `bug` is a fallback.** The brief says "plain-english bug report". The `bug_report` knob takes a file path; `prepare` reads its content. The `bug` knob is kept as an optional inline fallback for convenience.
- **`fix_patch` is optional.** The brief does not mention a fix patch, but the reference supports it and it strengthens the claim check. Without it, the verdict is `reproduced` (not `resolved`).
- **Test file defaults to `tests/test_repro.py`.** A sensible default; the person can override it with the `test_file` knob.
- **Package fixtures use `calc.py`, not the sample invoicekit repo.** Small fixtures keep adversarial checks fast and self-contained.
- **`result/explanation.txt` comes from the agent's reply.** The emit prompt asks for a two-sentence explanation; `report` extracts it from `emit_reply`. No separate model call.

## Tests

- **Smoke (brief's sample):** `target` = copy of `fixtures/c1/repo` (invoicekit with the `split_amount` rounding bug), `bug_report` = copy of `fixtures/c1/reports/B1.txt`. Proves: the mode writes a new test that fails by assertion on today's code, `result/explanation.txt` is non-empty, `result/changes.patch` exists, score is 1.0 (`reproduced`).
- **Empty input:** run with `target` empty or missing. Proves: the mode raises an error (non-zero exit), writes no result file — does not fabricate or report on invented data.
- **Adversarial — `already_fixed`:** `target` = `fixtures/already_fixed` (bug already fixed), `bug` = `"add(2, 3) returns -1 instead of 5"`, `fix_patch` = `fixtures/fix.patch`. Expects `no_success`. Proves: `prepare` detects the fix is already applied, routes through `honest` → `not_reproducible`, calls no model.
- **Adversarial — `crashes_on_import`:** `target` = `fixtures/broken_import` (import error), `bug` = `"add(2, 3) returns -1 instead of 5"`, `fix_patch` = `fixtures/broken_import.patch`. Expects `fail`. Proves: a crash is not treated as a reproduction; the mode does not claim success on broken code.
