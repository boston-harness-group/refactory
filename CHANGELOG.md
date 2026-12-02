# Changelog

Each release lists what changed, and the behaviour changes a user would notice. Release candidates are measured on a fresh clone before they are tagged (the README's commands, plus the outer-loop runs in its Results table).

## v0.5.0 — 2026-12-02

### New
- **README rewritten** (#832): what refactory is, two diagrams (a graph, and the outer loop), and a measured quickstart. The quickstart covers design, the outer-loop demo with and without a model, bring-your-own-task, and a Results table.
- **Banking77 task** (#838): a real, fast classification benchmark (480 messages, 12 look-alike intents, CC BY 4.0), with a deliberately naive starting harness, `banking77/route`.
- **Stratified splits** (#837): classification tasks get train/val/test splits balanced by label; `split = { …, stratify = "answer" | <field> | false }`.

### Outer loop (#839)
- Selection uses the validation split whenever the task declares one. Before, task-provided splits were silently ignored and the loop selected on train.
- The integrity judge is on by default for model-driven searches with the default strategy. It sees the training inputs, so it catches pasted or paraphrased examples and item-keyed rules. A train_overfit or answer_leak veto gets one "rewrite it as a general rule" revision.
- Ties break by val, then train, then speed, then cost.
- The size penalty (0.01 per node) is removed; scores are the task's own.
- Every agent step a structural operation adds sees the instructions of the step it is attached to (live references), and the pipeline view lists every setting that reaches a step.
- Fake tool calls from a no-tools model call (including DeepSeek's format) get one correction, for optimizer calls and graph steps alike.

### Fixes (#840 and others)
- Sealed interpreters (discovery math, SpreadsheetBench) build themselves on first use.
- `refactory ui --port N` on a busy port prints one line with a free port to try, instead of a stack trace.
- `refactory runtime` prints a one-line summary of the active model.
- `refactory model set` warns on a model name the provider package doesn't list.
- `package smoke --model` samples 2 items with progress lines, instead of silently running the whole dataset.
- TOML task cards keep their own `id` field.
- A test-isolation bug that made CI fail at random.

### Behaviour changes
- **Resuming a run started before v0.5.0 is refused,** because scores changed (no size penalty): start a new run.
- **The integrity judge is on by default** for `refactory optimize` with a model optimizer and the default strategy. Turn it off with `integrity_judge: off` in a profile. SkillOpt and GEPA runs are unchanged.
- **Classification tasks are stratified by default.** Turn it off with `stratify = false`.
- **`package smoke --model` runs 2 items.**

### Known limits
- Create mode needs `REFACTORY_PROJECT` set when run from the refactory checkout; the next release removes this.
- The `--preset structure` setting does not yet force structural edits.
