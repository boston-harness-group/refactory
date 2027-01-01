# Writing a Task with Dataset + Scorer

A task is a **Dataset** (the items) paired with a **scorer** (the verdict).
The `refactory_dsh.tasks` module provides both, plus readers and helpers
for the common patterns.

## Minimal example

```python
from refactory_dsh import tasks

class MathQA(tasks.Dataset):
    inputs = ("question",)           # what the workflow node sees
    answer = "answer"                # the gold field (shown as label)
    def __init__(self, path):
        self.rows = tasks.read_jsonl(path)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]

task = tasks.Task(MathQA("data.jsonl"), scorer=tasks.exact_match)
```

## Dataset

Subclass `tasks.Dataset` and implement `__len__` and `__getitem__`.

| Attribute   | Default | Purpose |
|-------------|---------|---------|
| `inputs`    | `()`    | Fields the workflow node sees; everything else is hidden |
| `answer`    | `""`    | Gold-answer field name; auto-fills `label`/`label_text` |
| `split`     | `None`  | `{"val": 0.2, "test": 0.2, "seed": 0}` → ID-list manifest |
| `files`     | `()`    | Reserved for future file-backed items |
| `tools`     | `None`  | `ToolEnvironment` for the workspace |
| `context`   | `()`    | Item fields sent as context to the optimizer |

Override `transform(item, seed)` to vary items per seed
(e.g. shuffle multiple-choice options). It is called only when a seed
is provided; without a seed the item is used as-is.

Override `setup(item, workspace)` to prepare the workspace for one item
(copy files, write configs).

## Task

`tasks.Task` subclasses the base `task.Task`, so every consumer — the
walker, the spine, profiles, the loop — works unchanged.

```python
class MyTask(tasks.Task):
    name = "my_task"
    graded_files = ("answer.txt",)
    grader_fields = ("secret",)      # hidden from the workflow node

    def __init__(self):
        super().__init__(MyDataset(), scorer=my_scorer)
```

**Class attributes** (read by the validator from the class, not the instance):
`graded_files`, `grader_outputs`, `item_files`, `grader_fields`,
`item_metadata`, `item_context`, `tool_environment`.

When `grader_fields` is **not set** on the subclass, it is auto-computed:
every item field not in `inputs` (and not `id`) is hidden, including `path`.
Set `grader_fields` explicitly to keep `path` visible.

## Scorer

A scorer receives `(item: dict, output: ScorerOutput)` and returns a
`Verdict` or a bare float.

```python
def my_scorer(item, output):
    expected = item["answer"]
    return tasks.Verdict(
        score=1.0 if output.reply.strip() == expected else 0.0,
        passed=output.reply.strip() == expected,
        prediction=output.reply.strip(),
    )
```

`ScorerOutput.reply` is the text of the first graded file.
`ScorerOutput.files` is `{name: Path}` for every file in the workspace, and
`ScorerOutput.workspace` the workspace itself. A scorer that names a `part` keyword is
also given the item's part (`train`, `val`, `test`); one that does not is called with
`(item, output)` only.

### A scorer that asks a judge

For a task no rule can score ("is this reply more polished than the reference?"),
`pairwise_judge.judge_scorer` asks [the pairwise judge](outer-loop.md#the-pairwise-judge)
to compare the item's reply with a reference text, against a rubric:

```python
from refactory_dsh import tasks
from refactory_dsh.pairwise_judge import judge_scorer

task = tasks.Task(MyDataset(), scorer=judge_scorer(
    "Prefer the clearer, more polished answer.",
    reference="baseline",                    # the item field to compare with
    context=lambda item: item["question"],   # shown above both
))
```

The score is the reply's win share against the reference: 1 when the judge prefers it
in every comparison, 0.5 when they tie, 0 when it never does; the item passes above
0.5. Each comparison is asked with the reply both first and second (`repeats` times),
so the judge's position bias cancels. A judgement in which every call failed raises,
so the item is recorded as failed with the reason, never as a 0.

The judge runs on the run's own model (the route, route maps, DSH home and budget ledger
the runtime gives the item's grading: the worker context on the spine, the walk's model
on the walker, `op_model.running`), as role `judge` and node `judge` on train items and
node `judge_val` on val and test items: `node_routes: {"judge_val": {"model": ...}}`
scores held-out items with another model than the one the search was shaped by. Every
call is charged to the run's budget, the ledger of the walk that grades the item when
nothing else gives one (`budgets.charging`), and checked before it is made: past
`max_cost_usd`'s work line the judge's first call is refused. Every call is traced in
`<item's pass>/.refactory/judge_trace.jsonl`, written as the pass is graded. Give
`client=` (a model client, or a function returning one), `trace=`, `repeats=` or
`hidden=True` (the rubric never written to the trace) to change these.

## No-code TOML cards

A `.toml` file can define a task without Python:

```toml
source = "data.jsonl"
inputs = ["question"]
answer = "answer"
scorer = "exact_match"
```

Load with `tasks.load_card("path/to/task.toml")`.

A card, and `task from` below, fit tasks scored by matching an answer. For a task
that builds or checks something, see [the build-and-check example](#example-a-task-for-a-build-and-check-mode).

## Readers

- `tasks.read_jsonl(path)` — JSONL → `list[dict]`, auto-assigns `id`
- `tasks.read_csv(path)` — CSV → `list[dict]`, auto-assigns `id`

## Built-in scorers

- `tasks.exact_match` — score 1 when reply matches the `answer` field
- `tasks.answer_match` — extracts the final answer, strips prefixes/formatting, compares case-insensitively; numeric equivalence ("4.0" = "4")
- `tasks.numeric_close` — score 1 when `|reply − answer| ≤ max(abs_tol, rel_tol · |answer|)`; defaults `abs_tol = 1e-6`, `rel_tol = 1e-4`. Set tolerances in `[scorer_options]` in the card

A card can also reference a custom scorer as `"module:fn"` (e.g. `scorer = "my_scorer:score"`). The function must accept `(item, output)` and return a `Verdict` or a bare float.

## Split

A `split` on the dataset or card becomes a deterministic train/val/test
partition via `Task.parts_manifest()`. Fractions are of the total; train
is the remainder. The `seed` shuffles item IDs before splitting.

```python
class MyDataset(tasks.Dataset):
    split = {"val": 0.2, "test": 0.2, "seed": 0}
```

```toml
[split]
val = 0.2
test = 0.2
seed = 0
```

The loop picks up the manifest automatically before the first evaluation
(an explicit `config.parts_manifest` overrides it). The same seed always
gives the same manifest; a different seed gives a different one.

### Stratified splits

The `stratify` key names an item field to stratify by, so every label
(or bin) appears in every split at roughly the same proportion.

```python
split = {"val": 0.33, "test": 0.33, "seed": 0, "stratify": "answer"}
```

```toml
[split]
val = 0.33
test = 0.33
seed = 0
stratify = "answer"
```

**Categorical fields** (string values): each group is shuffled with the
seed and divided by the fractions using largest-remainder rounding, so
totals match as closely as possible and every group appears in every split
when it has at least 3 items.  Groups smaller than 3 items are pooled
into one remainder group and divided the same way.

**Numeric fields** (int/float values): binned into 5 equal-size quantile
groups before stratification.

**Default behaviour (classification tasks):** when `stratify` is omitted
and the answer field is categorical — string answers, at most 50 distinct
values, each value appearing at least 3 times — the split is stratified
by the answer automatically.  Tasks scored by a grader with no categorical
answer (continuous scores, free-form answers, or answers that don't meet
the thresholds) keep the plain seeded shuffle.

**Disabling:** set `stratify = false` (TOML) or `"stratify": False`
(Python) to force the plain shuffle even when the answer field qualifies.

## Generating a card from data

`refactory task from <source>` reads a data file, infers the field roles and
task kind, writes a TOML card, and runs `task check` on it.

```bash
refactory task from data.jsonl                          # infer everything
refactory task from data.csv --out my_task.toml         # CSV, named output
refactory task from hf:glue:sst2:validation --limit 100  # HF dataset
refactory task from data.jsonl --kind numeric --scorer numeric_close
```

Sources: `.jsonl`, `.csv`, or `hf:<dataset>[:<config>]:<split>` (requires the
`datasets` package). The HF path writes the rows to `data/<name>.jsonl` next to
the card.

Inference (deterministic, printed with reasons):
- **id:** `id`/`qid`/`uid` if present, else auto-assigned
- **answer:** `answer`/`label`/`target`/`output` if present
- **inputs:** every field except id and answer
- **kind:** no answer → `score-only`; categorical answer → `classification`;
  numeric answer → `numeric`; otherwise `exact-answer`

See [Task kinds](task-kinds.md) for what each kind implies (scorer, split,
checks).

## Checking a task

`refactory task check <task-ref>` runs six cheap (no model calls) checks before
optimization. See [CLI — Task check](cli.md#task-check) for the full option
table. The checks cover reference-output scoring, scorer determinism, answer
leaks, ID uniqueness and split integrity, label balance, and whether a
score-only scorer can be called. Exit code 0 means no check FAILed; `--json`
gives machine-readable output.

A Task that lives in a package of your project is checked by its
`module:Class`, from the project (or with `--project DIR`):
`refactory task check refactory_packages.<package>.tasks:MyTask`. A package
create or edit built (or a draft it delivered) is walled off: task check does
not load its Task, because create already checked it; `refactory run
<package>/<mode>` runs it behind the wall.

### Reference output hook

Override `Dataset.reference_output(item)` to supply the gold output for
check 1. Return a string (the reply text) or a `{filename: Path}` mapping
for file-based tasks. The default returns `item[self.answer]` as a string.

### `--cases` layout

`--cases DIR` expects the task_fixtures layout: `<item_id>/<case_name>/<files>`.
Accepted gold case names: **`gold`**, **`gold_pred`** (the name SpreadsheetBench
V2 recorded cases use). The first match wins.

## Example: a Task for a build-and-check mode

The easiest start is to copy the pattern of the shipped
`refactory/refactory_packages/java_build_pack/tasks.py` (one item folder per case, a
`setup` that copies it into the run, a `verify` that runs the check). The card and
`task from` route fits tasks scored by matching an answer.

A mode that changes a project and is judged by the project's own build or tests
needs no answer field: its Task lists example folders, copies one into each
item's workspace, and scores what the mode left there by running the project's
own commands. A sketch, for examples laid out as
`examples/<item>/project/` (the code) plus `examples/<item>/checks.txt` (one
check command per line, e.g. `make test` or `mvn -q test -Dtest=ParserTest`):

```python
import shutil
import subprocess
from pathlib import Path

from refactory_dsh.task import Task, TaskInstance, VerifyResult

EXAMPLES = Path(__file__).parent / "examples"


class FixTheProject(Task):
    name = "fix_the_project"

    def instances(self, *, part=None, seed=None):
        return [TaskInstance(id=folder.name, path=str(folder))
                for folder in sorted(EXAMPLES.iterdir()) if folder.is_dir()]

    def setup(self, instance, workspace, *, part=None, seed=None):
        shutil.copytree(Path(instance.path) / "project", workspace / "project",
                        dirs_exist_ok=True)

    def verify(self, instance, workspace, *, part=None, seed=None):
        example = Path(instance.path)
        project = workspace / "project"
        # Score against the example's own tests, not ones the mode may have edited.
        if (example / "project" / "tests").is_dir():
            shutil.copytree(example / "project" / "tests", project / "tests",
                            dirs_exist_ok=True)
        checks = [line.strip() for line in (example / "checks.txt").read_text().splitlines()
                  if line.strip()]
        passed = 0
        for command in checks:
            try:
                done = subprocess.run(command, shell=True, cwd=project, capture_output=True,
                                      text=True, timeout=600)
                passed += done.returncode == 0
            except subprocess.TimeoutExpired:
                pass
        score = passed / len(checks) if checks else 0.0
        return VerifyResult(passed=bool(checks) and passed == len(checks), score=score,
                            details=f"{passed} of {len(checks)} checks pass")
```

Partial credit comes from counting the checks that pass, so an attempt that
fixes three of four failing tests scores 0.75. Restoring `tests/` is not the
whole guard: a real scorer should also check that the build files (the
`Makefile`, `pom.xml`, `build.gradle`, check scripts and the like) were not
changed, and score 0 when they were.

To use it:

1. Put `fix_tasks.py` (and its `examples/` folder) in your project folder.
2. Create the mode with it: `PYTHONPATH=. refactory create "..." --task fix_tasks:FixTheProject`.
   If create wrote the Task into the package it built, it is
   `refactory_packages.<package>.tasks:<Class>`.
3. Run the mode: `refactory run <package>/<mode>`, with no `--task` (the mode
   already uses its Task). Its ending says the mean score over the scored items.
4. Then improve it: `refactory optimize <package>/<mode>`.
   A package create built is code a model wrote, so plain `refactory optimize`
   refuses it: the outer loop loads the package's own code in its process, outside
   the shield. Set `REFACTORY_WORKSPACE_SANDBOX=unconfined` to run it there, with
   your account's full access and your keys.

A mode bound with `create --task` gives the outer loop per-item scores, while
a mode that carries its own Task inside its steps gives one score per run.
Create loop-able modes with `--task`.

### Fixing a weak Task

A mode only names its Task (`module:Class`), so you improve the Task by editing
its file; the mode needs no re-create. Signs a Task is weak: every item passes,
or the scorer gives credit when tests were skipped, no report was written, or the
answer is empty.

1. Edit the Task file yourself or with your coding agent: add harder items in the
   existing format, or make `score()` give 0 in those cases. Keep item IDs, the
   class name and method signatures.
2. `refactory task check <module:Class>` from your project.
3. `refactory run <package>/<mode>` for a new baseline; it uses the edited Task.
   Then `refactory optimize` if you want.

A project folder you have not used before needs `refactory trust <folder>` once.
Design mode can propose the change (`refactory design "<what to change in the
Task>" --target <project>`): review its branch, merge it into your project, then
run steps 2 and 3 there. A `--check` that loads the project's package code fails
inside design's own worktree, which is not trusted.

`refactory task check` checks a Task like this one's IDs; its scoring checks
SKIP (it has no reference output), so a first run on a few items is what shows
the scorer working on real results.

## Discovery tasks (`discovery_math`)

Three single-item math discovery tasks from Jia et al., "When Does the Harness
Matter for LLM-Driven Discovery?" (2025). Each task is a sealed-script mode: the
candidate program runs in a provisioned Python 3.12 environment (numpy, scipy)
and writes `construction.json`; the scorer validates and normalises against the
best-known value.

| Task | Mode name | Objective | Best known |
|------|-----------|-----------|------------|
| Circle packing (26 in [0,1]^2) | `circle_packing` | sum of radii | 2.6359830849 |
| Heilbronn (13 pts, convex) | `heilbronn` | min triangle / hull area | 0.030936889 |
| C2 (second autocorrelation) | `c2` | ||f*f||\_2^2 / (||f*f||\_1 ||f*f||\_inf) | 0.96359 |

Scorer design:

- **Circle packing**: tolerance 1e-9 (stricter than SkyDiscover's 1e-6).
- **Heilbronn**: exact rational arithmetic via `fractions.Fraction` on the
  submitted float coordinates. Scale-invariant by definition (ratio of areas).
- **C2**: rescales values by max amplitude before computing the autocorrelation
  norms, ensuring amplitude invariance over the full float range.

Starting programs adapted from SkyDiscover (Apache-2.0,
[google-deepmind/alphaevolve\_results](https://github.com/google-deepmind/alphaevolve_results)).
The C2 starting program is a constant function (`[1.0]*50`), not SkyDiscover's
original (which requires jax/optax, unavailable in the pinned environment).

## Rulings (new-API only)

1. **Limit**: a data node's `limit` caps new-API Task items (old-API ignores it).
2. **Metadata id**: eliminated by design — items are dicts with one `id` key.
3. **Path hidden**: auto-computed `grader_fields` excludes `path` from visibility
   unless the dataset's `inputs` includes it.
