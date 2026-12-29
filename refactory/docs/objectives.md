# Objectives: what a task measures and what a run optimizes

The outer loop optimizes a number. A task says what that number is: it declares the
**metrics** its grader measures and the **objective** a run optimizes. The loop
optimizes what the task declares, tells the optimizer exactly that, and shows it where
points are lost.

What is measured is kept apart from what is optimized, as in machine learning: a grader
may report several metrics, and the objective picks one to maximize and may limit the
others.

## The rule

- A Task declares `metrics`, and may declare `constraints` and an `objective`.
- The objective names one **primary** metric. It must be a `maximize` metric, and a
  run's score is its **mean over the items**. It may also set **limits** on other
  metrics, or on the built-in `time` and `cost`.
- `verify` reports, for every item, a value for each metric and each component, under
  exactly the declared names. This is checked in code. A grader that reports other
  names stops the run with an error that names what is missing or extra.
- An item's `score` is its primary metric's value. Scores keep the meaning they always
  had: higher is better, and 0.0 is the worst or a failure. A primary value below 0
  stops the run, as a misnamed metric does.
- A component is a share from 0 to 1: "short of 1" is how lost points are counted. A
  value outside that range stops the run.
- An item that breaks a constraint fails and scores 0.
- A candidate that breaks a limit is **infeasible**: it is never applied, accepted,
  adopted or picked, whatever it scores.

The outer loop refuses a mode that declares no metrics, and says what to add.

## Declaring

```python
from refactory_dsh.tasks import Metric, Objective, Task, VerifyResult

class InvoiceTask(Task):
    name = "invoices"
    metrics = {
        "accuracy": Metric(
            "share of the invoice's fields that match the reference",
            "maximize",
            {"totals": "1 when every amount matches",
             "dates": "1 when every date matches"}),
        "length": Metric("words in the written summary", "minimize"),
    }
    constraints = {"parses": "the output is valid JSON"}
    objective = Objective(primary="accuracy", limits={"length": 200, "time": 60})

    def verify(self, instance, workspace, **_):
        ...
        return VerifyResult(
            passed=accuracy == 1.0,
            metrics={"accuracy": accuracy, "length": words},
            components={"totals": totals, "dates": dates},
            constraints_broken=() if parsed else ("parses",))
```

| Part | What it is |
|---|---|
| `Metric(description, direction, components)` | One thing the grader measures for every item. `description` is one printable line of at most 300 characters. `direction` is `"maximize"` or `"minimize"`. `components` (name to one line) are the parts the grader checks. They are reported per item and never optimized: they tell the optimizer where points are lost. |
| `constraints` | Name to one line. An item that `verify` reports as breaking one (`constraints_broken`) fails and scores 0. No other value of the item is changed. |
| `Objective(primary, limits)` | `primary` is the metric to maximize. `limits` (metric to bound) bound the run's mean per item, in the metric's own direction: a `minimize` metric must stay at or under its bound, a `maximize` metric at or over it. |
| `time`, `cost` | Built in, measured by the platform, both `minimize`, usable only in limits. `time` is the mean of the items' own run times in seconds. `cost` is the evaluation's model cost in dollars divided by its items. The names are reserved. |

Shortcuts:

- With exactly one `maximize` metric, leave `objective` out: that metric is the primary.
- A Task with one metric may return `score` alone. It is read as that metric's value.
- When `verify` reports `metrics`, it may leave `score` unset. If it sets both, they
  must agree.
- A Task built on a built-in scorer (`exact_match`, `answer_match`, `numeric_close`),
  including a task card, needs nothing: the scorer declares its own metric. A scorer
  function of your own may carry a `metrics` attribute for the same purpose.

A declaration that cannot be used is refused where the Task or Mode is loaded, with the
fix: an unknown direction, a primary that is not declared or not `maximize`, a limit on
a name that is neither declared nor built in, a text that is not one printable line.

### A mode with no data pass

A scored mode whose data passes are bound to no Task computes its own score for the
whole run. It declares on the Mode:

```python
class Anneal(nn.Mode):
    metrics = {"packed_radius": nn.Metric(
        "the sum of the radii of the circles that fit", "maximize")}

    def score(self, run):
        return float(run.facts["best_score"])
```

A mode bound to a Task leaves this out. Its Task declares the metrics, and its
`score()` must return the mean of its items' scores. **This is new:** a Task-bound mode
whose `score()` returns anything else (a bonus, a penalty, a different aggregate) used
to be optimized on that number and is now refused at its first evaluation. Report the
other number as a metric of the Task instead.

### Several Tasks in one mode

The Tasks of one mode must declare the same metric names and the same objective. The
loop refuses a mode whose Tasks differ.

## Examples

**A spreadsheet benchmark.** One pass/fail metric with two components from the grader.

```python
metrics = {"accuracy": Metric(
    "1 when every answer cell matches the gold workbook, else 0", "maximize",
    {"modification": "share of the cells the task changes that match",
     "regression": "share of the cells it must leave alone that still match"})}
```

**Coding, pass or fail.** One metric; `score` alone is enough.

```python
metrics = {"built": Metric(
    "1 when the build script exits 0 and the program prints the expected output",
    "maximize")}
```

**Circle packing.** A ratio to the best known value, and a validity constraint.

```python
metrics = {"ratio_to_best": Metric(
    "the sum of the radii divided by the best known sum", "maximize")}
constraints = {"valid": "26 circles inside the unit square, none overlapping"}
```

**A classifier, within a compute limit.** Accuracy is optimized; GPU-hours are reported
and limited.

```python
metrics = {
    "accuracy": Metric("share of the held-out examples classified right", "maximize"),
    "gpu_hours": Metric("GPU-hours the training run used", "minimize"),
}
objective = Objective(primary="accuracy", limits={"gpu_hours": 2.0})
```

A metric that is better when lower cannot be the primary in this version. Report it as a
`maximize` value (for example `1 / (1 + RMSE)`) and keep the error itself as a
component, or declare it as a second metric and limit it.

## Limits for one run

A Task gives the default objective. A run may set its own limits in its profile. The
primary metric cannot be set there: it is the Task's, because the grader reports it.

```bash
uv run refactory profile-save --name within-budget \
  --spec '{"settings": {"objective": {"limits": {"time": 30, "cost": 0.05}}}}'
uv run refactory optimize my_pack/solver --profile within-budget
```

- The run's limits replace the Task's. `{"limits": {}}` runs with none.
- The limits a run used are recorded in its `config.json`. A resumed run keeps them, and
  a resume that asks for others is refused.
- A candidate is judged on validation when it was scored there, otherwise on train.
  Limits are never applied on the test part: the report shows the test values beside
  the bounds.
- An infeasible candidate is still recorded with its score, marked with the limit it
  broke, and may still be edited: the search may bring it back within the limits.
- Under `checkpoint`, a candidate that breaks a limit on validation is not applied and
  the next one by train score is tried: each such candidate costs one extra validation
  rollout.
- The winner is the best candidate within the limits, under every selection rule. A
  starting mode that breaks a limit is replaced by the first candidate within them,
  whatever either scored.
- Only when no evaluated candidate met the limits does the report say so and name no
  winner; `adopt` then refuses.
- A limit the run cannot measure stops it at its first evaluation: `time` when no item
  reports its run time, `cost` when the model route reports no cost. Limits need
  per-item values, so a mode with no data pass cannot be limited.

## What the optimizer is told

Every optimizer request (the proposal, the analysts and their merges, the memory pass,
the step review and the integrity judge) carries the same block, **What the score
measures**, written from the declaration: the primary metric and how the run's score
comes from it, each constraint, each limit, the metrics that are reported and not
optimized, and how winners are picked. Nothing the Task did not declare is stated. In
particular no run time or cost is shown unless the objective limits it.

The proposal request also has **Where points are lost**, counted on the train items of
the candidate being edited: for each component, how many failing items fell short of 1
and its mean; for each constraint, how many items broke it; for each limit, the
candidate's mean against its bound. The item table shows each item's component values.

Where a request or the memory compares two scorings of an item (fixed and broken,
improved and regressed, passing sometimes), a Task whose scores are only 0 and 1 is read
by its pass flag. An item scored a share between 0 and 1 also moves when its score changes by
0.2 or more with the pass flag unchanged: up counts as fixed or improved, down as broken
or regressed, also when it passed neither time. A smaller change counts as none: two
scorings of one unchanged pipeline differ by that much on some items (measured:
by more than 0.2 on 6 of 50 items), so one item's move alone proves
nothing. The request says so where it applies, and the item table shows such an item's
score.

## Where it shows

- **The contract card** (`refactory mode card <package>/<mode>`) shows `Metrics`,
  `Constraints` and `Objective` for a scored mode. See [Contracts](contracts.md).
- **The run report** states the objective at the top and marks infeasible candidates in
  its leaderboard. Beside the score it says how many items the winner passed on each
  part: a Task may score an item it does not pass (a share of it right).
- **Item records** carry `metrics`, `components` and `constraints_broken` on both
  runtimes.
- **Create mode** checks that every scored mode of a new package declares its metrics.

## Limits of this version

- One primary metric, `maximize`, averaged over items.
- Limits are on per-item means.
- No weighted combination of metrics, and no objective on the command line.
- No metric computed over the whole item set at once (F1, AUC, BLEU).

## Roadmap

- **Next:** an explicit "failed" marker in place of the score 0.0, then `minimize`
  primaries, weighted objectives and an `--objective` flag.
- **After that:** whole-set metrics through a grader-side reduce step that sees the
  answers, with per-item predictions kept for validation and test.
- **Later:** Pareto selection.
