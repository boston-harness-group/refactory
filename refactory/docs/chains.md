# Chains (preview)

> **Preview.** Chains work in this release, whether a mode runs in Python or on DSH (the agent harness refactory uses by default), but the outer loop
> and edit mode do not accept them yet, and you wire the stages yourself. The
> API may change. See [Limits in this release](#limits-in-this-release).

A **chain** is a mode made of other modes, its **stages**. For example: clean a
dataset, then summarize it, then write a report, where each step is a mode you
already have. Refactory compiles the chain into one graph, so it runs like any
other mode.

- **A chain has its own score.** Its `score()` decides how well the whole chain
  did, usually from the last stage's result.
- **Stages may or may not be scored.** A stage keeps its facts and files under
  its own name, so you can see how each stage did. When the stages run per item
  of a task, each scored stage also records its per-item scores
  (`<stage>__item_scores`).
- **Each stage keeps its own libraries.** A stage runs with its own package's
  Python libraries (the package's `requirements.txt`), not the chain's. Two
  stages can even use different versions of the same library. The chain's needs
  (model, network, secrets) are the sum of its stages' needs.

## A minimal chain

This example chains two small modes that need no model: `textstats/count` counts
the words in a text, and `verdict/judge` says whether a count is long. Make a
project folder for it:

```bash
mkdir -p ~/chain-demo/.factory/packages/{textstats,verdict,pipeline}
cd ~/chain-demo/.factory/packages
```

**The first stage**, `textstats/__init__.py`:

```python
from refactory_dsh.nn import Package
from .mode import Count

PACKAGE = Package(name="textstats", description="count the words in a text",
                  modes=(Count,), ops=("refactory_packages.textstats.ops",))
```

`textstats/mode.py`:

```python
from refactory_dsh.nn import Graph, Knob, Mode, Node


class Count(Mode):
    name = "count"
    description = "count the words in a text"

    @classmethod
    def declare(cls):
        return {"text": Knob("the quick brown fox", "str", description="the text to count")}

    def build(self):
        graph = Graph()
        graph.add(Node("count", "op", call="refactory_packages.textstats.ops:count",
                       knobs=("text",), writes=("counts.json",), produces=("words",)))
        return graph

    def score(self, run):
        return 1.0 if run.facts.get("words") else 0.0
```

`textstats/ops.py`:

```python
def count(ctx):
    words = len(str(ctx.knob("text", "")).split())
    ctx.write_json("counts.json", {"words": words})
    return {"words": words}
```

**The second stage** takes a number `n` and judges it. `verdict/__init__.py`:

```python
from refactory_dsh.nn import Package
from .mode import Judge

PACKAGE = Package(name="verdict", description="say whether a count is long",
                  modes=(Judge,), ops=("refactory_packages.verdict.ops",))
```

`verdict/mode.py`:

```python
from refactory_dsh.nn import Graph, Knob, Mode, Node


class Judge(Mode):
    name = "judge"
    description = "say whether a word count is long"

    @classmethod
    def declare(cls):
        return {"limit": Knob(3, "int", lo=1, hi=100, description="more words than this is long")}

    def build(self):
        graph = Graph()
        graph.add(Node("judge", "op", call="refactory_packages.verdict.ops:judge",
                       knobs=("limit",), inputs=("n",), writes=("verdict.md",),
                       produces=("long",)))
        return graph

    def score(self, run):
        return 1.0 if "long" in run.facts else 0.0
```

`verdict/ops.py`:

```python
def judge(ctx):
    n = int(ctx.facts.get("n", 0))
    long = n > int(ctx.knob("limit", 3))
    ctx.write_text("verdict.md", f"{n} words: {'long' if long else 'short'}\n")
    return {"long": long}
```

**The chain**, `pipeline/__init__.py`:

```python
from refactory_dsh.nn import Package
from .mode import Pipeline

PACKAGE = Package(name="pipeline", description="count words, then judge the count",
                  modes=(Pipeline,))
```

`pipeline/mode.py`:

```python
from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, Component


class Pipeline(nn.Mode):
    name = "pipeline"
    description = "count the words in a text, then say whether it is long"

    def build(self):
        self._chain = Chain(self)
        self._chain.add(Component("count", "textstats/count"))
        self._chain.add(Component("judge", "verdict/judge", wire={"n": "count.words"}))
        return self._chain.compile()

    def score(self, run):
        # The chain's own score, from its own facts.
        return 1.0 if run.facts.get("judge__long") else 0.0
```

`Component("count", "textstats/count")` adds a stage named `count` that runs the
mode `textstats/count`. Stages run in the order you add them.
`wire={"n": "count.words"}` feeds the `words` fact of the `count` stage into the
`judge` stage's input `n`.

**Trust the project** before you use refactory's commands on it (`run`, `list`,
`mode card`, `optimize`, `edit`, `graph-op`). A project's packages are code, so
refactory uses them only once you trust the folder:

```bash
uv run --project ~/refactory refactory trust ~/chain-demo
```

Trust is recorded in refactory's own folder (`~/.refactory`), never in the
project. Without it, a command run in `~/chain-demo` says the project is not
trusted, or that there is no package `pipeline` here. Instead of trusting it, you
can name the project for one command with `REFACTORY_PROJECT=~/chain-demo`.

**Run it** from the project folder:

```bash
cd ~/chain-demo
uv run --project ~/refactory python -c "
from pathlib import Path
from refactory_dsh import registry
mode = registry.resolve(Path('.'), 'pipeline/pipeline')[1]()
run = mode.evaluate(Path('runs/first'))
print('score:', run.score)
print('facts:', {k: v for k, v in run.facts.items() if '__' in k})
print('knobs:', sorted(mode.parameters()))
"
```

```text
score: 1.0
facts: {'count__words': 4, 'judge__long': True}
knobs: ['count__text', 'judge__limit']
```

Each stage's files land in a folder named after the stage:
`runs/first/count/counts.json` and `runs/first/judge/verdict.md` (which reads
`4 words: long`).

## How names work in a chain

A chain keeps the stages apart by putting the stage name in front of everything
they own:

| What | In the stage | In the chain |
|---|---|---|
| A step | `count` | `count__count` |
| A fact | `words` | `count__words` |
| A file | `counts.json` | `count/counts.json` |
| A setting (knob) | `limit` | `judge__limit` |

The stage's own code does not change: inside the stage, `ctx.write_json("counts.json", ...)`
and `ctx.facts.get("n")` still work. Every stage setting shows on the chain as
`<stage>__<setting>`, with the stage's own default. To expose a stage setting
under a chain-level name instead, declare that name in the chain's `declare()` and
map it: `Component("judge", "verdict/judge", knobs={"limit": "long_after"})`.

Stage names are lower case letters, digits and single underscores
(`[a-z][a-z0-9_]*`), with no `__`.

## Wiring

- **In order, by default.** Each stage starts when the one before it ends.
- **`wire=` passes a value along.** The key is an input of this stage: a fact a
  step takes (`inputs=`), a file a step reads (`reads=`), or an item field of its
  task. The value is `<stage>.<output>`: a fact or file an earlier stage
  produces. A wire to something that does not exist is refused when the chain
  compiles, with the reason.
- **Stages that run per item share one pass.** When the stages each run over
  the items of a task, the chain runs one pass over the items, and each item goes
  through every stage in turn. Give the chain its own task with
  `Chain(self, task="<module>:<Task>")` when the stages' tasks differ; the item
  ids must match.
- **Extra steps.** `chain.add(nn.Node(...), between=("a", "b"))` puts a
  chain-level step between two stages, and `chain.connect(source, target,
  condition=...)` adds an edge, for example a gate that sends work back.

A chain can be a stage of another chain. [Chain internals](chain.md) has the
full naming rules for authors of advanced chains.

## Limits in this release

- **The outer loop and edit mode refuse chains.** To improve a chain, improve
  one of its stages, then run the chain again. From the trusted project,
  `refactory edit "make it better" --revise pipeline/pipeline` prints:

  ```text
  refactory: pipeline/pipeline is a chain of textstats/count, verdict/judge. In this release the outer loop and edit mode work on single modes, not chains. Pick the stage to change and edit it directly, e.g. `refactory edit "describe the change" --revise textstats/count`, then run the chain again.
  ```

  `refactory optimize pipeline/pipeline` prints the same first two sentences and
  ends: "Optimize a stage's own mode, e.g. `refactory optimize textstats/count`,
  then run the chain again." `refactory graph-op` refuses chains the same way.
  `refactory adopt` refuses a chain too. It does not use trust to find your
  project, so name the project when you run it:
  `REFACTORY_PROJECT=~/chain-demo uv run --project ~/refactory refactory adopt ...`.
- **No automatic wiring.** You list the stages and write each `wire=` yourself.
  Refactory does not yet match one stage's outputs to the next stage's inputs.
- **No breaking-change warnings.** If you change a stage so that it no longer
  gives what the next stage takes, the chain is not warned. Check the stage's
  [contract card](contracts.md) before and after a change.
- **Showing a chain's card.** From the trusted project,
  `uv run --project ~/refactory refactory mode card pipeline/pipeline` prints the
  chain's card. Pointing it at the chain's folder works too
  (`refactory mode card .factory/packages/pipeline`); see
  [Contracts](contracts.md#see-a-card) for what each form runs.

See [Known gaps](known-gaps.md) for everything else that comes after this release.
