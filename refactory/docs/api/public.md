# Public API

The public Python API is two modules:

- **`refactory_dsh.nn`** — the mode-authoring core: `Mode`, `Node`, `Graph`,
  `Knob`, `Package`, `Invariant`, `Verdict`, plus the edit and validation
  machinery. Everything a mode author needs to declare parameters, build a
  graph, validate a state, and ship a package.

- **`refactory_dsh.tasks`** — the task-authoring API: `Task`, `Dataset`,
  `Verdict`, `ScorerOutput`, `TaskInstance`, `VerifyResult`,
  `ToolEnvironment`, `register_task`, `load_card`, and the built-in scorers
  (`exact_match`, `answer_match`, `numeric_close`). Everything needed to
  pair a dataset with a scorer and make it available to the runtimes.

Both modules export an `__all__` that lists exactly the public names.

## Importing

```python
from refactory_dsh import nn, tasks

# Or import key names directly:
from refactory_dsh import Mode, Graph, Node, Knob, Package
from refactory_dsh import Task, Dataset, TaskInstance, VerifyResult
```

## Stability promise

Names listed in `__all__` on these two modules are stable within a major
version. Everything else under `refactory_dsh.*` is internal: it may change
in any release and is not covered by the compatibility promise.

Bundled strategy packages (SkillOpt, GEPA, and others) import internal
modules because they ship with refactory and are updated in lockstep. User
packages should follow the example packages (Banking77, Game of 24,
discovery math), which use only the public API.

## Two Tasks, two Verdicts

- **`tasks.Task`** is the public task class: a `Dataset` paired with a
  scorer. It subclasses the internal `task.Task` protocol so every consumer
  (runtimes, loop, profiles) works without changes.

- **`nn.Verdict`** is a gate's verdict label (a `str` subclass carrying a
  reason). **`tasks.Verdict`** is a scoring result (`score`, `passed`,
  `prediction`). They serve different purposes and live in different
  modules; both are public.

## See also

- [API reference](reference.md) — every module's real signatures
- [API by task](index.md) — the names a given task needs, with snippets
