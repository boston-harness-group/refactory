"""What a Task's score measures, declared like an ML objective (docs/objectives.md).

What is measured is declared apart from what is optimized:

- **Metrics** and **constraints** sit on the Task (or on a scored Mode with no data pass),
  next to the grader. ``verify`` reports each metric's value, and each of its components,
  for every item, under exactly the declared names (`check_reported`). A broken
  constraint fails the item.
- **The objective** names what is optimized: one **primary** metric (in v1 a ``maximize``
  metric, its run value the mean over items, so an item's ``score`` is its primary value
  and every comparison keeps "higher is better, 0.0 is worst"), and optional **limits**
  on other metrics, the platform's ``time`` and ``cost`` included. A candidate that breaks
  a limit is infeasible: never applied, adopted or chosen (`feasible`).

The loop measures how a score behaves (noise, scale, headroom) itself; a Task declares
only what it is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

#: A metric's direction.
DIRECTIONS = ("maximize", "minimize")
#: What the platform measures for every item and a limit may bound, each ``minimize``:
#: ``time`` = seconds per item (each item's own), ``cost`` = dollars per item (the trial's
#: cost over its items).
BUILT_IN = MappingProxyType({
    "time": "seconds per item, each item's own run time",
    "cost": "dollars per item: the evaluation's model cost divided by its items",
})
#: The longest one-line text a declaration may carry.
TEXT_CHARS = 300


class ObjectiveError(ValueError):
    """A declaration that cannot be used, said with what to change."""


class Undeclared(ObjectiveError):
    """A mode asked what it optimizes declares no metrics."""


class ObjectiveMismatch(RuntimeError):
    """A grader that reported other names than its Task declares: a bug in the Task, so
    the run stops (never a failed item, never a harness incident to rerun)."""


class LimitUnmeasurable(RuntimeError):
    """A limit on a measurement this run cannot take (no item run time, a route that
    reports no cost): the run stops at its first evaluation rather than pass it."""

    def __init__(self, name: str) -> None:
        super().__init__(f"the objective limits {name!r}, which this run cannot measure"
                         + (" per item (no item reported its run time)" if name == "time" else
                            " (the model route reports no cost)" if name == "cost" else
                            " (no item reported it)"))
        self.limit = name


#: Where a declaration is explained, named by every refusal that asks for one.
DOC = "docs/objectives.md"
#: What a scored mode that declares no metrics is told, wherever it is refused (the outer
#: loop's start, create mode's structure check): what is missing and what to add.
UNDECLARED = (
    "declares no metrics, so the outer loop does not know what its score measures: on "
    "its Task (or on the Mode, when it has no Task-bound data pass) declare "
    'metrics = {"<name>": Metric("<what verify computes>", "maximize")}, and report that '
    f"value from verify ({DOC})")


def _line(text: Any, what: str) -> str:
    value = str(text if text is not None else "").strip()
    if not value or not value.isprintable() or len(value) > TEXT_CHARS:
        raise ObjectiveError(f"{what} must be one printable line of 1 to {TEXT_CHARS} "
                             f"characters, got {value[:60]!r}")
    return value


def _name(text: Any, what: str) -> str:
    value = str(text or "")
    if not value.isidentifier():
        raise ObjectiveError(f"{what} {value!r} must be an identifier (letters, digits, _)")
    return value


@dataclass(frozen=True)
class Metric:
    """One thing the grader measures for every item.

    ``description`` says what is computed, in one line; ``direction`` whether more is
    better; ``components`` (name -> one line) are the parts the grader checks, reported
    per item beside the value: they tell the optimizer where points are lost and are never
    optimized themselves."""

    description: str
    direction: str
    components: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _line(self.description, "a metric's description")
        if self.direction not in DIRECTIONS:
            raise ObjectiveError(f"a metric's direction is one of {', '.join(DIRECTIONS)}, "
                                 f"not {self.direction!r}")
        for name, text in dict(self.components).items():
            _name(name, "component")
            _line(text, f"component {name!r}'s description")


@dataclass(frozen=True)
class Objective:
    """What is optimized: the ``primary`` metric (maximize, mean over items) within
    ``limits`` (metric -> bound, in that metric's direction: a ``minimize`` metric's
    run mean must stay at or under its bound, a ``maximize`` metric's at or over)."""

    primary: str
    limits: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _name(self.primary, "the primary metric")
        for name, bound in dict(self.limits).items():
            _name(name, "a limit's metric")
            if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                raise ObjectiveError(f"limit {name!r} must be a number, got {bound!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"primary": self.primary, "limits": dict(self.limits)}


@dataclass(frozen=True)
class Declaration:
    """A Task's (or Mode's) metrics, constraints and objective, checked."""

    metrics: Mapping[str, Metric]
    constraints: Mapping[str, str]
    objective: Objective
    #: Whether the values are reported per item by a Task's ``verify`` (the run's score is
    #: then the primary's mean over items); False for a Mode with no data pass, whose
    #: ``score()`` computes the primary for the run.
    per_item: bool = True

    @property
    def primary(self) -> str:
        return self.objective.primary

    def direction(self, name: str) -> str:
        return "minimize" if name in BUILT_IN else self.metrics[name].direction

    def components(self) -> tuple[str, ...]:
        return tuple(sorted({c for m in self.metrics.values() for c in m.components}))

    def with_limits(self, limits: Mapping[str, Any] | None) -> "Declaration":
        """The same declaration, its objective's limits replaced by a run's own
        (`LoopConfig.objective`): the primary is the Task's, as its grader reports it."""
        if limits is None:
            return self
        objective = Objective(self.objective.primary, dict(limits))
        return Declaration(self.metrics, self.constraints, _checked(objective, self.metrics),
                           self.per_item)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": {name: {"description": m.description, "direction": m.direction,
                               **({"components": dict(m.components)} if m.components else {})}
                        for name, m in self.metrics.items()},
            "constraints": dict(self.constraints),
            "objective": self.objective.to_dict(),
            "per_item": self.per_item,
        }


def _checked(objective: Objective, metrics: Mapping[str, Metric]) -> Objective:
    if objective.primary not in metrics:
        raise ObjectiveError(f"the objective's primary {objective.primary!r} is not a "
                             f"declared metric ({', '.join(metrics) or 'none declared'})")
    if metrics[objective.primary].direction != "maximize":
        raise ObjectiveError(f"the primary metric {objective.primary!r} must be maximize: "
                             "report the error as a maximize value (for example "
                             "1 / (1 + RMSE)) and keep the error itself as a component")
    for name in objective.limits:
        if name not in metrics and name not in BUILT_IN:
            raise ObjectiveError(f"limit {name!r} names no declared metric and no built-in "
                                 f"({', '.join([*metrics, *BUILT_IN])})")
        if name == objective.primary:
            raise ObjectiveError(f"limit {name!r} bounds the primary metric itself; limit "
                                 "another metric, or time or cost")
    return objective


def _declared(metrics: Any, constraints: Any, objective: Any, per_item: bool) -> Declaration:
    if not isinstance(metrics, Mapping):
        raise ObjectiveError("metrics must be a mapping of name -> Metric(...)")
    checked: dict[str, Metric] = {}
    for name, metric in metrics.items():
        _name(name, "metric")
        if name in BUILT_IN:
            raise ObjectiveError(f"{name!r} is a built-in the platform measures; give the "
                                 "Task's own metric another name")
        if not isinstance(metric, Metric):
            raise ObjectiveError(f"metric {name!r} must be a Metric(...)")
        checked[name] = metric
    if not isinstance(constraints or {}, Mapping):
        raise ObjectiveError("constraints must be a mapping of name -> one line")
    constraints = dict(constraints or {})
    for name, text in constraints.items():
        _name(name, "constraint")
        _line(text, f"constraint {name!r}'s description")
    if objective is None:
        maximize = [n for n, m in checked.items() if m.direction == "maximize"]
        if len(maximize) != 1:
            raise ObjectiveError("declare objective = Objective(primary=...) naming the "
                                 f"maximize metric to optimize ({len(maximize)} are declared)")
        objective = Objective(maximize[0])
    if not isinstance(objective, Objective):
        raise ObjectiveError("objective must be an Objective(primary=..., limits=...)")
    return Declaration(MappingProxyType(checked), MappingProxyType(constraints),
                       _checked(objective, checked), per_item)


def declaration(owner: Any, *, per_item: bool = True) -> Declaration | None:
    """The checked declaration a Task or Mode class (or instance) carries, ``None`` when it
    declares no ``metrics``. Refuses (`ObjectiveError`) one that cannot be used."""
    metrics = getattr(owner, "metrics", None)
    if not metrics:
        return None
    return _declared(metrics, getattr(owner, "constraints", None),
                     getattr(owner, "objective", None), per_item)


def from_dict(data: Any) -> Declaration | None:
    """A declaration from its `Declaration.to_dict` form (a run's stored one, a shielded
    package's answer), checked as a declared one is; ``None`` for none."""
    if not data:
        return None
    if not isinstance(data, Mapping) or not isinstance(data.get("metrics"), Mapping) \
            or not isinstance(data.get("objective"), Mapping):
        raise ObjectiveError("a stored declaration holds metrics and an objective")
    metrics = {}
    for name, said in data["metrics"].items():
        if not isinstance(said, Mapping):
            raise ObjectiveError(f"metric {name!r} is not a mapping")
        metrics[name] = Metric(said.get("description"), said.get("direction"),
                               dict(said.get("components") or {}))
    objective = Objective(data["objective"].get("primary"),
                          dict(data["objective"].get("limits") or {}))
    return _declared(metrics, data.get("constraints"), objective,
                     bool(data.get("per_item", True)))


def run_limits(setting: Any) -> dict[str, float] | None:
    """The limits a run's own ``objective`` setting gives (``LoopConfig.objective``):
    ``{"limits": {metric: bound}}``. ``None`` when the run sets none (the Task's own
    hold). A run sets limits only: the primary is fixed by the Task, whose ``verify``
    reports it, so any other key is refused."""
    if not setting:
        return None
    if not isinstance(setting, Mapping) or set(setting) - {"limits"} \
            or not isinstance(setting.get("limits", {}), Mapping):
        raise ObjectiveError(
            'a run\'s objective is {"limits": {metric: bound}}; the primary metric is its '
            f"Task's and cannot be set for a run ({DOC})")
    return dict(Objective("primary", dict(setting.get("limits") or {})).limits)


def for_run(mode_cls: Any, state: Mapping[str, Any], setting: Any = None) -> Declaration:
    """What a run of the mode optimizes: `of_mode` with the run's own limits
    (`run_limits`). Refuses (`ObjectiveError`) a mode that declares no metrics, saying
    what to add."""
    declared = of_mode(mode_cls, state)
    if declared is None:
        raise Undeclared(f"it {UNDECLARED}")
    return declared.with_limits(run_limits(setting))


def of_mode(mode_cls: Any, state: Mapping[str, Any]) -> Declaration | None:
    """What a mode optimizes: the declaration of the Tasks its data passes are bound to,
    or, with no Task-bound data pass, the Mode's own. ``None`` when nothing is declared.

    Several Tasks must declare the same metrics and the same objective (v1 does not
    combine them); a Task beside them that declares none is refused. A mode whose package
    runs behind the shield answers there (`shielded_package`)."""
    from refactory_dsh.nn.graph import Graph
    from refactory_dsh.shielded_package import CARD_ITEM_ATTRIBUTE
    shielded = getattr(mode_cls, CARD_ITEM_ATTRIBUTE, None)
    if shielded is not None:
        return from_dict(shielded().get("objective"))
    graph = Graph.from_state(state.get("graph") or {})
    refs = sorted({n.task_ref for n in graph.nodes.values() if n.kind == "data" and n.task_ref})
    if not refs:
        return declaration(mode_cls, per_item=False)
    found: dict[str, Declaration | None] = {}
    for ref in refs:
        try:
            found[ref] = _of_task(ref)
        except ObjectiveError as exc:
            raise ObjectiveError(f"Task {ref!r}: {exc}") from exc
    declared = {ref: d for ref, d in found.items() if d is not None}
    if not declared:
        return None
    if len(declared) < len(found):
        raise ObjectiveError("Task " + ", ".join(repr(r) for r in found if r not in declared)
                             + " declares no metrics beside one that does; every Task of a "
                             "mode declares them")
    first_ref, first = next(iter(declared.items()))
    for ref, other in declared.items():
        if _shape(other) != _shape(first):
            raise ObjectiveError(
                f"Tasks {first_ref!r} and {ref!r} declare different metrics or objectives; "
                "the Tasks of one mode declare the same metric names and the same objective")
    constraints = {name: text for d in declared.values() for name, text in d.constraints.items()}
    return Declaration(first.metrics, MappingProxyType(constraints), first.objective)


def _of_task(ref: str) -> Declaration | None:
    """What the Task ``ref`` names declares, read from its class without building it (a
    Task may load its items when built; a mode's card and every listing of modes ask
    this). Only a Task whose class declares nothing is built, for what its scorer
    declares (a task card, a Task built on a built-in scorer)."""
    from refactory_dsh.task import _task_class, load_task

    cls = _task_class(ref) if ":" in ref and not ref.endswith(".toml") else None
    declared = declaration(cls) if cls is not None else None
    return declared if declared is not None else declaration(load_task(ref))


def _shape(declared: Declaration) -> Any:
    return ({name: (m.direction, tuple(sorted(m.components)))
             for name, m in declared.metrics.items()}, declared.objective.to_dict())


def reported(declared: Declaration, verdict: Any) -> dict[str, Any]:
    """What one graded item carries for the objective: its ``metrics`` (a single-metric
    Task that reports none is read as ``{primary: score}``), ``components`` and
    ``constraints_broken``, checked against the declaration (`check_reported`), and the
    item's ``score``: the primary's value. A ``score`` the grader also gave must equal it.
    A broken constraint scores the item 0.0, the primary's worst, and changes no other
    value."""
    score = getattr(verdict, "score", None)
    given = dict(getattr(verdict, "metrics", None) or {})
    metrics = dict(given)
    if not metrics and len(declared.metrics) == 1 and score is not None:
        metrics = {declared.primary: score}
    components = dict(getattr(verdict, "components", None) or {})
    broken = tuple(getattr(verdict, "constraints_broken", None) or ())
    check_reported(declared, metrics, components, broken)
    value = float(metrics[declared.primary])
    if given and score is not None and not math.isclose(float(score), value, abs_tol=1e-9) \
            and not (broken and float(score) == 0.0):
        raise ObjectiveMismatch(f"the grader's score {score} is not its primary metric "
                                f"{declared.primary!r} ({value}): leave score unset, or equal")
    if broken:
        metrics[declared.primary] = value = 0.0
    return {"score": value,
            "metrics": {name: float(v) for name, v in metrics.items()},
            "components": {name: float(v) for name, v in components.items()},
            "constraints_broken": list(broken)}


def graded(task: Any, verdict: Any) -> dict[str, Any]:
    """One verdict as an item record carries it, for the Task that gave it: ``passed``
    and ``score``, and, when the Task declares metrics, the item's ``metrics``,
    ``components`` and ``constraints_broken`` (`reported`). The one place both runtimes'
    record paths read a verdict (`items.make_item_record`). Raises `ObjectiveMismatch`
    when what the grader reported is not what its Task declares."""
    declared = declaration(task) if task is not None else None
    if declared is not None:
        said = reported(declared, verdict)
        return {"passed": bool(verdict.passed) and not said["constraints_broken"], **said}
    named = [*(getattr(verdict, "metrics", None) or ()),
             *(getattr(verdict, "components", None) or ()),
             *(getattr(verdict, "constraints_broken", None) or ())]
    if named:
        raise ObjectiveMismatch("the grader reported " + ", ".join(sorted(map(str, named)))
                                + f" and its Task declares no metrics ({DOC})")
    if verdict.score is None:
        raise ObjectiveMismatch("the grader gave no score, and its Task declares no metrics "
                                f"to take it from ({DOC})")
    return {"passed": verdict.passed, "score": verdict.score}


#: Where a run records that a grader reported other names than its Task declares
#: (`record_mismatch`), relative to the run directory: the one typed marker both
#: runtimes write and the outer loop reads, in place of the error's text.
MISMATCH_FILE = ".refactory/objective_mismatch.json"


def record_mismatch(workdir: Any, node: str, error: BaseException | str) -> None:
    """Record in the run directory that data node ``node``'s Task misreported
    (`MISMATCH_FILE`): the run is failed for it, and no item may be recorded as merely
    failed in its place. Written beside and renamed: items that end at once each record
    it, and one's ``end --failed`` reads the record while another writes it, whole."""
    import json
    import os
    import threading
    from pathlib import Path

    path = Path(workdir) / MISMATCH_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}")
    beside.write_text(json.dumps({"node": str(node), "error": str(error)}))
    os.replace(beside, path)


def recorded_mismatch(workdir: Any) -> dict[str, str] | None:
    """What `record_mismatch` recorded for the run in ``workdir``: ``{"node", "error"}``,
    or ``None``."""
    import json
    from pathlib import Path

    try:
        found = json.loads((Path(workdir) / MISMATCH_FILE).read_text())
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and found.get("error") else None


def clear_mismatch(workdir: Any) -> None:
    """Forget an earlier pass's record (`record_mismatch`): a data node's pass starts."""
    from pathlib import Path

    (Path(workdir) / MISMATCH_FILE).unlink(missing_ok=True)


def check_reported(declared: Declaration, metrics: Mapping[str, Any],
                   components: Mapping[str, Any], broken: Iterable[str]) -> None:
    """Refuses (`ObjectiveMismatch`) an item's reported names that are not exactly its
    Task's declared metrics and components, a constraint it does not declare, a value
    that is not a finite number, a component outside 0..1 ("short of 1" is how lost
    points are counted), or a primary below 0 (0.0 is the worst an item scores)."""
    want, got = set(declared.metrics), set(metrics)
    if want != got:
        raise ObjectiveMismatch(_names_said("metrics", want, got))
    want_c, got_c = set(declared.components()), set(components)
    if want_c != got_c:
        raise ObjectiveMismatch(_names_said("components", want_c, got_c))
    unknown = set(broken) - set(declared.constraints)
    if unknown:
        raise ObjectiveMismatch("the grader reported constraints its Task does not declare: "
                                f"{', '.join(sorted(unknown))}")
    for name, value in [*metrics.items(), *components.items()]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)):
            raise ObjectiveMismatch(f"the grader reported {name!r} = {value!r}: not a number")
    for name, value in components.items():
        if not 0.0 <= float(value) <= 1.0:
            raise ObjectiveMismatch(f"the grader reported component {name!r} = {value}: a "
                                    "component is a share from 0 to 1")
    if float(metrics[declared.primary]) < 0:
        raise ObjectiveMismatch(f"the grader reported the primary {declared.primary!r} = "
                                f"{metrics[declared.primary]}: it must be at least 0")


def _names_said(kind: str, want: set[str], got: set[str]) -> str:
    missing, extra = sorted(want - got), sorted(got - want)
    parts = [f"missing {', '.join(missing)}" if missing else "",
             f"not declared {', '.join(extra)}" if extra else ""]
    return (f"the grader reported other {kind} than its Task declares "
            f"({'; '.join(p for p in parts if p)})")


def means(declared: Declaration, records: Sequence[Mapping[str, Any]],
          cost: float | None) -> dict[str, float | None]:
    """One evaluation's value for every metric a limit may bound: each declared metric's
    mean over the graded items (a record with no verdict carries none and is left out),
    ``time`` as the mean of the items' own run times, ``cost`` as the evaluation's cost
    over its items. ``None`` where nothing measured it."""
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    graded = [r["metrics"] for r in records if isinstance(r.get("metrics"), Mapping)]
    found: dict[str, float | None] = {
        name: mean([float(m[name]) for m in graded if name in m]) for name in declared.metrics}
    found["time"] = mean([float(r["duration_s"]) for r in records
                          if isinstance(r.get("duration_s"), (int, float))
                          and not isinstance(r.get("duration_s"), bool)])
    found["cost"] = (float(cost) / len(records)
                     if records and isinstance(cost, (int, float)) and not isinstance(cost, bool)
                     else None)
    return found


def breaks(declared: Declaration, measured: Mapping[str, float | None]) -> list[dict[str, Any]]:
    """The limits an evaluation's per-item means (`means`) break: ``[{"limit", "value",
    "bound"}]``, empty when it is feasible. A limit whose value was not measured
    (``None``) raises `LimitUnmeasurable`; it is never passed silently."""
    broken = []
    for name, bound in declared.objective.limits.items():
        value = measured.get(name)
        if value is None:
            raise LimitUnmeasurable(name)
        over = value > bound if declared.direction(name) == "minimize" else value < bound
        if over:
            broken.append({"limit": name, "value": value, "bound": bound})
    return broken


def limit_said(declared: Declaration, name: str, bound: float) -> str:
    """One limit in words, in its metric's own units: ``time at most 30 (seconds per
    item, ...)``."""
    word = "at most" if declared.direction(name) == "minimize" else "at least"
    what = BUILT_IN[name] if name in BUILT_IN else declared.metrics[name].description
    return f"`{name}` {word} {bound:g}, as the run's mean per item ({what})"


def said(declared: Declaration) -> list[str]:
    """The declaration as the optimizer's request states it ("What the score measures"):
    the primary and how the run's score comes from it, each limit, each constraint, the
    metrics that are reported and not optimized, and how winners are picked. Nothing a
    Task did not declare."""
    primary = declared.metrics[declared.primary]
    lines = [f"- The score is `{declared.primary}`: {primary.description}",
             ("- The run's score is its mean over the items; higher is better."
              if declared.per_item else
              "- The run's score is this value for the whole run; higher is better.")]
    for name, text in primary.components.items():
        lines.append(f"- Component `{name}`, reported per item, not optimized: {text}")
    for name, text in declared.constraints.items():
        lines.append(f"- Constraint `{name}`: {text.rstrip('.')}. An item that breaks it "
                     "scores 0.")
    for name, bound in declared.objective.limits.items():
        lines.append(f"- Limit: {limit_said(declared, name, bound)}.")
    for name, metric in declared.metrics.items():
        if name == declared.primary:
            continue
        if name not in declared.objective.limits:  # a limited metric is said by its limit
            lines.append(f"- `{name}` ({metric.direction}, reported, not optimized): "
                         f"{metric.description}")
        for comp, text in metric.components.items():
            lines.append(f"- Component `{comp}` of `{name}`, reported, not optimized: {text}")
    lines.append("- Winners are picked by the score among the candidates within every "
                 "limit; one that breaks a limit is never applied, kept or picked, "
                 "whatever it scores." if declared.objective.limits else
                 "- Winners are picked by the score; nothing else counts.")
    return lines


def card(declared: Declaration | None) -> dict[str, Any]:
    """The declaration as a contract card carries it: ``{"metrics": {name: {"direction",
    "components": [...]}}, "constraints": [...], "objective": {"primary", "limits"}}``;
    ``{}`` when nothing is declared."""
    if declared is None:
        return {}
    return {
        "metrics": {name: {"direction": m.direction, "components": sorted(m.components)}
                    for name, m in declared.metrics.items()},
        "constraints": sorted(declared.constraints),
        "objective": declared.objective.to_dict(),
    }
