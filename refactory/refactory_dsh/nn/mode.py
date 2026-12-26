"""A mode: a Python class whose code is the definition of its architecture.

The class plays the role ``nn.Module`` plays: it declares the parameters, builds
the structure, and scores a run. The state dict records a snapshot of values and
structure, but the **code is the authority**: ``build()`` defines the graph,
``declare()`` defines the knob specs and their defaults, and a knob value is set
via ``Mode(knobs={…})``.

``Mode(state=…)`` and ``load_state_dict`` load a recorded snapshot (a candidate's
journaled state, a run resumed or sandboxed from its state file, the state the
design, create and edit walkers hold). The outer loop searches on such states
(``nn.edits``); they change what a harness is only when an adopted winner is
written back into its code (``refactory_dsh.writeback``).

``score()`` and ``invariants()`` are methods. They are never part of the state,
so no proposal can reach them: protecting the score is structural, not defensive.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Mapping

from .declarations import Memory, Port
from .graph import Graph, GraphError, Node
from .knob import Knob, KnobError
from .validate import Invariant

#: Bumped when the state layout changes incompatibly.
STATE_VERSION = 1

_BOOL_TEXT = {"1": True, "true": True, "yes": True, "on": True,
              "0": False, "false": False, "no": False, "off": False}


def auto_system_prompt_knobs(
    graph_state: dict[str, Any],
    declared_knobs: set[str],
) -> dict[str, str]:
    """Which system-prompt knobs ``Mode`` would auto-generate for *graph_state*.

    Returns ``{knob_name: default_value}``.  The rule (F14): for each agent
    node whose ``system_prompt_template`` field is not already bound by a
    user knob, ``"{node_id}__system_prompt"`` is created with default =
    ``system_prompt_template or ""``.  Skipped when the name collides with
    a knob in *declared_knobs*.
    """
    nodes = graph_state.get("nodes") or {}
    auto: dict[str, str] = {}
    for node_id in sorted(nodes):
        node = nodes[node_id]
        if node.get("kind") != "agent":
            continue
        auto_name = f"{node_id}__system_prompt"
        if auto_name in declared_knobs:
            continue
        field_bindings = node.get("field_bindings") or ()
        if any(f == "system_prompt_template" and k != auto_name
               for f, k in field_bindings):
            continue
        auto[auto_name] = node.get("system_prompt_template") or ""
    return auto


def _text_to_kind(knob: Knob, raw: str) -> Any:
    """CLI string to the type the knob's kind expects; unparseable values pass through for coerce to refuse."""
    text = raw.strip()
    try:
        if knob.kind == "int":
            return int(text)
        if knob.kind == "float":
            return float(text)
        if knob.kind == "bool":
            if text.lower() in _BOOL_TEXT:
                return _BOOL_TEXT[text.lower()]
            return raw
        if knob.kind == "enum":
            for member in knob.enum:
                if str(member) == text or member == raw:
                    return member
            if all(isinstance(m, int) for m in knob.enum):
                return int(text)
            if all(isinstance(m, float) for m in knob.enum):
                return float(text)
    except ValueError:
        return raw
    return raw

_TOP_LEVEL = frozenset({"version", "graph", "knobs", "ports", "memory"})
_KNOB_ENTRY = frozenset({"value", "spec"})


#: Where a run records what `Mode.upgrade_state` changed in the state it ran.
STATE_UPGRADES = ".refactory/state-upgrades.json"


def replace_in_knob_descriptions(state: Mapping[str, Any], old: str, new: str
                                 ) -> tuple[dict[str, Any], list[str]]:
    """``state`` with ``old`` replaced by ``new`` in each knob's description, one note per
    knob changed: for a mode's `Mode.upgrade_state` when its own wording of a knob changed.
    A description is the mode's words, never an edit's choice, so an old state runs as it
    ran. ``(state, [])`` when no description holds ``old``."""
    stale = sorted(name for name, entry in (state.get("knobs") or {}).items()
                   if old in str(((entry or {}).get("spec") or {}).get("description") or ""))
    if not stale:
        return dict(state), []
    state = copy.deepcopy(dict(state))
    for name in stale:
        spec = state["knobs"][name]["spec"]
        spec["description"] = str(spec["description"]).replace(old, new)
    return state, [f"{name}'s description now reads {new!r} where it read {old!r}"
                   for name in stale]


def record_state_upgrades(workdir: Path, notes: Any) -> None:
    """Record in ``workdir`` what a saved state's upgrade changed (`Mode.upgrade_state`),
    so a run of an upgraded state says so; nothing when nothing changed."""
    if not notes:
        return
    import json

    path = Path(workdir) / STATE_UPGRADES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(notes), indent=2) + "\n")


def graph_identity(state: dict) -> dict:
    """Strip the steering block from all ``prompt_template`` values for comparison.

    ``progress.json`` stores the transformed graph (with steering baked in via
    ``for_run`` at ``executor.py:796``). Ledger additions must not count as
    "graph or instructions changed".
    """
    import copy as _copy
    from refactory_dsh.steering import strip_steering
    state = _copy.deepcopy(state)
    for node in (state.get("nodes") or {}).values():
        if isinstance(node, dict) and "prompt_template" in node:
            node["prompt_template"] = strip_steering(node["prompt_template"])
    return state


class StateError(ValueError):
    """A state dict is not a valid state for this mode."""


@dataclass
class RunResult:
    """What one inner run produced: the facts, the score, and how the run went."""

    facts: dict[str, Any] = field(default_factory=dict)
    iterations: int = 0
    duration_s: float = 0.0
    exit_ok: bool = True
    error: str | None = None
    workdir: Path | None = None
    score: float = 0.0
    #: How many model calls the run made, so an inserted agent node's cost is a
    #: reported number rather than something a reader has to infer from wall clock.
    model_calls: int = 0
    #: The gate id that stopped the run, when a user gate had no verdict.
    gate_stop: str | None = None
    #: Whether the run was halted by a ``halt`` verdict.
    halted: bool = False
    #: Each gate's last verdict, as the spine's checkpoint keeps them (`gate_verdicts`).
    gate_verdicts: dict[str, str] = field(default_factory=dict)
    #: The gates whose last ``proceed`` came from running out of reloops (``on_exhausted:
    #: continue``), not from a pass (`RunRecord.gate_exhausted`).
    gate_exhausted: list[str] = field(default_factory=list)
    #: Per-item records from a data-node evaluation (F6).
    item_records: list[dict[str, Any]] = field(default_factory=list)
    #: What stopped the run before it finished: ``'inactivity'`` or ``'backstop'``,
    #: or ``None`` when the run completed or was stopped for another reason.
    timeout_kind: str | None = None
    #: False when the run finished but its independent verifier did not pass the result
    #: (``reviews/verification-result.json``, C60); None when nothing says either way.
    verified: bool | None = None

    @property
    def outcome(self) -> str:
        """``done``, ``done, unverified``, ``draft`` or ``failed``,
        as the spine's run ending says them."""
        if not self.exit_ok:
            if str(self.facts.get("install_result")) == "delivered-draft":
                return "draft"
            return "failed"
        return "done, unverified" if self.verified is False else "done"


class _Values:
    """Attribute access to a mode's current parameter values."""

    def __init__(self, values: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_values", values)

    def __getattr__(self, name: str) -> Any:
        values = object.__getattribute__(self, "_values")
        if name not in values:
            known = ", ".join(sorted(values)) or "none"
            raise AttributeError(f"no knob {name!r}; declared knobs: {known}")
        return values[name]

    def __getitem__(self, name: str) -> Any:
        return getattr(self, name)


class Mode:
    """Base class for a mode. Subclasses declare knobs, build, score."""

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""

    #: Why this mode is deliberately unscored, or empty when it is scored.
    #:
    #: A mode with no ``score()`` produces no signal, so the outer loop cannot
    #: search it and a created package containing one is refused. That is the right
    #: default. But some modes are *about* producing something rather than about
    #: maximising a number — a mode that writes a package is judged by whether the
    #: package works — and those are unscored on purpose. Saying so here turns an
    #: inference ("it happens not to override score") into a declaration the
    #: registry, the sandbox and a reader can all check.
    unscored_reason: ClassVar[str] = ""
    #: What ``score()`` measures, for a scored mode with no Task-bound data pass:
    #: ``{name: Metric(description, direction)}``, with ``constraints`` and an
    #: ``objective`` as a Task declares them (`refactory_dsh.objective`,
    #: docs/objectives.md). A mode whose data passes are bound to Tasks leaves these
    #: empty: its Tasks declare what is measured. The outer loop refuses a mode with
    #: neither.
    metrics: ClassVar[Mapping[str, Any]] = MappingProxyType({})
    constraints: ClassVar[Mapping[str, str]] = MappingProxyType({})
    objective: ClassVar[Any] = None
    #: The paths a run's change may touch, as globs relative to what it changes (C59):
    #: the package check refuses a change outside them (a stray ``explanation.txt``),
    #: and a mode that makes a change without declaring them. Empty for a mode that
    #: makes no change.
    output_scope: ClassVar[tuple[str, ...]] = ()
    #: What `upgrade_state` changed in the state this instance loaded, one note each;
    #: empty for a state that needed nothing (a fresh build among them).
    state_upgrades: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        from refactory_dsh.objective import declaration

        # A declaration that cannot be used is refused where the mode is defined.
        declaration(cls, per_item=False)

    def __init__(
        self,
        state: dict[str, Any] | None = None,
        *,
        knobs: dict[str, Any] | None = None,
    ) -> None:
        if knobs is not None and state is not None:
            raise StateError("Mode() takes knobs= or state=, not both")
        if state is None:
            self._knobs = self._declared_entries()
            self._ports = [port.to_state() for port in self.ports()]
            self._memory = [declared.to_state() for declared in self.memory()]
            self._graph_state = self.build().to_state()
            # F14: Auto-declare a system-prompt knob on every agent node.
            self._auto_system_prompt_knobs()
            if knobs:
                self._apply_knob_values(knobs)
        else:
            # A recorded snapshot (module docstring).
            self._knobs: dict[str, dict[str, Any]] = {}
            self._ports: list[dict[str, Any]] = []
            self._memory: list[dict[str, Any]] = []
            self._graph_state: dict[str, Any] = {}
            self.load_state_dict(state)

    def _auto_system_prompt_knobs(self) -> None:
        """Auto-declare a system-prompt knob on every agent node (F14)."""
        from dataclasses import replace as _replace

        auto = auto_system_prompt_knobs(self._graph_state, set(self._knobs))
        if not auto:
            return
        graph = Graph.from_state(self._graph_state)
        for auto_name, default_value in auto.items():
            knob = Knob(default_value, "str",
                        description=f"system prompt for {auto_name.rsplit('__', 1)[0]}")
            self._knobs[auto_name] = {"value": knob.default, "spec": knob.spec()}
            node_id = auto_name.rsplit("__system_prompt", 1)[0]
            node = graph.nodes[node_id]
            # Code that already names the knob on the node (as written-back code does, to
            # keep the order a search left) is not given it twice.
            binding = ("system_prompt_template", auto_name)
            graph.nodes[node_id] = _replace(
                node,
                knobs=node.knobs if auto_name in node.knobs else (*node.knobs, auto_name),
                field_bindings=(node.field_bindings if binding in node.field_bindings
                                else (*node.field_bindings, binding)),
            )
        self._graph_state = graph.to_state()

    # ── the author's surface ───────────────────────────────────────────────
    @classmethod
    def declare(cls) -> dict[str, Knob]:
        """The parameters this mode exposes. Override to declare knobs."""
        return {}

    def build(self) -> Graph:
        """Construct the starting architecture. Pure: no I/O, no randomness."""
        raise NotImplementedError(f"{type(self).__name__} does not implement build()")

    def score(self, run: RunResult) -> float:
        """Turn one run into the number the outer loop maximizes.

        The default means "unscored": a mode that does not override this produces
        no signal, and the loop reports that rather than searching a constant.
        """
        return 0.0

    def invariants(self) -> tuple[Invariant, ...]:
        """Mode-declared rules the validator checks on every candidate."""
        return ()

    def protected_nodes(self) -> tuple[str, ...]:
        """Node ids no structure edit may remove, rewire or replace.

        The parts a search must not touch because the score, or what the score is
        about, depends on them: the step that extracts the graded answer, the run's
        last step, the data pass that iterates the items. An edit that deletes one,
        changes its declaration or its out-edges, moves a knob it reads, or lets a run
        reach a terminal without it when every run used to pass through it is refused
        with ``E-protected`` (`nn.edits.protected_violation`). Nodes may still be
        inserted before one. Empty by default: nothing is protected.
        """
        return ()

    def grader_nodes(self) -> tuple[str, ...]:
        """Node ids that compute or hold the grade (a scorer, a judge that sees the
        answer). They may read grader-derived data, and everything they write or produce
        is grader-derived: no node outside the grader side may consume it (V17). The data
        nodes and the protected nodes are on the grader side already. Empty by default.
        """
        return ()

    def claude_code_versions(self) -> dict[str, str]:
        """The Claude Code version each named agent step must run on when its route is
        ``claude_code``, exactly as ``claude --version`` reports it: a mode that reproduces
        another harness pins the one that harness ran, since its system prompt and tool
        text change between versions. Every entry point that runs a mode's graph
        (optimize, run/ceo, the console's open, design, create, edit) refuses, before the
        run directory exists, a run whose Claude Code for such a step reports another
        version, or none (`workers.claude_code_preflight`). Empty by default.
        """
        return {}

    def edit_protected(self) -> tuple[str, ...]:
        """The nodes no edit may remove, rewire or replace: the protected nodes and the
        grader nodes, since grader status follows a node's id and an edit that could
        rebuild a grader node could give its own node that status. Their knobs hold too
        (``Optimizer.attempt``)."""
        return tuple(dict.fromkeys((*self.protected_nodes(), *self.grader_nodes())))

    def grader_scope(self) -> dict[str, tuple[str, ...]]:
        """The validator's V17 arguments for this mode: ``grader_side`` (the protected and
        grader nodes, which may consume grader-derived data) and ``graders``."""
        graders = tuple(self.grader_nodes())
        return {"grader_side": (*self.protected_nodes(), *graders), "graders": graders}

    def edit_policy(self) -> str:
        """Which edit preset the outer loop may use on this mode."""
        return "broad"

    def insertable(self) -> tuple[Node, ...]:
        """Nodes a structural edit may insert into this mode.

        Declaring these is what makes random structural search possible at all:
        without a candidate block the optimizer has nothing legal to add, and
        inventing one would mean inserting an op that does not exist.
        """
        return ()

    def guidance(self) -> str:
        """Facts about the mode that the surface cannot say (what a knob feeds, which steps
        are protected, what a frozen knob fixes), shown to the proposer under "About this
        mode". Facts only: it ranks no lever above another.
        """
        return ""

    def preferred_edits(self) -> tuple[str, ...]:
        """Edit operations worth trying first, if the author has an opinion.

        A prior, not a restriction: an optimizer is free to use anything in the
        catalogue, and a sampler uses these to weight its choice.
        """
        return ()

    def memory(self) -> tuple[Memory, ...]:
        """Namespaces this mode may remember, each with a retention policy.

        Declared rather than implicit: a cross-run prior needs a named place to
        live and a stated life, or it becomes a private convention somebody
        invented. ``run`` is scoped to one inner run, ``project`` to the project,
        ``global`` across projects.
        """
        return ()

    def ports(self) -> tuple[Port, ...]:
        """What this mode publishes, so a reader knows what a run produced.

        A port names an artifact and its media type. Without one, a run's outputs
        are inferred from file writes, which is not the same as saying what the run
        produced -- and it is what a GUI and a downstream mode read.
        """
        return ()

    # ── parameters ─────────────────────────────────────────────────────────
    def _declared_entries(self) -> dict[str, dict[str, Any]]:
        return {
            name: {"value": knob.default, "spec": knob.spec()}
            for name, knob in self.declare().items()
        }

    def _apply_knob_values(self, knob_values: dict[str, Any]) -> None:
        """Set knob values, checking each against the declared spec.

        String values are converted to the knob's kind first (CLI ``--knob``
        passes ``NAME=VALUE`` where the value is always a string).
        """
        for name, value in knob_values.items():
            if name not in self._knobs:
                known = ", ".join(sorted(self._knobs)) or "none"
                raise StateError(f"no knob {name!r}; declared knobs: {known}")
            knob = Knob.from_spec(self._knobs[name]["spec"])
            if isinstance(value, str) and knob.kind != "str":
                value = _text_to_kind(knob, value)
            try:
                coerced = knob.coerce(value)
            except KnobError as exc:
                raise StateError(f"knob {name!r}: {exc}") from exc
            self._knobs[name]["value"] = coerced

    @property
    def k(self) -> _Values:
        """Current parameter values, by name: ``self.k.grid``."""
        return _Values(self.values())

    def values(self) -> dict[str, Any]:
        return {name: entry["value"] for name, entry in self._knobs.items()}

    def parameters(self) -> dict[str, Knob]:
        """The write surface: what an optimizer is allowed to move."""
        return {name: Knob.from_spec(entry["spec"]) for name, entry in self._knobs.items()}

    def knob(self, name: str) -> Knob:
        try:
            return Knob.from_spec(self._knobs[name]["spec"])
        except KeyError as exc:
            raise KnobError(f"no knob {name!r} on {type(self).__name__}") from exc

    def knob_names(self) -> list[str]:
        return sorted(self._knobs)

    def is_scored(self) -> bool:
        """Whether this mode overrides :meth:`score`."""
        return type(self).score is not Mode.score

    # ── structure ──────────────────────────────────────────────────────────
    def graph(self) -> Graph:
        """The architecture as a runnable graph."""
        return Graph.from_state(self._graph_state)

    # ── running ────────────────────────────────────────────────────────────
    def run(
        self,
        workdir: Path,
        *,
        model: Any = None,
        task: Mapping[str, Any] | None = None,
        memory: Any = None,
        **kwargs: Any,
    ) -> RunResult:
        """Execute the built graph once: this is the forward pass.

        A required knob the run has no value for -- in its task or its knobs, which
        carry the same facts -- or an empty or blank one, is refused before the work
        directory is created. Its declared default is a placeholder, never a value.
        """
        from refactory_dsh.nn.knob import check_required_knobs

        declared = self.parameters()
        given = {**self.values(), **{name: value for name, value in (task or {}).items()
                                     if name in declared and value not in (None, "")}}
        violations = check_required_knobs(declared, given)
        if violations:
            raise ValueError(f"refactory: {violations[0][1]}")

        from .executor import execute

        record_state_upgrades(Path(workdir), self.state_upgrades)
        # A mode create built runs its agents confined to the run folder, on the walker as
        # on the spine (`refactory_dsh.run_confine`).
        from refactory_dsh.run_confine import mark_run, package_root
        from refactory_dsh import secrets as _secrets

        import os as _os
        _pkg_name, _pkg_root = package_root(self)
        _secret_names, _granted = _secrets.grant_at_start(_pkg_root, _pkg_name, dict(_os.environ))
        if _secret_names:
            Path(workdir).mkdir(parents=True, exist_ok=True)
            _secrets.record_names(Path(workdir), _secret_names)

        knobs = self.values()
        _graph = self.graph()
        if mark_run(Path(workdir), self, granted_secrets=_secret_names, graph=_graph,
                    require=True):
            # Its inputs are copied into the run first, and its knobs name the copies.
            from refactory_dsh.run_confine import copy_inputs

            knobs = copy_inputs(Path(workdir), self, knobs)
        return execute(
            _graph, Path(workdir), knobs=knobs,
            model=model, task=task, memory=memory, **kwargs,
        )

    @classmethod
    def resume(
        cls, workdir: Path, *, model: Any = None, max_steps: int = 2000,
        resource_limits: Any = None, enable_recovery: bool = False, acknowledged: bool = False,
    ) -> "RunResult":
        """Continue a run where it failed, from the record it left in its directory.

        An authoring run's artifacts persist per node, so the expensive part of a
        failed run is the nodes that already ran. This reads
        ``.refactory/progress.json`` — the node that failed, the facts, the knobs and
        the task — and starts there. A missing record is refused by name rather than
        silently replaying the whole graph.

        A node whose outcome is unknown (the walk died in it, or saw it time out) is
        refused unless ``acknowledged``: a person inspected its side effects and set
        aside what it left (the product's ``recovery.acknowledge_walked``). A run that
        completed resumes to its result, as the spine's does.
        """
        import json

        from .executor import PROGRESS, execute

        path = Path(workdir) / PROGRESS
        if not path.exists():
            raise ValueError(
                f"no run to resume: {path} does not exist, so there is no record of "
                "where the run got to"
            )
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not readable JSON: {exc}") from exc
        node = str(record.get("node") or "").strip()
        if record.get("outcome") == "completed":
            from .record import RunRecord

            return RunResult(facts=dict(record.get("facts") or {}), exit_ok=True, workdir=Path(workdir),
                             gate_verdicts=dict(RunRecord.from_progress(record).gate_verdicts))
        if record.get("outcome") in ("running", "unknown") and not acknowledged:
            raise ValueError(
                f"node {node!r} has an unknown side-effect outcome; inspect its artifacts "
                "before an explicit restart; automatic replay refused"
            )
        branches = record.get("branches") or {}
        if any(branch.get("status") not in ("queued", "not-started") for branch in branches.values()):
            raise ValueError(
                "partial fork recovery needs per-branch outcome review; automatic replay "
                "would repeat completed or unknown side effects and is refused"
            )
        if not node:
            raise ValueError(f"{path} names no node to resume at")
        if record.get("error"):
            # The recorded node failed; resume *at* it, because its work is what is
            # missing. A record with no error means the run finished or was stopped
            # between nodes, and the recorded node is the one still due.
            pass
        import os as _os
        from refactory_dsh import secrets as _secrets
        from refactory_dsh.run_confine import package_root as _package_root
        _pkg_name, _pkg_root = _package_root(cls)
        _secret_names, _granted_resume = _secrets.grant_at_start(
            _pkg_root, _pkg_name, dict(_os.environ))
        _recorded = _secrets.recorded_names(Path(workdir))
        if set(_recorded) != set(_secret_names):
            _secrets.cleanup()
            raise RuntimeError(
                f"refactory: the run's secrets record names {sorted(_recorded)} "
                f"but the package declares {sorted(_secret_names)}; "
                f"refusing to resume with a mismatched secrets record"
            )
        mode = cls()
        state = mode.state_dict()
        for name, value in (record.get("knobs") or {}).items():
            if name in state.get("knobs", {}):
                state["knobs"][name]["value"] = value
        mode.load_state_dict(state)
        from refactory_dsh.steering import for_run

        graph = for_run(mode.graph(), Path(workdir))
        if record.get("graph") is not None and graph_identity(record["graph"]) != graph_identity(graph.to_state()):
            raise ValueError("graph or instructions changed; dependent results are invalid; start a new run")
        source_manifest = Path(workdir) / "source-manifest.json"
        if source_manifest.exists():
            source = json.loads(source_manifest.read_text())
            if source.get("source_project"):
                from refactory_dsh.paths import _source_manifest

                if _source_manifest(Path(source["source_project"])) != source.get("files"):
                    raise ValueError("source project changed; dependent results are invalid; start a new run")
        from refactory_dsh.budgets import LEDGER, ResourceLimits, RunBudget

        budget = RunBudget.inherited(model)
        # Direct Python/legacy CLI authoring resumes use their recorded routes,
        # just as interactive/console recovery does. Later project edits are not
        # permission to change the identity of completed work.
        if record.get("model_context"):
            from refactory_dsh.model import DshModelClient
            model = DshModelClient(**record["model_context"])
            if budget is not None:
                model = model.with_budget(budget)
        owns_budget = budget is None and (Path(workdir) / LEDGER).exists()
        if owns_budget:
            budget = RunBudget.from_path(Path(workdir) / LEDGER)
            limits = resource_limits if isinstance(resource_limits, ResourceLimits) else ResourceLimits.from_dict(resource_limits) if resource_limits is not None else None
            budget.resume(limits)
            if callable(getattr(model, "with_budget", None)):
                model = model.with_budget(budget)
            resource_limits = budget.limits
        from refactory_dsh.run_preparation import saved_run_config

        try:
            return execute(
                mode.graph(), Path(workdir), knobs=mode.values(), model=model,
                facts=dict(record.get("facts") or {}), task=dict(record.get("task") or {}),
                start=node, max_steps=max_steps, resource_limits=resource_limits,
                enable_recovery=enable_recovery,
                omit_steering=bool(saved_run_config(Path(workdir)).get("omit_steering", False)),
            )
        finally:
            if owns_budget and budget is not None:
                budget.pause()

    def evaluate(
        self,
        workdir: Path,
        *,
        model: Any = None,
        task: Mapping[str, Any] | None = None,
        memory: Any = None,
        **kwargs: Any,
    ) -> RunResult:
        """Run once and put :meth:`score` on the result.

        A run that did not complete is left at score 0 with its error recorded, so
        "ran and scored badly" and "never ran" stay distinguishable. A ``score()``
        that raises is a failed run too, rather than a crash of the loop.
        """
        result = self.run(workdir, model=model, task=task, memory=memory, **kwargs)
        if not result.exit_ok:
            return result
        try:
            result.score = float(self.score(result))
        except Exception as exc:
            result.exit_ok = False
            result.error = f"score() raised {type(exc).__name__}: {exc}"
        return result

    # ── state ──────────────────────────────────────────────────────────────
    def port_declarations(self) -> tuple[Port, ...]:
        """The ports as they stand, from the state."""
        return tuple(Port.from_state(entry) for entry in self._ports)

    def memory_declarations(self) -> tuple[Memory, ...]:
        """The memory namespaces as they stand, from the state."""
        return tuple(Memory.from_state(entry) for entry in self._memory)

    def state_dict(self) -> dict[str, Any]:
        """The whole state: architecture, parameters, and the declared surface.

        ``ports`` and ``memory`` travel with it because a run has to act on them --
        a port says what to publish, a memory says what may be kept and for how
        long -- and because the validator checks the ports against the graph.
        """
        return {
            "version": STATE_VERSION,
            "graph": copy.deepcopy(self._graph_state),
            "knobs": copy.deepcopy(self._knobs),
            "ports": copy.deepcopy(self._ports),
            "memory": copy.deepcopy(self._memory),
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        strict: bool = True,
    ) -> None:
        """Adopt ``state``. With ``strict``, anything unexpected is an error.

        Strictness is the detector for "the optimizer wrote something it should
        not have": an unknown node field, an unknown knob, an unknown entry key
        and an out-of-bounds value all fail here rather than quietly running.
        """
        if not isinstance(state, Mapping):
            raise StateError(f"a state dict must be a mapping, got {type(state).__name__}")
        state, notes = type(self).upgrade_state(state)
        self.state_upgrades = tuple(notes)
        if notes:
            import warnings

            warnings.warn(f"{self.name}: a saved state was upgraded: {'; '.join(notes)}",
                          UserWarning, stacklevel=2)
        unknown = sorted(set(state) - _TOP_LEVEL)
        if unknown and strict:
            raise StateError(f"unknown state dict field(s): {unknown}")
        version = state.get("version")
        if version != STATE_VERSION:
            raise StateError(
                f"state version {version!r} is not {STATE_VERSION}; "
                "this state was written by a different layout"
            )
        if "graph" not in state:
            raise StateError("a state dict needs a 'graph'")

        try:
            graph = Graph.from_state(state["graph"])
        except GraphError as exc:
            raise StateError(f"the graph is not readable: {exc}") from exc

        knobs: dict[str, dict[str, Any]] = {}
        for name, entry in (state.get("knobs") or {}).items():
            if not isinstance(entry, Mapping) or "spec" not in entry:
                raise StateError(f"knob {name!r} needs a 'value' and a 'spec'")
            extra = sorted(set(entry) - _KNOB_ENTRY)
            if extra and strict:
                raise StateError(f"knob {name!r} has unknown field(s): {extra}")
            knob = Knob.from_spec(dict(entry["spec"]))
            try:
                value = knob.coerce(entry.get("value", knob.default))
            except KnobError as exc:
                raise StateError(f"knob {name!r}: {exc}") from exc
            knobs[name] = {"value": value, "spec": knob.spec()}

        self._ports = [Port.from_state(entry).to_state() for entry in state.get("ports") or ()]
        self._memory = [
            Memory.from_state(entry).to_state() for entry in state.get("memory") or ()
        ]
        self._graph_state = graph.to_state()
        self._knobs = knobs

    @classmethod
    def upgrade_state(cls, state: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """``state`` as an earlier version of this mode saved it, brought up to what this
        version's own ops require, with one note per change; ``(state, [])`` when it needs
        nothing (the default). Only a declaration the mode's own code now needs may be
        added (a file an op reads that it did not have to declare before) -- never a
        change to anything an edit chose -- so an old state runs as it ran.
        `load_state_dict` applies it on the walker, `dsh_runtime.evaluate_on_dsh` on the
        spine, and each run records the notes (`record_state_upgrades`)."""
        return dict(state), []

    def clone(self) -> "Mode":
        """A fresh instance holding a copy of this state."""
        return type(self)(state=copy.deepcopy(self.state_dict()))

    def describe(self) -> dict[str, Any]:
        """A summary for the optimizer's prompt: surface, structure, score."""
        graph = self.graph()
        knobs: dict[str, dict[str, Any]] = {}
        for name, entry in sorted(self._knobs.items()):
            knob = Knob.from_spec(entry["spec"])
            low, high = knob.range()
            knobs[name] = {
                "value": entry["value"],
                "default": knob.default,
                "kind": knob.kind,
                # Named separately: an enum has members, a str knob may declare
                # values, and a numeric knob is a range. One overloaded "bounds"
                # field made an optimizer author guess which they were looking at.
                "values": list(knob.accepted()),
                "range": [low, high],
                "frozen": knob.frozen,
                "description": knob.description,
            }
        return {
            "mode": type(self).__name__,
            "knobs": knobs,
            "nodes": [
                {
                    "id": node.id,
                    "kind": node.kind,
                    "role": node.role,
                    "call": node.call or node.evaluator,
                    "knobs": list(node.knobs),
                    "notes": node.notes,
                    # Who answers a gate: `fn` runs its evaluator, `user` is put to a
                    # person, `agent` to the running agent. Named for a gate only --
                    # every other kind defaults to `fn` and it would say nothing.
                    **({"gate_kind": node.gate_kind} if node.kind == "gate" else {}),
                }
                for node in (graph.nodes[nid] for nid in sorted(graph.nodes))
            ],
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "condition": edge.condition,
                }
                for edge in sorted(graph.edges, key=lambda e: e.key())
            ],
            "ports": list(self._ports),
            "memory": list(self._memory),
            "guidance": self.guidance(),
            "preferred_edits": list(self.preferred_edits()),
            "scored": self.is_scored(),
        }
