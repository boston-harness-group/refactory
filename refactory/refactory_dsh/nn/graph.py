"""The structure of a mode: nodes, edges, and their canonical serialization.

The graph is data. An optimizer edits this data, never Python source, which is
what makes a candidate revertible, diffable and exactly validatable.

Serialization is canonical: nodes are sorted by id and edges by
``(source, target, condition)``. Canonical form is what makes
``build() -> state -> build()`` an identity rather than an approximation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

from refactory_dsh.tool_policy import POLICIES as TOOL_POLICIES

#: The node kinds a mode may declare. `fork`/`join` are a barrier pair and
#: `data` iterates a subgraph once per item; all three are executed by the
#: runtime, and they are kinds here because a mode has to be able to declare
#: them (create-v2 forks its three reviews, and a dataset mode is a DataNode).
NODE_KINDS = ("op", "agent", "gate", "fork", "join", "data")

#: Who answers a gate: the evaluated function, a person, or the running agent.
GATE_KINDS = ("fn", "user", "agent")

#: What a gate does when a reloop would pass its ``max_iterations`` (`Node.on_exhausted`).
ON_EXHAUSTED = ("continue", "fail_item", "halt")

#: The gate out-edge an exhausted ``continue`` gate takes.
PROCEED = "proceed"

#: The evaluator of a fallback gate (`Graph.fallback_gate`): it answers `FALLBACK` when
#: the step before it failed rather than timed out (`nn.operators.step_failed`).
FALLBACK_GATE_CALL = "refactory_dsh.nn.operators:step_failed"
#: The verdict, and the edge, of a fallback gate that leads to the fallback step.
FALLBACK = "fallback"

#: The failures an agent node may declare a retry on (`Node.retry`): ``timeout`` (the
#: session went silent past the inactivity limit, or ran out of a per-completion limit;
#: or reached the node's own declared `timeout_s`, the pipeline's limit, recorded
#: ``declared_timeout``; each retry's limit is ``timeout_factor`` times the last),
#: ``crash`` (the worker or product failed: an invalid result, a worker error),
#: ``output_limit`` (the model used its whole output allowance without answering) and
#: ``turn_cap`` (the agent used its whole turn cap without finishing). ``output_limit``
#: and ``turn_cap`` are the model failing the question, which a graph should fix, so
#: they are retried only when a step opts in. A model that answered wrongly answers
#: wrongly again, and a wire that kept failing or a key the provider refuses fails the
#: same way, so none of those is retried (`node_retry.failure_kind`).
RETRY_ON = ("crash", "output_limit", "timeout", "turn_cap")

#: The most retries one node may declare, and the largest factor its limit may grow by
#: per retry. A bound, so a declared rule cannot hold a run for an unbounded time. Four
#: retries is five attempts, as SkillOpt's model wrapper makes per call (the
#: SpreadsheetBench solver declares it).
MAX_RETRY_TIMES = 4
MAX_TIMEOUT_FACTOR = 10

#: How many fresh sessions an agent step in a data pass gets, by default, when its
#: session crashes: two, so a step that crashes a third of the time is left unanswered
#: for about one item in thirty, and the item's time stays bounded at three sessions. An
#: agent's crash used to end its item; the item is the unit an optimizer is scored on,
#: so one flaky session cost a whole item's score (`Graph.retry_rule`). A timeout is not
#: retried by default: a node's `timeout_s` is a bound its author chose, and three
#: sessions under it would triple the item's wall without saying so.
PASS_RETRY_TIMES = 2


def retry_declaration(value: Any) -> dict[str, Any] | None:
    """A retry declaration in its one canonical form, or None for no retry.

    A mapping of ``on`` (the failures it answers, from `RETRY_ON`), ``times`` (how many
    retries) and ``timeout_factor`` (how much longer each retry's session limit is than
    the last one's). Unset keys take ``on: ["timeout"]``, ``times: 1`` and
    ``timeout_factor: 2``. ``times: 0`` declares no retry at all, which turns off the
    default a data pass gives its agent steps (`Graph.retry_rule`). Canonical -- ``on``
    sorted, a whole factor an integer -- so a rule written two ways serializes, and
    therefore identifies a candidate, one way. Raises ``ValueError`` saying what is wrong.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"a retry is a mapping of on, times and timeout_factor, not {value!r}")
    unknown = sorted(set(value) - {"on", "times", "timeout_factor", "keep_workspace"})
    if unknown:
        raise ValueError(f"a retry takes on, times, timeout_factor and keep_workspace; unknown: {unknown}")
    on = value.get("on", ["timeout"])
    if isinstance(on, str) or not isinstance(on, (list, tuple)) or not on:
        raise ValueError(f"a retry's 'on' is a non-empty list of failures, not {on!r}")
    strange = sorted({str(item) for item in on} - set(RETRY_ON))
    if strange:
        raise ValueError(f"a retry can answer {list(RETRY_ON)} only; unknown: {strange}")
    times = value.get("times", 1)
    if isinstance(times, bool) or not isinstance(times, int) or not 0 <= times <= MAX_RETRY_TIMES:
        raise ValueError(f"a retry's 'times' is a whole number from 0 (no retry) to "
                         f"{MAX_RETRY_TIMES}, not {times!r}")
    factor = value.get("timeout_factor", 2)
    if (isinstance(factor, bool) or not isinstance(factor, (int, float))
            or not 1 <= factor <= MAX_TIMEOUT_FACTOR):
        raise ValueError(f"a retry's 'timeout_factor' is a number from 1 to {MAX_TIMEOUT_FACTOR}, "
                         f"not {factor!r}")
    if float(factor).is_integer():
        factor = int(factor)
    keep_workspace = value.get("keep_workspace", False)
    if not isinstance(keep_workspace, bool):
        raise ValueError(f"a retry's 'keep_workspace' is true or false, not {keep_workspace!r}")
    # Written only when set, so a rule that does not keep its workspace reads as before.
    return {"on": sorted({str(item) for item in on}), "times": times, "timeout_factor": factor,
            **({"keep_workspace": True} if keep_workspace else {})}

def retry_safe(node: "Node") -> bool:
    """Whether running ``node`` again in a fresh session cannot start from what a failed
    session left: its only effect is its own declared report files (``outputs_only``),
    each attempt gets a fresh workspace, or its model changes nothing that outlives its
    session (``tool_policy`` ``none`` or ``refused``), so its only effect is the reply the
    runtime captures."""
    return bool(node.outputs_only or node.workspace is not None
                or node.tool_policy in TOOL_POLICIES)

#: What an agent step's own route may set (`Node.route`): its model, reasoning effort and
#: output cap, each a value the run's routes already use (`workers.step_route_refusal`).
STEP_ROUTE_FIELDS = ("model", "effort", "max_completion_tokens")
#: Route settings a mode may bind to a frozen knob of its own instead (``field_bindings``
#: ``("route.<field>", knob)``, `Node.bound_route`), so the value reaches the step's route
#: on both runtimes: its output cap, Claude Code's thinking budget (a claude_code
#: route's ``max_thinking_tokens``), and Claude Code's turn cap and Bash limits (its
#: ``max_turns``, ``bash_timeout_ms``, ``bash_output_chars``). An int knob; 0 sets nothing.
#: A search never chooses one of Claude Code's settings (`workers.StepRoutes` offers none).
CLAUDE_CODE_ROUTE_FIELDS = ("max_thinking_tokens", "max_turns", "bash_timeout_ms",
                            "bash_output_chars")
BOUND_ROUTE_FIELDS = ("max_completion_tokens", *CLAUDE_CODE_ROUTE_FIELDS)
#: Every field a step's route may hold.
ROUTE_DECLARATION_FIELDS = (*STEP_ROUTE_FIELDS, *CLAUDE_CODE_ROUTE_FIELDS)
#: Whole-number fields of a step's route.
_WHOLE_ROUTE_FIELDS = ("max_completion_tokens", *CLAUDE_CODE_ROUTE_FIELDS)


def route_declaration(value: Any) -> dict[str, str] | None:
    """A step route in its one canonical form (only the fields it sets, each a nonempty
    string; a cap given as a whole number becomes its text), or None for none."""
    if value is None or value == {}:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"a step's route is an object of {list(ROUTE_DECLARATION_FIELDS)}, "
                         f"not {value!r}")
    unknown = sorted(set(value) - set(ROUTE_DECLARATION_FIELDS))
    if unknown:
        raise ValueError(f"a step's route sets {list(ROUTE_DECLARATION_FIELDS)}; unknown: {unknown}")
    out = {}
    for key in ROUTE_DECLARATION_FIELDS:
        given = value.get(key)
        if given is None or given == "":
            continue
        if key in _WHOLE_ROUTE_FIELDS and isinstance(given, int) and not isinstance(given, bool):
            given = str(given)
        if not isinstance(given, str) or (key in _WHOLE_ROUTE_FIELDS
                                          and not (given.isdigit() and int(given) > 0)):
            raise ValueError(f"a step's route {key!r} is " + (
                "a positive whole number" if key in _WHOLE_ROUTE_FIELDS else "a string")
                + f", not {given!r}")
        out[key] = given
    return out or None


#: Where an agent node works (`Node.workspace`). ``none`` is the run directory, as
#: every node had before workspaces; ``scratch`` is a fresh empty folder per dispatch;
#: ``clone`` is a prepared clone of the run's worktree (`refactory_dsh.workspace`).
WORKSPACE_KINDS = ("none", "scratch", "clone")

#: What a ``clone`` workspace is a clone of: the run's last attempt, or its base.
WORKSPACE_OF = ("attempt", "base")

#: How a workspace's work becomes the node's output: its declared writes copied out of
#: it (``files``), or the clone's diff written as the node's answer file (``diff``).
WORKSPACE_COLLECT = ("files", "diff")


def workspace_declaration(value: Any) -> dict[str, str] | None:
    """A workspace declaration in its one canonical form, or None for ``none``.

    Accepts the kind alone (``"scratch"``) or a mapping of ``kind``, ``of`` and
    ``collect``. ``of`` defaults to ``attempt`` and belongs to a clone only;
    ``collect`` defaults to ``files``, and ``diff`` needs a clone, the only kind with a
    base to diff against. Canonical, so a declaration written two ways serializes, and
    therefore identifies a candidate, one way. Raises ``ValueError`` saying what is
    wrong.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = {"kind": value}
    if not isinstance(value, dict):
        raise ValueError(f"a workspace is a kind or a mapping of kind, of and collect, not {value!r}")
    unknown = sorted(set(value) - {"kind", "of", "collect"})
    if unknown:
        raise ValueError(f"a workspace takes kind, of and collect; unknown: {unknown}")
    kind = value.get("kind", "none")
    if kind not in WORKSPACE_KINDS:
        raise ValueError(f"unknown workspace kind {kind!r}; known: {list(WORKSPACE_KINDS)}")
    if kind == "none":
        if len(value) > 1:
            raise ValueError("a 'none' workspace takes no 'of' or 'collect': the node works in the run directory")
        return None
    collect = value.get("collect", "files")
    if collect not in WORKSPACE_COLLECT:
        raise ValueError(f"unknown workspace collect {collect!r}; known: {list(WORKSPACE_COLLECT)}")
    if kind == "clone":
        of = value.get("of", "attempt")
        if of not in WORKSPACE_OF:
            raise ValueError(f"unknown clone workspace 'of' {of!r}; known: {list(WORKSPACE_OF)}")
        return {"kind": kind, "of": of, "collect": collect}
    if "of" in value:
        raise ValueError("only a 'clone' workspace takes 'of'")
    if collect == "diff":
        raise ValueError("'collect: diff' needs a clone, which has a base to diff against; "
                         "a scratch workspace collects its files")
    return {"kind": kind, "collect": collect}

#: Who answers a gate. ``fn`` runs the evaluator and routes by its verdict; ``user``
#: is a pause the person answers while using the mode; ``agent`` is one the running
#: agent answers. Only ``fn`` can be answered with nobody present, which is why the
#: other two are refused by a headless run that has not been given a verdict.

_NODE_FIELDS = frozenset(
    {
        "id",
        "kind",
        "call",
        "evaluator",
        "gate_kind",
        "knobs",
        "reads",
        "required_reads",
        "writes",
        "produces",
        "prompt_template",
        "role",
        "resource_role",
        "tools",
        "max_iterations",
        "on_exhausted",
        "notes",
        "gate_ask",
        "blocking",
        "score_effect",
        "targets",
        "optional_targets",
        "sources",
        "subgraph_entry",
        "subgraph_exit",
        "task_ref",
        "source_path",
        "source_format",
        "inline_items",
        "limit",
        "feedback_keys",
        "timeout_s",
        "retry",
        "outputs_only",
        "workspace",
        "route",
        "system_prompt_template",
        "tool_policy",
        "keeps_tool_markup",
        "added",
        "parallelism",
        "parallelism_knob",
        "field_bindings",
        "code",
        "knob_outputs",
        "inputs",
        "renames",
        "sealed_script",
        "provenance",
    }
)

#: Fields a knob may be bound to via ``field_bindings``.  An explicit allowlist:
#: everything not listed here is refused by V14 on both runtimes.  A new ``Node``
#: field is unbindable until it is added here.
BINDABLE_FIELDS = frozenset({
    "system_prompt_template",
    "prompt_template",
    "max_iterations",
    "parallelism",       # data nodes only; checked in V14
    "code",              # code nodes (`refactory_dsh.snippet`) only; checked in V18
    # A fork branch's head only (checked in V14): whether it may fail without failing
    # the item, a bool knob read by `Graph.optional_targets_of` on both runtimes. Not a
    # `Node` field: the fork's `optional_targets` says it for a branch with no binding.
    "optional",
    # An agent's route setting from an int knob (`BOUND_ROUTE_FIELDS`, `Node.bound_route`).
    *(f"route.{name}" for name in BOUND_ROUTE_FIELDS),
})



def op_io(node: Node) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """A node's writes, reads and facts in the order both runtimes hand them to its op
    (``ctx._declared``, ``_declared_reads``, ``_declared_facts``): as authored, since an op
    may read meaning into it (``select`` takes its label from its first read, ``collect``
    joins its reads in order). The spine's declarations carry it too
    (`lowering.node_declarations`)."""
    return tuple(node.writes), tuple(node.reads), tuple(node.produces)


class GraphError(ValueError):
    """A graph could not be built or read from its serialized form."""


def _knob_outputs(node: "Node") -> dict[str, tuple[str, ...]]:
    """``node.knob_outputs`` in its canonical form (each output's knobs a tuple, in the
    order declared), or a `GraphError` saying what is wrong with it: only an op declares
    it; it names each of the op's outputs exactly once and nothing else; each output's
    knobs are a list of the op's own knobs, each once. The spine refuses the same
    declarations (``validateGraph``)."""
    value = node.knob_outputs
    if node.kind != "op":
        raise GraphError(f"node {node.id!r} is a {node.kind} and declares knob_outputs; only "
                         "an op does")
    if not isinstance(value, Mapping):
        raise GraphError(f"node {node.id!r}: knob_outputs is a mapping of each output to the "
                         "knobs it carries")
    outputs = [*node.writes, *(f for f in node.produces if f not in node.writes)]
    unknown = sorted(str(k) for k in value if k not in outputs)
    if unknown:
        raise GraphError(f"node {node.id!r}: knob_outputs names {unknown}, which the node "
                         f"neither writes nor produces; its outputs: {outputs}")
    missing = [out for out in outputs if out not in value]
    if missing:
        raise GraphError(f"node {node.id!r}: knob_outputs leaves out {missing}; it names every "
                         "output, with [] for one that carries no knob")
    out: dict[str, tuple[str, ...]] = {}
    for output in outputs:
        knobs = value[output]
        if isinstance(knobs, str) or not isinstance(knobs, (list, tuple)) \
                or not all(isinstance(k, str) for k in knobs):
            raise GraphError(f"node {node.id!r}: knob_outputs[{output!r}] is a list of knob "
                             "names")
        foreign = sorted(set(knobs) - set(node.knobs))
        if foreign:
            raise GraphError(f"node {node.id!r}: knob_outputs[{output!r}] names {foreign}, "
                             f"which the node does not read; its knobs: {list(node.knobs)}")
        if len(set(knobs)) != len(knobs):
            raise GraphError(f"node {node.id!r}: knob_outputs[{output!r}] names a knob twice")
        out[output] = tuple(knobs)
    return out


def _renames(node: "Node") -> dict[str, dict[str, str | None]] | None:
    """``node.renames`` in its canonical form (each key present only when not empty; None
    when none is), or a `GraphError`: ``facts`` and ``files`` only on an op with code, each
    name it records under one the op declares, once; ``reads`` only on an op or a gate,
    each built name mapped to a file name."""
    value = node.renames
    if not isinstance(value, Mapping) or set(value) - {"facts", "files", "reads", "fact_reads", "knobs"}:
        raise GraphError(f"node {node.id!r}: renames is {{'facts': {{...}}, 'files': {{...}}, "
                         "'reads': {...}, 'fact_reads': {...}, 'knobs': {...}}")
    if value.get("files") and node.kind not in ("op", "agent", "data"):
        raise GraphError(f"node {node.id!r} is a {node.kind} and renames what it "
                         "writes; only an op, agent or data node does")
    if value.get("facts") and node.kind not in ("op", "agent", "data", "gate"):
        raise GraphError(f"node {node.id!r} is a {node.kind} and renames what it "
                         "produces; only an op, agent, data or gate node does")
    if value.get("reads") and node.kind not in ("op", "gate"):
        raise GraphError(f"node {node.id!r} is a {node.kind} and renames what it reads; only an "
                         "op or a gate does")
    out: dict[str, dict[str, str | None]] = {}
    reads = value.get("reads") or {}
    if not isinstance(reads, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in reads.items()):
        raise GraphError(f"node {node.id!r}: renames['reads'] maps a built file name to the "
                         "name it is read under")
    if reads:
        out["reads"] = dict(reads)
    fact_reads = value.get("fact_reads") or {}
    if not isinstance(fact_reads, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in fact_reads.items()):
        raise GraphError(f"node {node.id!r}: renames['fact_reads'] maps a bare input fact name "
                         "to the namespaced source it reads from")
    if fact_reads:
        out["fact_reads"] = dict(fact_reads)
    for key, declared in (("facts", node.produces), ("files", node.writes)):
        table = value.get(key) or {}
        if not isinstance(table, Mapping) or not all(
                isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in table.items()):
            raise GraphError(f"node {node.id!r}: renames[{key!r}] maps a returned name to a "
                             "declared one or None")
        named = [v for v in table.values() if v is not None]
        outside = sorted(set(named) - set(declared))
        if outside or len(set(named)) != len(named):
            raise GraphError(f"node {node.id!r}: renames[{key!r}] records under {named}; each "
                             f"must be one of its declared {key} {list(declared)}, once")
        if table:
            out[key] = dict(table)
    knob_map = value.get("knobs") or {}
    if not isinstance(knob_map, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in knob_map.items()):
        raise GraphError(f"node {node.id!r}: renames['knobs'] maps a bare knob name to its "
                         "namespaced name")
    if knob_map:
        out["knobs"] = dict(knob_map)
    return out or None


#: The most items a data node runs at once, whether set as ``parallelism`` or by its
#: ``parallelism_knob`` (a knob with no upper bound of its own is held to it too).
MAX_PARALLELISM = 64


def knob_values(state: Mapping[str, Any]) -> dict[str, Any]:
    """Each knob's value in a state (``{"knobs": {name: {"value": ...}}}``)."""
    return {name: (entry or {}).get("value") if isinstance(entry, Mapping) else entry
            for name, entry in (state.get("knobs") or {}).items()}


#: A node's fields a knob holds its text in: what a step does. Every other bound field
#: is a setting of how it runs.
TEXT_FIELDS = ("prompt_template", "system_prompt_template", "code")


@dataclass
class Node:
    """One step of a mode.

    ``op`` runs a resolved Python callable, ``agent`` makes one model call, and
    ``gate`` routes by a verdict. ``gate_kind`` says who gives it: ``fn`` runs
    ``evaluator``, while ``user`` and ``agent`` are answered by a person or by the
    running agent, so they carry no evaluator at all.

    ``writes`` are the files the node produces and ``produces`` the run facts it
    sets. Both are declared rather than discovered, because the validator's
    statement that "every read is produced by some node" is only as true as the
    declarations, and the executor enforces them.
    """

    #: The node's unique id within the graph.
    id: str
    #: What the node is: op, agent, gate, fork, join or data (``NODE_KINDS``).
    kind: str
    #: `op`: the ``module:function`` it runs; must be importable (V8).
    call: str = ""
    #: `gate` with gate_kind ``fn``: the ``module:function`` that returns the verdict (V8).
    evaluator: str = ""
    #: `gate`: who answers it: ``fn`` (the default), ``user`` or ``agent``.
    gate_kind: str = "fn"
    #: The parameters (knobs) the node consumes; template ``{{name}}`` values come from these.
    knobs: tuple[str, ...] = ()
    #: Files in the run directory the node reads; each must be written by an earlier node.
    reads: tuple[str, ...] = ()
    #: `op` or `gate`: the reads it cannot run without, a subset of ``reads``. Each must
    #: be written upstream on every path that reaches the node (V15), and both runtimes
    #: refuse to run the node while one is missing. Unlisted reads are optional, as an
    #: agent's reads never are.
    required_reads: tuple[str, ...] = ()
    #: Files the node writes; an `agent`'s reply goes into its first write.
    writes: tuple[str, ...] = ()
    #: Run facts the node sets, which later templates and nodes can read.
    produces: tuple[str, ...] = ()
    #: `agent`: the user prompt, with ``{{knob}}`` and ``{{fact}}`` filled in.
    prompt_template: str = ""
    #: `agent`: an optional system-prompt template, rendered with knobs/facts.
    #: Distinct from notes and the user prompt.
    system_prompt_template: str = ""
    #: `agent`: the worker role, which picks the model route (``role_routes``).
    role: str = "ceo"
    #: `agent`: tools the model may use.
    tools: tuple[str, ...] = ()
    #: `gate`: how many times its reloop edge may send work back, counted at the gate on
    #: both runtimes (the walker's ``_count_retry``, the spine's ``reloopCap``).
    max_iterations: int = 1
    #: `gate`: what a reloop past ``max_iterations`` does instead: ``continue`` takes the
    #: gate's ``proceed`` edge with the last attempt's output, ``fail_item`` fails only the
    #: data-pass item the gate is in, ``halt`` halts the whole run. Empty (the default) is
    #: ``continue`` inside a data pass (``fail_item`` when the gate has no ``proceed``
    #: edge) and ``halt`` outside one (`Graph.on_exhausted`).
    on_exhausted: str = ""
    #: Free text for readers; no effect on the run.
    notes: str = ""
    #: `gate` with gate_kind ``user``: the one-line question title shown on the card,
    #: kept out of the displayed ``notes`` text. When empty, the spine splits the last
    #: paragraph of ``notes`` as the ask (``splitGatePrompt``).
    gate_ask: str = ""
    #: Carried to the lowered workflow as the node's blocking flag; leave it true unless you know otherwise.
    blocking: bool = True
    #: Whether inserting this node can change the score. ``affects`` is the
    #: default; ``none`` says the node is advisory, which is worth stating because
    #: a block that cannot change the number is otherwise indistinguishable from
    #: one that can, and an optimizer given both as equals will try the useless one.
    score_effect: str = "affects"
    #: `fork`: the nodes whose branches start here. A fork reaches its branches
    #: through this list rather than through edges, because one out-edge per branch
    #: would schedule the successor as soon as the first branch finished.
    targets: tuple[str, ...] = ()
    #: `fork`: targets whose failure does not fail the fork.  Must be a subset
    #: of ``targets``.  A failed optional branch is skipped in the fact merge;
    #: the lowered graph marks these nodes ``optional: true`` in their worker
    #: spec so DSH and run.py also tolerate the failure.
    optional_targets: tuple[str, ...] = ()
    #: `join`: the nodes this barrier waits for. Declared for the same reason.
    sources: tuple[str, ...] = ()
    #: `data`: the first node of the subgraph it runs once per item.
    subgraph_entry: str = ""
    #: `data`: the last node of the per-item subgraph.
    subgraph_exit: str = ""
    #: `data`: the Task (``module:Class``) whose items it iterates.
    task_ref: str = ""
    #: `data`: a file of items to read instead of the Task's own source.
    source_path: str = ""
    #: `data`: the format of ``source_path``.
    source_format: str = ""
    #: `data`: items declared inline, instead of a Task or a file.
    inline_items: tuple[dict[str, Any], ...] = ()
    #: `data`: the most items to run (0 is all).
    limit: int = 0
    #: `data`: the most items to run at once. 1 is sequential (the default);
    #: N > 1 lets up to N items run concurrently on both runtimes.
    parallelism: int = 1
    #: `data`: the knob whose value is this node's parallelism, when one is bound. The
    #: value is read wherever the graph is run -- the walker from the run's knobs, the
    #: lowering from the state's -- so every path that sets the knob (``--knob`` on
    #: ``optimize`` or ``run``, a resume, the optimizer) gets it, with no rebuild. The
    #: node must list the knob in ``knobs``.
    parallelism_knob: str = ""
    #: Resource phase is independent of worker routing. Unset preserves the
    #: enclosing phase, except the legacy validation role enters validation.
    resource_role: str | None = None
    #: `agent`: facts re-derived from the run directory before each dispatch.
    feedback_keys: tuple[str, ...] = ()
    #: `agent`: the most wall time the node's model work may take, in seconds, on
    #: either runtime. Unset, the selected route's envelope applies. A node that
    #: runs over fails like any other failed node, so an optional fork branch is
    #: then missing rather than late.
    timeout_s: int | None = None
    #: `agent`: what the runtime does when the node's session fails, in its canonical
    #: form (`retry_declaration`), e.g. ``{"on": ["timeout"], "times": 1,
    #: "timeout_factor": 2}``: a session that times out (on inactivity, or at its declared
    #: `timeout_s`, `model.DeclaredTimeout`) is run once more, fresh,
    #: with twice its `timeout_s` (which a retry on timeout requires), inside the node's whole
    #: budget and the run's wall (`refactory_dsh.node_retry`); ``"crash"`` answers a
    #: worker or product failure, and ``"output_limit"`` a session that used its whole
    #: output allowance without answering (opt-in only).
    #: None is the default: no retry, except that an agent step in a data pass gets 2
    #: fresh sessions on a crash (``{"on": ["crash"], "times": 2}``); a step in a data
    #: pass whose retries are spent, or that runs out of output, is missing rather than
    #: failed (`Graph.retry_rule`).
    #: ``{"times": 0}`` turns every retry off. A rule
    #: the graph declares, on both runtimes, with or without a CEO.
    retry: dict[str, Any] | None = None
    #: `agent`: the node's only effect is its declared writes, its own report files --
    #: a reviewer, a judge, a researcher -- never the run's worktree or the target. Only
    #: such a node may declare a retry: its outputs are set aside and the retry writes
    #: them afresh. A node that changes shared state would have its second session
    #: start from whatever the first one left. A timed-out attempt during which the
    #: target or the run's worktree changed is not retried (`node_retry.settle_for_retry`).
    outputs_only: bool = False
    #: `agent`: where the node changes files and runs commands (`WORKSPACE_KINDS`),
    #: in its canonical form (`workspace_declaration`). None is ``none``: the run
    #: directory, as before. The graph still decides what crosses into shared state:
    #: the runtime collects the node's output from its workspace before delivery
    #: checks it (`refactory_dsh.workspace`).
    workspace: dict[str, str] | None = None
    #: `agent`: the step's own model, effort and output cap (`route_declaration`), over
    #: whatever its role and the run's routes give it, on both runtimes
    #: (`DshModelClient.with_step_route`). None takes the run's route as it is.
    route: dict[str, str] | None = None
    #: `agent`: optional tool policy (`refactory_dsh.tool_policy`). When ``"none"``, the
    #: model receives no tools; when ``"refused"``, it is offered Claude Code's default
    #: tools and Claude Code's ``dontAsk`` refuses every call that needs permission, in an
    #: empty directory. Either way the runtime captures its text reply as the node's
    #: single declared output. ``None`` (the default) preserves existing tool-enabled
    #: behavior.
    tool_policy: str | None = None
    #: `agent` with ``tool_policy`` ``"none"``: True keeps a reply that writes out tool
    #: calls or their results as the step's output, as it is. By default such a reply is
    #: refused and the step asked once more, told it has no tools
    #: (`node_retry.refuses_tool_markup`); a step whose harness must match one that never
    #: did (LiveMath's, reproducing SkillOpt's) keeps it.
    keeps_tool_markup: bool = False
    #: `agent`: True for a step with tools and a prompt of its own that an operator added
    #: (`core_ops.build._step_nodes`; a copy has the mark of the step it copies). A file
    #: such a step leaves in its sealed workspace without declaring it is handed to the
    #: steps that receive its reply (`workspace.hand_on`). A step of the mode has no mark.
    added: bool = False
    #: Typed knob-to-field bindings: each pair ``(field_name, knob_name)`` says
    #: the knob's value replaces this node's field when the graph runs.  Only
    #: fields in ``BINDABLE_FIELDS`` may be bound.  Generalises ``parallelism_knob``.
    field_bindings: tuple[tuple[str, str], ...] = ()
    #: `op` or `gate` code node: the Python whose ``main(inp)`` it runs, sandboxed (rule V18).
    #: Only with ``call``/``evaluator`` ``refactory_dsh.snippet:run`` or ``:gate``; an edit
    #: that adds one binds it to the node's own ``<id>__code`` knob (`refactory_dsh.snippet`).
    code: str = ""
    #: `op` or `gate`: the run facts it reads (a code node gets them as ``inp["facts"]``,
    #: a verdict gate reads its first one when it has no ``required_reads``). Each must be
    #: produced upstream on every path to the node (V15); V17 holds them to the grader rule.
    inputs: tuple[str, ...] = ()
    #: `op`: which of its outputs carry which of its knobs' text, ``{output: [knobs]}``,
    #: naming every output (a file it writes or a fact it produces) once, each with the
    #: knobs (among ``knobs``) whose value may reach that output's text, possibly none.
    #: Declared, never inferred: an op that reads a knob and declares nothing counts as
    #: carrying it in every output (`operators.carried_knobs`), so a step told to see the
    #: task's own input (``"sees": ["task"]``) never gets another step's instructions.
    knob_outputs: dict[str, tuple[str, ...]] | None = None
    #: `op` or `gate` code node: when True the code runs sealed — in the Task's tool
    #: environment (its interpreter, its extra commands) inside the seal sandbox, with the
    #: node's declared ``reads`` visible read-only, no network, no grader data, the same
    #: confinement as sealed agent tool steps. The import allowlist (V18) does not apply;
    #: the node must declare its reads, and the Task must provide a tool environment.
    sealed_script: bool = False
    #: `op` or `gate`: names the edit layer gave this step's files, so what it runs stays
    #: as written on both runtimes: for a code op, the outputs its code returns that the
    #: run records under another name, ``{"facts": {returned: declared}, "files":
    #: {returned: declared}}`` (None drops one; `refactory_dsh.snippet.run`); for a
    #: callable that finds its files by role (`nn.by_declaration` with ``files``), the
    #: name each built file is read under, ``{"reads": {built: read as}}``
    #: (`nn.declared_files`). Set by edits that rename a step's files (a copy of code,
    #: ``insert``'s 'takes_over'), never by a proposal.
    renames: dict[str, dict[str, str | None]] | None = None
    #: Which chain component this node belongs to, and the mode it came from:
    #: ``{"component": "<local name>", "mode_id": "<package/mode>"}``; None for
    #: nodes that are not part of a component (chain-level nodes, or plain modes).
    #: Set by `chain.compile()`, read by the outer loop to route stage-2 edits.
    provenance: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if self.tool_policy is not None and self.tool_policy not in TOOL_POLICIES:
            raise GraphError(
                f"node {self.id!r}: unknown tool_policy {self.tool_policy!r}; "
                f"known: {', '.join(TOOL_POLICIES)} (or omit for the default)"
            )
        if self.kind not in NODE_KINDS:
            raise GraphError(f"node {self.id!r}: unknown kind {self.kind!r}")
        if not self.id:
            raise GraphError("a node needs an id")
        if self.kind == "op" and not self.call:
            raise GraphError(f"op node {self.id!r} declares no call")
        if self.kind == "gate" and self.gate_kind not in GATE_KINDS:
            raise GraphError(
                f"gate node {self.id!r}: unknown gate_kind {self.gate_kind!r}; "
                f"known: {list(GATE_KINDS)}"
            )
        if self.kind == "gate" and self.gate_kind == "fn" and not self.evaluator:
            raise GraphError(f"gate node {self.id!r} declares no evaluator")
        if self.kind == "gate" and self.gate_kind != "fn" and self.evaluator:
            # A `user` or `agent` gate is answered by a person or by the running
            # agent. An evaluator would be a second answerer, and which one won
            # would depend on the runtime, so it is refused rather than ignored.
            raise GraphError(
                f"gate node {self.id!r} is answered by {self.gate_kind!r} and "
                "declares an evaluator too, so two things would answer it"
            )
        if self.kind == "agent" and not self.prompt_template:
            raise GraphError(f"agent node {self.id!r} declares no prompt_template")
        if self.kind == "fork" and not self.targets:
            raise GraphError(f"fork node {self.id!r} declares no targets")
        if self.kind == "join" and not self.sources:
            raise GraphError(f"join node {self.id!r} declares no sources")
        if not 1 <= self.parallelism <= MAX_PARALLELISM:
            raise GraphError(f"node {self.id!r}: parallelism must be between 1 and {MAX_PARALLELISM}")
        if self.parallelism != 1 and self.parallelism_knob:
            raise GraphError(
                f"node {self.id!r}: set parallelism or parallelism_knob, not both")
        if (self.parallelism != 1 or self.parallelism_knob) and self.kind != "data":
            raise GraphError(f"node {self.id!r}: parallelism is a data-node field")
        if self.parallelism_knob and self.parallelism_knob not in self.knobs:
            raise GraphError(
                f"node {self.id!r}: parallelism_knob {self.parallelism_knob!r} must be "
                "one of the node's knobs"
            )
        if self.kind == "data":
            if not self.subgraph_entry or not self.subgraph_exit:
                raise GraphError(
                    f"data node {self.id!r} needs subgraph_entry and subgraph_exit, "
                    "which say which part of the graph runs once per item"
                )
        if self.optional_targets:
            if self.kind != "fork":
                raise GraphError(f"node {self.id!r} is not a fork but declares optional_targets")
            if set(self.optional_targets) - set(self.targets):
                raise GraphError("optional_targets must be a subset of targets")
        if self.required_reads:
            if self.kind not in ("op", "gate"):
                raise GraphError(
                    f"node {self.id!r} is a {self.kind} and declares required_reads; only an op "
                    "or a gate does (an agent's reads are all required)")
            outside = sorted(set(self.required_reads) - set(self.reads))
            if outside:
                raise GraphError(
                    f"node {self.id!r}: required_reads {outside} are not among its reads")
        if (self.code or self.inputs) and not (
                self.kind == "op" or (self.kind == "gate" and self.gate_kind == "fn")):
            raise GraphError(
                f"node {self.id!r} is a {self.kind} and declares code or inputs; only an op or "
                "an fn gate does")
        if self.kind != "fork" and self.targets:
            raise GraphError(f"node {self.id!r} is not a fork but declares targets")
        if self.kind != "join" and self.sources:
            raise GraphError(f"node {self.id!r} is not a join but declares sources")
        if self.max_iterations < 1:
            raise GraphError(f"node {self.id!r}: max_iterations must be >= 1")
        if self.on_exhausted:
            if self.kind != "gate":
                raise GraphError(f"node {self.id!r} is not a gate but declares on_exhausted")
            if self.on_exhausted not in ON_EXHAUSTED:
                raise GraphError(
                    f"node {self.id!r}: unknown on_exhausted {self.on_exhausted!r}; known: "
                    f"{', '.join(ON_EXHAUSTED)} (or omit for the default)")
        if self.score_effect not in ("affects", "none"):
            raise GraphError(
                f"node {self.id!r}: unknown score_effect {self.score_effect!r}; "
                "known: affects, none"
            )
        if self.resource_role not in (None, "work", "final_validation"):
            raise GraphError(f"node {self.id!r}: unknown resource_role {self.resource_role!r}")
        if self.timeout_s is not None:
            if self.kind != "agent":
                raise GraphError(f"node {self.id!r} is not an agent but declares timeout_s")
            if self.timeout_s < 1:
                raise GraphError(f"node {self.id!r}: timeout_s must be >= 1")
        if self.outputs_only:
            if self.kind != "agent":
                raise GraphError(f"node {self.id!r} is not an agent but declares outputs_only")
            if not self.writes:
                raise GraphError(f"node {self.id!r} declares outputs_only and no writes, so it "
                                 "has no outputs to be the only effect of")
            rewritten = sorted(set(self.writes) & set(self.reads))
            if rewritten:
                raise GraphError(f"node {self.id!r} declares outputs_only but reads what it "
                                 f"writes ({rewritten}): its outputs are not its own reports")
        if self.workspace is not None:
            try:
                self.workspace = workspace_declaration(self.workspace)
            except ValueError as exc:
                raise GraphError(f"node {self.id!r}: {exc}") from exc
            if self.workspace is not None and self.kind != "agent":
                raise GraphError(f"node {self.id!r} is not an agent but declares a workspace")
            if self.workspace is not None and self.workspace["collect"] == "diff" and not self.writes:
                raise GraphError(f"node {self.id!r} collects its workspace's diff, which is written "
                                 "into its first declared write, and it declares none")

        if self.route is not None:
            try:
                self.route = route_declaration(self.route)
            except ValueError as exc:
                raise GraphError(f"node {self.id!r}: {exc}") from exc
            if self.route is not None and self.kind != "agent":
                raise GraphError(f"node {self.id!r} is not an agent but declares a route")

        if self.knob_outputs is not None:
            self.knob_outputs = _knob_outputs(self)
        if self.renames is not None:
            self.renames = _renames(self)

        # field_bindings: structural validation only (pair shape, knob membership).
        # Domain rules (bindable fields, parallelism on data nodes) are checked
        # by V14 in validate.py, so a state with invalid bindings can be parsed
        # and inspected before running.
        for pair in self.field_bindings:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise GraphError(
                    f"node {self.id!r}: each field_binding must be a (field_name, knob_name) pair"
                )
            field_name, knob_name = pair
            if not isinstance(field_name, str) or not isinstance(knob_name, str):
                raise GraphError(
                    f"node {self.id!r}: field_binding entries must be strings"
                )
            if knob_name and knob_name not in self.knobs:
                raise GraphError(
                    f"node {self.id!r}: field_binding knob {knob_name!r} must be "
                    "one of the node's knobs"
                )

        if self.retry is not None:
            if self.kind != "agent":
                raise GraphError(f"node {self.id!r} is not an agent but declares a retry")
            try:
                self.retry = retry_declaration(self.retry)
            except ValueError as exc:
                raise GraphError(f"node {self.id!r}: {exc}") from exc
            retries = self.retry["times"] > 0
            if retries and "timeout" in self.retry["on"] and self.timeout_s is None:
                raise GraphError(
                    f"node {self.id!r} declares a retry on timeout but no timeout_s: a retry's "
                    "limit is its timeout_factor times the node's own bound, so the node needs one")
            if retries and not retry_safe(self):
                # A node that may change the run's worktree or the target cannot simply
                # run again: the second session would start from what the first left.
                # A node with a workspace is safe: each attempt either gets a fresh
                # workspace via workspace.dispatched(fresh=True), which discards the
                # previous one, or keeps it when the retry rule sets keep_workspace
                # (the builder's timeout retry continues from the previous attempt's
                # edits). A clone and a scratch folder both keep an attempt's writes
                # inside the workspace until collect, and collect runs only after the
                # session returns, so a timed-out attempt contributes nothing outside
                # the workspace. The declaration is canonical by here, so one that means
                # "no workspace" is None and counts as none.
                raise GraphError(
                    f"node {self.id!r} declares a retry but may change shared state (the "
                    "run's worktree or the target), so a second session would start from "
                    "whatever the first one left. Only a node whose outputs are its own "
                    "declared report files may retry: declare outputs_only=True, give "
                    "it a workspace, or give it no tools (tool_policy='none' or 'refused')")
    @property
    def resource_phase(self) -> str | None:
        """Explicit resource scope, with the historical validator fallback."""
        return self.resource_role or ("final_validation" if self.role == "validation" else None)

    def to_state(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "call": self.call,
            "evaluator": self.evaluator,
            # Only when it is not the default. A new field that always serialized
            # would change every mode's state dict, and therefore every candidate
            # id the loop has ever recorded -- which breaks resume and moves a
            # search for reasons that have nothing to do with the search.
            **({"gate_kind": self.gate_kind} if self.gate_kind != "fn" else {}),
            "knobs": list(self.knobs),
            "reads": list(self.reads),
            **({"required_reads": list(self.required_reads)} if self.required_reads else {}),
            "writes": list(self.writes),
            "produces": list(self.produces),
            "prompt_template": self.prompt_template,
            **({"system_prompt_template": self.system_prompt_template} if self.system_prompt_template else {}),
            "role": self.role,
            **({"resource_role": self.resource_role} if self.resource_role is not None else {}),
            "tools": list(self.tools),
            "max_iterations": self.max_iterations,
            **({"on_exhausted": self.on_exhausted} if self.on_exhausted else {}),
            "notes": self.notes,
            **({"gate_ask": self.gate_ask} if self.gate_ask else {}),
            "blocking": self.blocking,
            "score_effect": self.score_effect,
            **({"targets": list(self.targets)} if self.targets else {}),
            **({"optional_targets": list(self.optional_targets)} if self.optional_targets else {}),
            **({"sources": list(self.sources)} if self.sources else {}),
            **({"subgraph_entry": self.subgraph_entry} if self.subgraph_entry else {}),
            **({"subgraph_exit": self.subgraph_exit} if self.subgraph_exit else {}),
            **({"task_ref": self.task_ref} if self.task_ref else {}),
            **({"source_path": self.source_path} if self.source_path else {}),
            **({"source_format": self.source_format} if self.source_format else {}),
            **({"inline_items": [dict(item) for item in self.inline_items]}
               if self.inline_items else {}),
            **({"limit": self.limit} if self.limit else {}),
            **({"parallelism": self.parallelism} if self.parallelism != 1 else {}),
            **({"parallelism_knob": self.parallelism_knob} if self.parallelism_knob else {}),
            **({"feedback_keys": list(self.feedback_keys)} if self.feedback_keys else {}),
            **({"timeout_s": self.timeout_s} if self.timeout_s is not None else {}),
            **({"retry": {**self.retry, "on": list(self.retry["on"])}}
               if self.retry is not None else {}),
            **({"outputs_only": True} if self.outputs_only else {}),
            **({"workspace": dict(self.workspace)} if self.workspace is not None else {}),
            **({"route": dict(self.route)} if self.route is not None else {}),
            **({"tool_policy": self.tool_policy} if self.tool_policy is not None else {}),
            **({"keeps_tool_markup": True} if self.keeps_tool_markup else {}),
            **({"added": True} if self.added else {}),
            **({"field_bindings": [list(pair) for pair in self.field_bindings]} if self.field_bindings else {}),
            **({"code": self.code} if self.code else {}),
            **({"inputs": list(self.inputs)} if self.inputs else {}),
            **({"knob_outputs": {out: list(knobs) for out, knobs in self.knob_outputs.items()}}
               if self.knob_outputs is not None else {}),
            **({"renames": {key: dict(table) for key, table in self.renames.items()}}
               if self.renames else {}),
            **({"sealed_script": True} if self.sealed_script else {}),
            **({"provenance": dict(self.provenance)} if self.provenance else {}),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "Node":
        unknown = sorted(set(state) - _NODE_FIELDS)
        if unknown:
            raise GraphError(f"unknown node field(s): {unknown}")
        if "id" not in state or "kind" not in state:
            raise GraphError("a node state needs 'id' and 'kind'")
        return cls(
            id=str(state["id"]),
            kind=str(state["kind"]),
            call=str(state.get("call", "")),
            gate_kind=str(state.get("gate_kind", "fn")),
            evaluator=str(state.get("evaluator", "")),
            knobs=tuple(state.get("knobs") or ()),
            reads=tuple(state.get("reads") or ()),
            required_reads=tuple(state.get("required_reads") or ()),
            writes=tuple(state.get("writes") or ()),
            produces=tuple(state.get("produces") or ()),
            prompt_template=str(state.get("prompt_template", "")),
            system_prompt_template=str(state.get("system_prompt_template", "")),
            role=str(state.get("role", "ceo")),
            resource_role=state.get("resource_role"),
            tools=tuple(state.get("tools") or ()),
            max_iterations=int(state.get("max_iterations", 1)),
            on_exhausted=str(state.get("on_exhausted") or ""),
            notes=str(state.get("notes", "")),
            gate_ask=str(state.get("gate_ask", "")),
            blocking=bool(state.get("blocking", True)),
            score_effect=str(state.get("score_effect", "affects")),
            targets=tuple(state.get("targets") or ()),
            optional_targets=tuple(state.get("optional_targets") or ()),
            sources=tuple(state.get("sources") or ()),
            subgraph_entry=str(state.get("subgraph_entry", "")),
            subgraph_exit=str(state.get("subgraph_exit", "")),
            task_ref=str(state.get("task_ref", "")),
            source_path=str(state.get("source_path", "")),
            source_format=str(state.get("source_format", "")),
            inline_items=tuple(state.get("inline_items") or ()),
            limit=int(state.get("limit", 0)),
            parallelism=int(state.get("parallelism", 1)),
            parallelism_knob=str(state.get("parallelism_knob", "")),
            feedback_keys=tuple(state.get("feedback_keys") or ()),
            timeout_s=(int(state["timeout_s"]) if state.get("timeout_s") is not None else None),
            retry=(dict(state["retry"]) if isinstance(state.get("retry"), dict)
                   else state.get("retry")),
            outputs_only=bool(state.get("outputs_only", False)),
            workspace=(dict(state["workspace"]) if isinstance(state.get("workspace"), dict)
                       else state.get("workspace")),
            route=(dict(state["route"]) if isinstance(state.get("route"), dict)
                   else state.get("route")),
            tool_policy=state.get("tool_policy"),
            keeps_tool_markup=bool(state.get("keeps_tool_markup", False)),
            added=bool(state.get("added", False)),
            field_bindings=tuple(
                tuple(pair) for pair in (state.get("field_bindings") or ())
            ),
            code=str(state.get("code") or ""),
            inputs=tuple(state.get("inputs") or ()),
            knob_outputs=state.get("knob_outputs"),
            renames=state.get("renames"),
            sealed_script=bool(state.get("sealed_script", False)),
            provenance=(dict(state["provenance"]) if isinstance(state.get("provenance"), dict)
                        else state.get("provenance")),
        )

    def bound_knob(self, field_name: str) -> str:
        """The knob a field binding ties ``field_name`` to, or ``""`` when none does."""
        for bound_field, knob_name in self.field_bindings:
            if bound_field == field_name:
                return knob_name
        return ""

    def quoted_knobs(self, knob_values: Mapping[str, Any] | None = None) -> list[str]:
        """The knobs whose text this agent's prompts quote (``{{knob | filled}}``, and
        those such a text quotes in turn): the renderer fills each as its owner gets it,
        so the step reads them, though it does not list them (`Graph.knob_consumers`)."""
        if self.kind != "agent":
            return []
        from .validate import filled_names

        values = knob_values or {}
        names: list[str] = []
        for field_name in ("system_prompt_template", "prompt_template"):
            try:
                text = self.bound(field_name, values)
            except GraphError:  # a bad binding is V14's to report
                text = getattr(self, field_name)
            names += filled_names(str(text or ""), values)
        return list(dict.fromkeys(names))

    def bound(self, field_name: str, knobs: Mapping[str, Any]) -> Any:
        """``field_name``'s value in a run with these knob values.

        The bound knob's value when a field binding names ``field_name`` and the run
        carries a value for it, else the node's own field. Both runtimes read a bound
        field through here: the walker's executor, and lowering for the spine.
        ``parallelism`` goes through ``effective_parallelism``, which also bounds it.
        A bound integer field whose value is not an integer is a ``GraphError``; V14
        already refuses a knob of the wrong kind, so this only guards an unvalidated
        state, and it fails the same way on both runtimes.
        """
        knob_name = self.bound_knob(field_name)
        if not knob_name or knobs.get(knob_name) is None:
            return getattr(self, field_name)
        value = knobs[knob_name]
        if field_name in ("system_prompt_template", "prompt_template", "code"):
            return str(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise GraphError(
                f"node {self.id!r}: {knob_name} is bound to {field_name} and must be an "
                f"integer, got {value!r}")
        return value

    def bound_route(self, knobs: Mapping[str, Any]) -> dict[str, str] | None:
        """The step's own route in a run with these knob values: ``route``, with each
        ``route.<field>`` binding's knob value in place (`BOUND_ROUTE_FIELDS`; 0 leaves
        the field unset). Both runtimes take a step's route through here: the walker's
        executor, and lowering for the spine's worker."""
        route = dict(self.route or {})
        for field_name, knob_name in self.field_bindings:
            if not field_name.startswith("route.") or knobs.get(knob_name) is None:
                continue
            value = knobs[knob_name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GraphError(f"node {self.id!r}: {knob_name} is bound to {field_name} and "
                                 f"must be a whole number, got {value!r}")
            key = field_name.removeprefix("route.")
            if value:
                route[key] = str(value)
            else:
                route.pop(key, None)
        return route_declaration(route)

    def bound_flag(self, field_name: str, knobs: Mapping[str, Any]) -> bool | None:
        """A bound boolean setting (``optional``) in a run with these knob values; None
        when no knob is bound to it or the run carries no value for that knob."""
        knob_name = self.bound_knob(field_name)
        if not knob_name or knobs.get(knob_name) is None:
            return None
        value = knobs[knob_name]
        if not isinstance(value, bool):
            raise GraphError(f"node {self.id!r}: {knob_name} is bound to {field_name} and must be "
                             f"true or false, got {value!r}")
        return value

    def effective_parallelism(self, knobs: Mapping[str, Any]) -> int:
        """How many items this data node runs at once, given the run's knob values.

        The bound knob's value when ``parallelism_knob`` or a ``parallelism`` field
        binding names one, else ``parallelism``. A bound value that is missing, not an
        integer, or outside 1..``MAX_PARALLELISM`` is a ``GraphError``.
        """
        knob_name = self.parallelism_knob or self.bound_knob("parallelism")
        if not knob_name:
            return self.parallelism
        if knob_name not in knobs:
            raise GraphError(
                f"node {self.id!r}: parallelism knob {knob_name!r} has no value "
                "in this run's knobs"
            )
        value = knobs[knob_name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise GraphError(
                f"node {self.id!r}: {knob_name} must be an integer, got {value!r}")
        if not 1 <= value <= MAX_PARALLELISM:
            raise GraphError(
                f"node {self.id!r}: {knob_name} must be between 1 and "
                f"{MAX_PARALLELISM}, got {value}")
        return value

    def with_field(self, field_name: str, value: Any) -> "Node":
        """A copy with one field replaced, refusing an unknown field."""
        return self.with_fields(**{field_name: value})

    def with_fields(self, **fields: Any) -> "Node":
        """A copy with these fields replaced at once, refusing an unknown field. The node
        is checked once, with every field new, so fields that must agree (a binding and
        the knob it names, a rename and the file it records) can change together."""
        values: dict[str, Any] = {}
        for field_name, value in fields.items():
            if field_name not in _NODE_FIELDS:
                raise GraphError(f"node {self.id!r} has no field {field_name!r}")
            if field_name in ("knobs", "reads", "required_reads", "writes", "produces", "tools",
                              "targets", "optional_targets", "sources", "inline_items",
                              "feedback_keys", "field_bindings", "inputs") and isinstance(value, list):
                value = tuple(value)
            values[field_name] = value
        return replace(self, **values)


@dataclass(frozen=True)
class Edge:
    """One connection between two nodes, and the verdict that selects it.

    ``condition`` is the gate verdict this edge answers: ``None`` on the out-edge
    of a non-gate node, and a label on each out-edge of a gate. It is a label
    rather than an enum because a gate names its own outcomes.
    """

    source: str
    target: str
    condition: str | None = None

    def to_state(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target, "condition": self.condition}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "Edge":
        return cls(
            source=str(state["source"]),
            target=str(state["target"]),
            condition=state.get("condition"),
        )

    def key(self) -> tuple[str, str, str]:
        return (self.source, self.target, self.condition or "")


class Graph:
    """A mutable graph. Edits mutate it; serialization canonicalizes it."""

    def __init__(self, *, auto_start: bool = True) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.start: str = ""
        # Authoring convenience only. A graph parsed from a state never guesses
        # its start node: guessing is a repair, and a repair hides the edit that
        # removed the real one.
        self._auto_start = auto_start

    # ── construction ───────────────────────────────────────────────────────
    def add(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise GraphError(f"node {node.id!r} already exists")
        self.nodes[node.id] = node
        if self._auto_start and not self.start:
            self.start = node.id
        return node

    def connect(self, source: str, target: str, condition: str | None = None) -> Edge:
        for node_id in (source, target):
            if node_id not in self.nodes:
                raise GraphError(f"cannot connect unknown node {node_id!r}")
        edge = Edge(source, target, condition)
        if any(existing.key() == edge.key() for existing in self.edges):
            raise GraphError(f"edge {edge.key()} already exists")
        self.edges.append(edge)
        return edge

    def copy(self) -> "Graph":
        return Graph.from_state(self.to_state())

    # ── queries ────────────────────────────────────────────────────────────
    def out_edges(self, node_id: str, condition: str | None = None) -> list[Edge]:
        return [
            e
            for e in self.edges
            if e.source == node_id and (condition is None or e.condition == condition)
        ]

    def in_edges(self, node_id: str) -> list[Edge]:
        return [e for e in self.edges if e.target == node_id]

    def fork_join(self, fork_id: str) -> str | None:
        """The node a fork's branches stop at: the target of its unconditional out-edge.

        The walker runs a fork only with exactly that one edge (``nn/fork.py``) and the
        spine takes the same edge (``validateGraph``); a checker walking a fork's
        branches stops here, whatever order the edges were connected in.
        """
        return next((e.target for e in self.out_edges(fork_id) if e.condition is None), None)

    def terminals(self) -> list[str]:
        return sorted(n for n in self.nodes if not self.out_edges(n))

    def reachable(self) -> set[str]:
        """Every node the walk can reach from the start, following fork fan-out.

        A fork reaches its branches through `targets` rather than edges (one
        out-edge per branch would let the successor run as soon as the first branch
        finished), so a traversal that only follows edges would call every branch
        unreachable.
        """
        seen: set[str] = set()
        stack = [self.start] if self.start in self.nodes else []
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(e.target for e in self.out_edges(current))
            node = self.nodes.get(current)
            if node is not None and node.kind == "fork":
                stack.extend(node.targets)
            if node is not None and node.kind == "data":
                # The subgraph is reached through the data node, not through an edge,
                # for the same reason a fork's branches are: the entry is the thing
                # the runtime starts, and an edge into it would run it once outside
                # the iteration.
                stack.append(node.subgraph_entry)
        return seen

    def data_body(self, data_id: str) -> set[str]:
        """The nodes a data node runs once per item: its subgraph, entry to exit.

        Followed the way the walk reaches them (edges, a fork's targets, a nested
        data node's own subgraph), stopping at the exit: what comes after the exit
        is not part of an item's pass. Both runtimes take a pass's read-through
        inputs from this set, so it is computed in one place.
        """
        node = self.nodes.get(data_id)
        if node is None or node.kind != "data" or not node.subgraph_entry:
            return set()
        seen: set[str] = set()
        stack = [node.subgraph_entry]
        while stack:
            current = stack.pop()
            if current in seen or current not in self.nodes or current == data_id:
                continue
            seen.add(current)
            if current == node.subgraph_exit:
                continue
            stack.extend(e.target for e in self.out_edges(current))
            inner = self.nodes[current]
            if inner.kind == "fork":
                stack.extend(inner.targets)
            if inner.kind == "data" and inner.subgraph_entry:
                stack.append(inner.subgraph_entry)
        return seen

    def in_data_pass(self, node_id: str) -> bool:
        """Whether ``node_id`` runs once per item, in some data node's pass (`data_body`)."""
        return any(node_id in self.data_body(node.id)
                   for node in self.nodes.values() if node.kind == "data")

    def retry_rule(self, node_id: str) -> dict[str, Any] | None:
        """The retry rule ``node_id`` runs under, on both runtimes; None for none.

        - A declared ``retry`` wins; ``times: 0`` declares none.
        - Undeclared, an agent step in a data pass gets `PASS_RETRY_TIMES` fresh sessions
          on a crash (a worker or product failure), when a retry is safe for it
          (`retry_safe`). Running out of output or running out of turns is the model's
          own failure and is not retried by default. When its retries are spent, or it
          runs out of output or turns, the step is missing rather than failed (`Executor._missing_optional`, the
          spine's ``missing_on_crash``): a gate after it sees no answer and may reloop,
          a fork's join sees the branch without one, and the item goes on to be scored.
        - Undeclared, outside a data pass: none, as before.
        """
        node = self.nodes[node_id]
        if node.kind != "agent":
            return None
        if node.retry is not None:
            return node.retry if node.retry["times"] > 0 else None
        if not self.in_data_pass(node_id) or not retry_safe(node):
            return None
        return {"on": ["crash"], "times": PASS_RETRY_TIMES, "timeout_factor": 1}

    def missing_on_crash(self, node_id: str) -> bool:
        """Whether ``node_id``, when its retries are spent or it runs out of output or
        turns without answering, is missing rather than failed: an agent step in a data
        pass with a retry rule (declared or the default)."""
        return self.in_data_pass(node_id) and self.retry_rule(node_id) is not None

    def fallback_gate(self, node_id: str) -> str | None:
        """The fallback gate after ``node_id``, or None: a gate whose evaluator is
        `FALLBACK_GATE_CALL` and whose one way in is ``node_id``'s one out-edge, an agent or
        op step in a data pass. Its `FALLBACK` edge leads to the step that answers instead
        when ``node_id`` fails (the ``fallback`` operator, `nn.core_ops`)."""
        node = self.nodes.get(node_id)
        out = self.out_edges(node_id)
        if node is None or node.kind not in ("agent", "op") or len(out) != 1:
            return None
        gate = self.nodes.get(out[0].target)
        if (gate is None or gate.kind != "gate" or gate.evaluator != FALLBACK_GATE_CALL
                or len(self.in_edges(gate.id)) != 1 or not self.in_data_pass(node_id)):
            return None
        return gate.id

    def falls_back(self, node_id: str) -> bool:
        """Whether ``node_id``, when it genuinely fails -- it raises, or its session crashes
        and its retries are spent; never a timeout (`node_retry.falls_back_on`) -- is
        missing rather than failed, so its fallback gate sends the item to the fallback
        step. Both runtimes read it here: the walker's executor, and lowering for the spine
        (``falls_back`` on the node's declaration and worker spec)."""
        return self.fallback_gate(node_id) is not None

    def exhaustion_exit(self, gate_id: str) -> str | None:
        """Where an exhausted ``continue`` gate goes: its ``proceed`` edge's target, when
        that edge leads on rather than back (it is not one of the gate's retries)."""
        from .loops import loop_edges

        try:
            retries = loop_edges(self)
        except GraphError:
            retries = set()
        for edge in self.out_edges(gate_id):
            if (edge.condition or "").strip().lower() == PROCEED and edge.key() not in retries:
                return edge.target
        return None

    def optional_targets_of(self, fork: Node, knobs: Mapping[str, Any]) -> tuple[str, ...]:
        """The branches of ``fork`` that may fail without failing the item, in a run with
        these knob values: a branch head that binds ``optional`` to a knob, by that knob,
        and any other by the fork's ``optional_targets``. Both runtimes read it here: the
        walker's executor, and lowering for the spine."""
        out = []
        for target in fork.targets:
            head = self.nodes.get(target)
            flag = head.bound_flag("optional", knobs) if head is not None else None
            if flag if flag is not None else target in fork.optional_targets:
                out.append(target)
        return tuple(out)

    def on_exhausted(self, gate_id: str) -> str:
        """What ``gate_id`` does when a reloop would pass its ``max_iterations``.

        One of `ON_EXHAUSTED`, resolved from the graph's shape, so both runtimes act
        the same: the walker reads it here and the lowering hands it to the spine.

        - Declared ``on_exhausted`` wins, except that ``fail_item`` outside a data pass
          has no item to fail and halts, and ``continue`` with no ``proceed`` edge has
          nowhere to go and falls back as an undeclared gate does.
        - Undeclared, inside a data pass: ``continue`` (the item goes on with its last
          attempt and is graded as is), or ``fail_item`` with no ``proceed`` edge. A
          loop that cannot settle an item ends that item, never its siblings or the run.
        - Undeclared, outside a data pass: ``halt``, as before.
        """
        node = self.nodes[gate_id]
        in_pass = self.in_data_pass(gate_id)
        onward = self.exhaustion_exit(gate_id) is not None
        declared = node.on_exhausted
        if declared == "halt" or (declared == "continue" and onward):
            return declared
        if not in_pass:
            return "halt"
        if declared == "fail_item":
            return declared
        return "continue" if onward else "fail_item"

    def knob_consumers(self, knob_values: Mapping[str, Any] | None = None, *,
                       quotes: bool = True) -> dict[str, list[str]]:
        """Which nodes read each knob: those that list it (`Node.knobs`) and those whose
        prompt quotes its text (`Node.quoted_knobs`, read with ``knob_values`` where a
        prompt is a knob's). A quote reads a knob and does not own it: ``quotes`` False
        leaves the quoting steps out, for whose knob it is to change or to take along."""
        consumers: dict[str, list[str]] = {}
        for node in self.nodes.values():
            names = [*node.knobs, *(node.quoted_knobs(knob_values) if quotes else ())]
            for name in dict.fromkeys(names):
                consumers.setdefault(name, []).append(node.id)
        for ids in consumers.values():
            ids.sort()
        return consumers

    # ── serialization ──────────────────────────────────────────────────────
    def to_state(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "nodes": {nid: self.nodes[nid].to_state() for nid in sorted(self.nodes)},
            "edges": [
                e.to_state()
                for e in sorted(self.edges, key=lambda edge: edge.key())
            ],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "Graph":
        graph = cls(auto_start=False)
        if "start" not in state:
            raise GraphError("a graph state needs a 'start'")
        raw_nodes = state.get("nodes") or {}
        if not isinstance(raw_nodes, dict):
            raise GraphError("'nodes' must be an object keyed by node id")
        for node_id in sorted(raw_nodes):
            node_state = dict(raw_nodes[node_id])
            node_state.setdefault("id", node_id)
            if node_state["id"] != node_id:
                raise GraphError(
                    f"node key {node_id!r} disagrees with its id {node_state['id']!r}"
                )
            graph.nodes[node_id] = Node.from_state(node_state)
        graph.start = str(state["start"])
        if graph.start and graph.start not in graph.nodes:
            raise GraphError(f"start node {graph.start!r} does not exist")
        see: set[tuple[str, str, str]] = set()
        for raw in state.get("edges") or ():
            edge = Edge.from_state(raw)
            for node_id in (edge.source, edge.target):
                if node_id not in graph.nodes:
                    raise GraphError(f"edge references unknown node {node_id!r}")
            if edge.key() in see:
                raise GraphError(f"duplicate edge {edge.key()}")
            see.add(edge.key())
            graph.edges.append(edge)
        return graph

    @classmethod
    def from_nodes(cls, nodes: Iterable[Node], edges: Iterable[Edge], start: str) -> "Graph":
        graph = cls()
        for node in nodes:
            graph.add(node)
        for edge in edges:
            graph.connect(edge.source, edge.target, edge.condition)
        graph.start = start
        return graph
