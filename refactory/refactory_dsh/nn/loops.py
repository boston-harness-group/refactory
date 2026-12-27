"""Derive retry transitions without assigning forward outcomes a retry cost."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .graph import Graph, GraphError

#: The op a ``loop`` edit adds after its gate when the step it loops over was the last
#: of its data pass (or of the run): the gate leaves by its ``proceed`` edge to this
#: step, which ends the pass, since a pass may not end at a gate (V12).
LOOP_END_CALL = "refactory_dsh.nn.loops:loop_end"


def loop_end(ctx: Any) -> dict[str, Any]:
    """`LOOP_END_CALL`: does nothing; it is where a loop at the end of a pass leaves."""
    return {}


def loop_edges(graph: Graph) -> set[tuple[str, str, str]]:
    """Explicit reloops, plus single-gate cycles after explicit reloops are cut.

    Multiple gates in a residual cycle do not identify which decision retries the
    work. Refuse that ambiguity rather than choose from node names or DFS order.
    Fork/join links participate in control flow; Data passes keep their own scope.
    """
    gates = {key for key, node in graph.nodes.items() if node.kind == "gate"}
    loops = {edge.key() for edge in graph.edges
             if edge.source in gates and (edge.condition or "").strip().lower() == "reloop"}
    adjacent: dict[str, list[str]] = {key: [] for key in graph.nodes}
    for edge in graph.edges:
        if edge.key() not in loops and edge.source in adjacent and edge.target in adjacent:
            adjacent[edge.source].append(edge.target)
    for key, node in graph.nodes.items():
        if node.kind == "fork":
            adjacent[key].extend(target for target in node.targets if target in adjacent)
        elif node.kind == "join":
            for source in node.sources:
                if source in adjacent:
                    adjacent[source].append(key)
        elif node.kind == "data" and node.subgraph_entry in adjacent:
            adjacent[key].append(node.subgraph_entry)

    # A single-gate SCC can still contain an internal cycle that avoids its
    # gate entirely. Preserve the stronger boundedness rule before inference.
    visiting: set[str] = set()
    finished: set[str] = set()

    def check_guarded(key: str) -> None:
        if key in gates or key in finished:
            return
        if key in visiting:
            raise GraphError(
                f"cycle through {key!r} avoids every gate; route every cycle "
                "through a gate with a bounded retry transition"
            )
        visiting.add(key)
        for target in adjacent[key]:
            check_guarded(target)
        visiting.remove(key)
        finished.add(key)

    for key in sorted(adjacent):
        check_guarded(key)

    indices: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    active: set[str] = set()

    def visit(key: str) -> None:
        indices[key] = low[key] = len(indices)
        stack.append(key)
        active.add(key)
        for target in adjacent[key]:
            if target not in indices:
                visit(target)
                low[key] = min(low[key], low[target])
            elif target in active:
                low[key] = min(low[key], indices[target])
        if low[key] != indices[key]:
            return
        component: set[str] = set()
        while True:
            target = stack.pop()
            active.remove(target)
            component.add(target)
            if target == key:
                break
        if len(component) == 1 and key not in adjacent[key]:
            return
        owners = gates & component
        if len(owners) != 1:
            raise GraphError(
                f"cycle {sorted(component)} has {len(owners)} gates after explicit reloop "
                "edges are removed; label the intended retry transitions 'reloop' "
                "so their max_iterations budget is unambiguous"
            )
        owner = next(iter(owners))
        loops.update(edge.key() for edge in graph.out_edges(owner) if edge.target in component)

    for key in sorted(adjacent):
        if key not in indices:
            visit(key)
    return loops


def blind_reloops(graph: Graph, knob_values: Any = None) -> dict[str, dict[str, dict[str, list[str]]]]:
    """The reloops whose reason goes to a step that cannot see what their gate read, as
    ``{gate: {condition: {step: [files]}}}``: for each step the reason is handed to, the
    gate's read files (``reads`` and ``required_reads``) that step is not shown.

    Only a retry edge (`loop_edges`) from a code gate (``fn``) counts, and of the steps
    its reason goes to (the one it goes back to, and the one the gate judged when that is
    another, `reason_receivers`) only an agent (any other has no prompt,
    `validate.wiring_warnings` names it; a person's note is a person gate's feedback).
    Each step is judged on its own. A step with ``feedback_keys`` sees every file (its
    facts are re-derived from the run's files before each dispatch, as design mode's
    steps are). Otherwise it sees a file when

    - it declares that file in ``reads``, ``required_reads`` or ``writes`` (it is handed
      the file, or wrote it and has its own copy back);
    - a name its prompts read (a ``{{name}}`` slot or an ``{% if %}`` condition) is a fact
      set by a node that reads or writes *that* file (the gate itself reads every one);
    - it reads a file written by a node that reads or writes that file.

    A fact derived from one file says nothing of another, so a step that renders the
    brief is still not shown the review. A step that sees every file is left out.

    The gate only says it sent the step back (`run.sent_back`); each step's own prompt
    is given its own files where it is delivered (`run.with_unseen_reads`), the same on
    both runtimes: the walker from the graph, the spine from the declarations
    (`lowering.declarations`: the gate's ``blind_reloops``, the step's ``unseen_reads``).
    """
    from .validate import TEMPLATE_FIELDS, template_names

    knob_values = dict(knob_values or {})

    def prompt_names(node: Any) -> set[str]:
        """Every name the node's prompts read, as sent (bound fields), conditions too."""
        names: set[str] = set()
        for field_name in TEMPLATE_FIELDS:
            try:
                text = node.bound(field_name, knob_values)
            except Exception:  # noqa: BLE001 - a bad binding is V14's to report
                text = getattr(node, field_name, "")
            names |= template_names(str(text or ""))
        return names

    out: dict[str, dict[str, dict[str, list[str]]]] = {}
    try:
        loops = loop_edges(graph)
    except GraphError:  # an ambiguous cycle is the validator's to refuse (V10)
        return out
    for gate_id, target_id, condition in sorted(loops):
        gate = graph.nodes.get(gate_id)
        if gate is None or gate.gate_kind != "fn":
            continue
        label = condition.strip().lower()
        files = list(dict.fromkeys((*gate.reads, *gate.required_reads)))
        for step_id in dict.fromkeys((target_id, reason_receivers(graph, gate_id, loops).get(label))):
            step = graph.nodes.get(step_id) if step_id else None
            if step is None or step.kind != "agent" or step.feedback_keys:
                continue
            given = {*step.reads, *step.required_reads}
            names = prompt_names(step)

            def seen(name: str, step: Any = step, given: set[str] = given, names: set[str] = names) -> bool:
                """Whether the step is shown ``name``: handed it, its own, or a fact or
                file made by a node that reads or writes that very file."""
                if name in given or name in step.writes:
                    return True
                touching = [node for node in graph.nodes.values()
                            if name in (*node.reads, *node.required_reads, *node.writes)]
                return any(set(node.produces) & names or set(node.writes) & given
                           for node in touching)

            unseen = [name for name in files if not seen(name)]
            if unseen:
                out.setdefault(gate_id, {}).setdefault(label, {})[step_id] = unseen
    return out


def unseen_reads(blind: Mapping[str, Mapping[str, Mapping[str, Any]]], step: str
                 ) -> dict[str, dict[str, list[str]]]:
    """``blind`` (:func:`blind_reloops`) from one step's side: the files it is not shown,
    as ``{gate: {condition: [files]}}``."""
    return {gate: found for gate, labels in blind.items()
            if (found := {label: list(steps[step]) for label, steps in labels.items() if step in steps})}
    for gate_id, target_id, condition in retries:
        gate, target = graph.nodes.get(gate_id), graph.nodes.get(target_id)
        if gate is None or target is None or target.kind != "agent" or gate.gate_kind != "fn":
            continue
        if target.feedback_keys:
            continue
        files = list(dict.fromkeys((*gate.reads, *gate.required_reads)))
        given = {*target.reads, *target.required_reads}
        names = prompt_names(target)

        def seen(name: str) -> bool:
            """Whether the target is shown ``name``: handed it, or a fact or file made
            by a node that reads or writes that very file."""
            if name in given:
                return True
            touching = [node for node in graph.nodes.values()
                        if name in (*node.reads, *node.required_reads, *node.writes)]
            return any(set(node.produces) & names or set(node.writes) & given
                       for node in touching)

        unseen = [name for name in files if not seen(name)]
        if unseen:
            out.setdefault(gate_id, {})[condition.strip().lower()] = unseen
    return out


def cycle_nodes(graph: Graph, target: str, gate: str) -> set[str]:
    """The nodes a retry from ``gate`` back to ``target`` runs again, the gate left out:
    every node reachable from ``target`` that can also reach ``gate`` along non-retry
    edges, fork targets and join sources (`RunRecord._uncomplete_between`'s rule)."""
    retries = loop_edges(graph)
    forward: dict[str, list[str]] = {}
    backward: dict[str, list[str]] = {}

    def link(source: str, to: str) -> None:
        forward.setdefault(source, []).append(to)
        backward.setdefault(to, []).append(source)

    for edge in graph.edges:
        if edge.key() not in retries:
            link(edge.source, edge.target)
    for node_id, node in graph.nodes.items():
        if node.kind == "fork":
            for child in node.targets:
                link(node_id, child)
        if node.kind == "join":
            for source in node.sources:
                link(source, node_id)

    def reach(start: str, following: dict[str, list[str]]) -> set[str]:
        seen, queue = {start}, [start]
        for current in queue:
            for other in following.get(current, ()):
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
        return seen

    after, before = reach(target, forward), reach(gate, backward)
    return {node for node in after if node != gate and (node == target or node in before)}


#: The verdicts whose reason is no word to the step they lead to: ``proceed`` passes the
#: work on as it is, ``reloop`` hands its reason to the step it goes back to (the runtime's
#: retry), ``halt`` ends the run or the item.
_PLAIN_VERDICTS = ("proceed", "reloop", "halt")


def judged_step(graph: Graph, gate_id: str, back_to: str,
                retries: set[tuple[str, str, str]]) -> str | None:
    """The step gate ``gate_id`` judges, when its reloop goes back to another step
    (``back_to``): the last agent before the gate, behind its judge (the agent whose
    answer a verdict gate reads, `lowering.judge_verdict`) and the ops between them.
    None when ``back_to`` is that step, or the way back from the gate meets a gate, a
    fork, a join or ``back_to`` first."""
    from refactory_dsh.lowering import judge_verdict

    current, seen = gate_id, {gate_id}
    while True:
        back = [edge.source for edge in graph.in_edges(current)
                if (edge.source, edge.target, edge.condition or "") not in retries]
        if len(back) != 1 or back[0] in seen or back[0] not in graph.nodes:
            return None
        current = back[0]
        seen.add(current)
        node = graph.nodes[current]
        if node.kind == "agent":
            if (judge_verdict(graph, current) or {}).get("gate") == gate_id:
                continue
            return None if current == back_to else current
        if node.kind != "op" or current == back_to:
            return None


def reason_receivers(graph: Graph, gate_id: str,
                     retries: set[tuple[str, str, str]] | None = None) -> dict[str, str]:
    """Where a gate's reason goes besides a reloop's own target, by lower-cased label.
    For each way of gate ``gate_id`` (an out-edge whose condition is a label of its own,
    not ``proceed``, ``reloop`` or ``halt``, and no retry), the step it chose -- the first
    agent the way leads to, through the ops in front of it (its collect step). For a
    reloop that goes back to another step than the one the gate judged, that step
    (`judged_step`). The runtime hands that step
    the verdict's reason as it hands a reloop's to the step it goes back to (the walker's
    `RunRecord.gate`, the spine's ``Spine.verdict`` from the lowered ``reason_to``).

    Only a gate judged by a code or model judge that gives a reason (`snippet.gate`,
    `snippet.verdict`) has any; a way that reaches no agent before a gate, fork, join or
    the end has none (only an agent's prompt takes a reason). ``retries`` is
    `loop_edges` of the graph, when the caller has it."""
    from refactory_dsh import snippet

    gate = graph.nodes.get(gate_id)
    if gate is None or gate.kind != "gate" or gate.evaluator not in (snippet.GATE, snippet.VERDICT):
        return {}
    if retries is None:
        retries = loop_edges(graph)
    found: dict[str, str] = {}
    for edge in graph.out_edges(gate_id):
        label = (edge.condition or "").lower()
        if label and (gate_id, edge.target, edge.condition or "") in retries:
            # A reloop's reason goes to the step it goes back to, and to the step the
            # gate judged when that is another one: a step put in front of it since (or
            # that step's collect step) took the reloop edge, or the loop goes back to
            # an earlier step.
            judged = judged_step(graph, gate_id, edge.target, retries)
            if judged is not None:
                found[label] = judged
            continue
        if not label or label in _PLAIN_VERDICTS:
            continue
        current, seen = edge.target, set()
        while current in graph.nodes and current not in seen:
            seen.add(current)
            node = graph.nodes[current]
            if node.kind == "agent":
                found[label] = current
                break
            onward = graph.out_edges(current)
            if node.kind != "op" or len(onward) != 1 or onward[0].condition:
                break
            current = onward[0].target
    return found
