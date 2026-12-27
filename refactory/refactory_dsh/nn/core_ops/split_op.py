from __future__ import annotations

from typing import Any, Mapping, Sequence

from refactory_dsh.nn.graph import Graph, Node

from ._common import NEUTRAL_REVIEW, _Refused, _edits
from .state import _available, _consumed, _data_ends, _forks_naming, _fresh, _sealed, _sole_out, _uses_tools
from .build import _Steps, _add_chain, _carried_knobs, _copy_spec, _drop_orphans, _frozen_settings, _handed, _shared_knobs, _spec, _step_nodes, kept_tools, setting_knobs
from .visibility import _seen
from .checks import _plain_step
from . import placement
from .placement import _file_writer, _new_files


def is_one_line_split(edit: Mapping[str, Any]) -> bool:
    """Whether a ``split`` edit is the one-line form (step specs, or one step), not the
    written-out one (a ``target`` and two node objects with ids)."""
    if "target" not in edit:
        return True
    into = edit.get("into")
    return isinstance(into, list) and any(
        isinstance(n, dict) and ("text" in n or "id" not in n) for n in into)


def _split_specs(node: Node, edit: dict, state: Mapping[str, Any]) -> list[dict]:
    into = edit.get("into")
    if into is None:
        review: dict[str, Any] = {"kind": "agent", "text": NEUTRAL_REVIEW}
        if kept_tools(None, [node]):
            review["tools"] = kept_tools(None, [node])
        return [_copy_spec(node, state), review]
    if not isinstance(into, list) or not 1 <= len(into) <= 2:
        raise _Refused("'into' is one step (replace) or two steps (split)")
    specs = [_spec(raw) for raw in into]
    for spec in specs:
        # A step made from a sealed step keeps its tools, in the spec itself, so every
        # check that reads a spec's tools sees the tool step it is (`_copy_spec`).
        tools = kept_tools(spec.get("tools"), [node]) if spec["kind"] == "agent" else []
        if tools:
            spec["tools"] = tools
    return specs


def _verdict_read(graph: Graph, node: Node, spec: Mapping[str, Any]) -> None:
    """Refused when a new code step with no text of its own would write what a verdict gate
    reads from ``node`` (a judge's reply): its default code joins its inputs, which never
    starts with a verdict, so the gate would fail on every run."""
    from refactory_dsh import snippet

    if spec.get("kind") != "code" or spec.get("text"):
        return
    for gate in graph.nodes.values():
        if gate.kind == "gate" and gate.evaluator == snippet.VERDICT \
                and set(gate.reads) & set(node.writes):
            raise _Refused(f"{gate.id!r} reads its verdict from what {node.id!r} writes; a code "
                           "step taking that over needs its own 'text' (code whose output "
                           "starts with the verdict), or make it an agent")


def _pre_split_line(edit: dict, state: dict) -> str | None:
    graph = _edits()._graph(state)
    node = _plain_step(graph, edit.get("step", edit.get("target")), "split")
    _sole_out(graph, node.id)
    if _uses_tools(node) and not _sealed(node) and node.workspace is None:
        raise _Refused(f"{node.id!r} uses tools in the run directory, which a step made from "
                       "it could not keep; split a step that does not, or a sealed one")
    if edit.get("into") is None and _uses_tools(node):
        # The copy would write its reply only, and the review after it the step's files:
        # what the copy made with its tools would reach no step.
        raise _Refused(f"{node.id!r} writes its files with tools, and a split without 'into' "
                       "reviews a copy of it, whose files no step would keep; name the two "
                       "pieces in 'into'")
    specs = _split_specs(node, edit, state)
    if _forks_naming(graph, node.id):
        # A new step would take a new id, which the fork's targets, the join's sources and
        # the role names its readers resolve by (V21) would all have to follow; an agent's
        # replacement in place is a rewire with 'text' (its refusal names it), which keeps it.
        raise _Refused(f"{node.id!r} is a fork's branch or a join's source; insert a step before "
                       "or after it instead")
    last = specs[-1]
    # With tools the new agent writes each of the step's files, as an insert that takes a
    # step over does; without, its reply only.
    if last["kind"] == "agent" and len(_handed(node.writes)) != 1 \
            and not (last.get("tools") and _handed(node.writes)):
        fix = (", or an agent with 'tools', which writes each of them"
               if _handed(node.writes) else "")
        raise _Refused(f"{node.id!r} writes {_handed(node.writes) or 'no file'}; a new agent writes "
                       f"one file (its reply), so the step taking its place should be code{fix}")
    ends = _data_ends(graph, node.id)
    if len(specs) == 1 and "exit" in ends and ("entry" in ends or node.id == graph.start):
        raise _Refused(f"{node.id!r} both starts and ends its pass; split it into two steps")
    for spec in specs:
        if spec.get("id") is not None and spec["id"] in graph.nodes:
            raise _Refused(f"node {spec['id']!r} already exists")
    last = specs[-1]
    _verdict_read(graph, node, last)
    # Each piece reads the knobs of the step its own prompts name.
    carried = [k for spec in specs for k in _carried_knobs(
        spec["kind"], spec.get("text"), spec.get("system"), _shared_knobs(node))]
    if any(spec["kind"] == "agent" for spec in specs):
        carried = [*carried, *setting_knobs([node], state)]
    frozen = [k for k in _frozen_settings(graph, state, {node.id}) if k not in carried]
    if frozen:
        raise _Refused(f"{node.id!r} alone reads the frozen knob(s) {frozen}, which keep their "
                       "value and declaration; split another step, or insert one beside it")
    return None


def _wire_named(build: _Steps, nodes: Sequence[dict], was: Node) -> None:
    """The piece that writes the split step's outputs may name files besides (its
    spec's ``writes``): each is read by the step that receives its work, as a new step's
    file is (`placement._wire_files`), or the split is refused there for want of one."""
    named = [name for name in nodes[-1].get("writes") or () if name not in was.writes]
    if named:
        placement._wire_files(build, named, after=str(nodes[-1]["id"]),
                              writer=_file_writer(nodes))


def _expand_split_line(edit: dict, state: dict) -> list[dict]:
    build = _Steps(state)
    graph = build.graph
    node = graph.nodes[edit.get("step", edit.get("target"))]
    specs = _split_specs(node, edit, state)
    there = set(_available(graph).get(node.id, set()))
    view = _consumed(node, state)
    taken: list[str] = []
    built: list[list[dict]] = []
    for index, spec in enumerate(specs):
        last = index == len(specs) - 1
        base = f"{node.id}_new" if len(specs) == 1 else f"{node.id}_{'ab'[index]}"
        node_id = spec.get("id") or _fresh(graph, base, taken)
        taken.append(node_id)
        if index == 1:
            made = built[0][-1]
            there = there | {("fact", n) for n in made.get("produces") or ()} | {
                ("file", n) for n in made.get("writes") or ()}
            view = view | {("fact", n) for n in made.get("produces") or ()}
        nodes = _step_nodes(graph, state, spec, node_id,
                            _seen(graph, state, there, view, spec.get("sees")),
                            writes=list(node.writes) if last else None,
                            produces=list(node.produces) if last else None,
                            made_from=[node],
                            knobs=_shared_knobs(node))
        taken += [str(n["id"]) for n in nodes]
        built.append(nodes)
    if len(built) == 1:
        nodes = built[0]
        if "exit" in _data_ends(graph, node.id):
            build.add(_add_chain(nodes, {"after": node.id}))
            build.add([{"op": "add_edge", "source": e.source, "target": nodes[0]["id"],
                        "condition": e.condition} for e in graph.in_edges(node.id)])
        else:
            build.add(_add_chain(nodes, {"before": node.id}))
            build.add([{"op": "add_edge", "source": nodes[-1]["id"], "target": e.target,
                        "condition": e.condition} for e in graph.out_edges(node.id)])
        build.add([{"op": "remove_node", "id": node.id}])
        _drop_orphans(build)
        _wire_named(build, nodes, node)
        return build.steps
    first, second = built
    build.add(_add_chain(first, {"before": node.id}))
    build.add(_add_chain(second, {"after": node.id}))
    build.add([{"op": "remove_node", "id": node.id},
               {"op": "add_edge", "source": first[-1]["id"], "target": second[0]["id"],
                "condition": None}])
    _drop_orphans(build)
    # A file the first step writes besides its reply is for the second: its reads.
    extra = _new_files(first)
    if extra:
        placement._wire_files(build, extra, after=str(first[-1]["id"]), to=str(second[-1]["id"]),
                              writer=_file_writer(first))
    _wire_named(build, second, node)
    return build.steps
