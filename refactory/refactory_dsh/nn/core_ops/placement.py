from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from refactory_dsh.nn.graph import Graph, Node
from refactory_dsh.nn.validate import FILE_LINE

from ._common import _IN_PROPOSAL, _Refused, _edits
from .state import _available, _consumed, _downstream, _fresh, _knob_owners, _task_knob
from .visibility import _heading
from .build import _Steps, _respec


def _filled_text_knobs(node: Node, state: Mapping[str, Any],
                       graph: Graph | None = None) -> list[str]:
    """The text knobs an op that fills facts fills (`validate.filled_knobs`); with
    ``graph``, only those whose text still reaches a step (not `_dead_in`)."""
    from refactory_dsh.nn.validate import filled_knobs

    try:
        names = filled_knobs(node)
    except Exception:  # noqa: BLE001 - an unresolvable callable fills nothing known
        return []
    knobs = state.get("knobs") or {}
    dead = _dead_in(graph, node, state) if graph is not None else {}
    return [name for name in names
            if ((knobs.get(name) or {}).get("spec") or {}).get("kind") == "str"
            and name not in dead]


def _dead_in(graph: Graph, node: Node, state: Mapping[str, Any]) -> dict[str, list[str]]:
    """The text knobs ``node`` fills whose text reaches no step any more, each with the
    outputs that carry it (`operators.carried_knobs`), none of which any other step reads
    and none of which ends a data pass. A knob carried by an output still read (an op
    that does not declare ``knob_outputs`` carries each knob in every output) is not
    dead."""
    from refactory_dsh.nn.operators import carried_knobs
    from refactory_dsh.nn.validate import filled_knobs

    try:
        names = filled_knobs(node)
    except Exception:  # noqa: BLE001 - an unresolvable callable fills nothing known
        return {}
    if not names or any(d.kind == "data" and d.subgraph_exit == node.id
                        for d in graph.nodes.values()):
        return {}
    read = set().union(*(_consumed(n, state) for n in graph.nodes.values() if n.id != node.id))
    carried = carried_knobs(node)
    out: dict[str, list[str]] = {}
    for name in names:
        carriers = [key for key, knobs in carried.items() if name in knobs]
        if carriers and not any(key in read for key in carriers):
            out[name] = [output for _kind, output in carriers]
    return out


def dead_text_knobs(state: Mapping[str, Any]) -> dict[str, tuple[str, list[str]]]:
    """Every text knob an op fills whose text reaches no step any more: knob -> (an op
    filling it, the outputs carrying it that nothing reads), e.g. a prompt an op builds for
    a step that was rewired to see something else. A knob is dead only when every node
    reading it is an op or gate filling it into outputs nothing reads (`_dead_in`): one
    other op whose prompt is read, or any other reader, keeps it alive."""
    graph = _edits()._graph(state)
    knobs = state.get("knobs") or {}
    dead_by: dict[str, list[tuple[str, list[str]]]] = {}
    for node in graph.nodes.values():
        if node.kind in ("op", "gate"):
            for name, outputs in _dead_in(graph, node, state).items():
                dead_by.setdefault(name, []).append((node.id, outputs))
    readers = graph.knob_consumers()
    out: dict[str, tuple[str, list[str]]] = {}
    for name, found in dead_by.items():
        if ((knobs.get(name) or {}).get("spec") or {}).get("kind") != "str":
            continue
        if set(readers.get(name, ())) <= {op for op, _outputs in found}:  # noqa: F811
            out[name] = found[0]
    return out


def dead_knob_reason(name: str, state: Mapping[str, Any],
                     before: Mapping[str, Any] | None = None) -> str | None:
    """Why knob ``name`` changes no result in ``state`` (`dead_text_knobs`), naming the
    steps it reached in ``before`` when it did; None when it still reaches a step."""
    dead = dead_text_knobs(state).get(name)
    if dead is None:
        return None
    op, outputs = dead
    reached = ""
    if before is not None:
        try:
            old = _edits()._graph(before)
            readers = sorted(n.id for n in old.nodes.values() if n.id != op and any(
                ("fact", o) in _consumed(n, before) or ("file", o) in _consumed(n, before)
                for o in outputs))
        except Exception:  # noqa: BLE001 - only the wording
            readers = []
        if readers:
            reached = f" (it reached {', '.join(readers)} before)"
    return (f"knob {name!r} reaches no step: op {op!r} fills it into {', '.join(outputs)}, "
            f"which no step reads any more{reached}")


def _fills(node: Node, state: Mapping[str, Any], graph: Graph | None = None) -> bool:
    return node.kind in ("op", "gate") and bool(_filled_text_knobs(node, state, graph))


def _readers_from(graph: Graph, node_id: str, state: Mapping[str, Any]) -> list[str]:
    """The steps from ``node_id`` on whose prompts are filled with facts -- agents, and ops
    that fill facts into the knobs they read -- itself first when it is one, then the rest
    downstream, nearest first (through fork branches and verdicts, not back along a
    reloop)."""
    from refactory_dsh.nn.loops import loop_edges

    retries = {(source, target) for source, target, _c in loop_edges(graph)}
    order: list[str] = []
    seen, queue = {node_id}, [node_id]
    first = graph.nodes[node_id]
    if first.kind == "agent" or _fills(first, state, graph):
        order.append(node_id)
    while queue:
        current = queue.pop(0)
        node = graph.nodes.get(current)
        if node is None:
            continue
        following = [e.target for e in graph.out_edges(current)
                     if (current, e.target) not in retries]
        if node.kind == "fork":
            following = [*node.targets, *following]
        for target in following:
            if target in seen or target not in graph.nodes:
                continue
            seen.add(target)
            if graph.nodes[target].kind == "agent" or _fills(graph.nodes[target], state, graph):
                order.append(target)
            queue.append(target)
    return order


def _knob_owner(graph: Graph, state: Mapping[str, Any], to: str,
                readers: Sequence[str]) -> str:
    """The step whose prompt knob a 'to' that is no step's id names. Refused when it names
    neither, for a file as for a fact: never sent to a neighbour instead. The refusal says
    the closest names there are, and the steps after the new one (``readers``)."""
    from difflib import get_close_matches

    owners = {knob: node.id for node in reversed(list(graph.nodes.values()))
              for knob in (_task_knob(node), *_filled_text_knobs(node, state)) if knob}
    if to in owners:
        return owners[to]
    steps = [n.id for n in graph.nodes.values() if n.kind == "agent"]
    close = get_close_matches(to, [*steps, *owners], n=3)
    raise _edits().EditError(
        f"'to' {to!r} is neither a step nor a prompt knob a step fills"
        + (f"; closest: {', '.join(close)}" if close else "")
        + (f"; steps after the new one: {', '.join(readers)}" if readers else "")
        + "; a step that a later edit adds is not there yet: put that edit first",
        code="E-wiring")


def _may_read(node: Node, files: Sequence[str]) -> bool | None:
    """Whether a gate's own callable takes in ``files``, None when that cannot be told
    (`code_reads.callable_may_read`).
    The verdict gate and a fallback's are the platform's: they read what they are for."""
    from refactory_dsh.nn.graph import FALLBACK_GATE_CALL
    from refactory_dsh.nn.resolve import resolve
    from refactory_dsh.snippet import VERDICT

    from .code_reads import callable_may_read

    if node.kind != "gate" or not node.evaluator or node.evaluator in (VERDICT, FALLBACK_GATE_CALL):
        return False
    try:
        return callable_may_read(resolve(node.evaluator), files)
    except Exception:  # noqa: BLE001 - an unresolvable call is V8's to report
        return None


def _refuse_no_reader(graph: Graph, state: Mapping[str, Any], to: str,
                      files: Sequence[str] = ()) -> None:
    """Refuse a 'to' naming a step that takes nothing in: a fork, a join, a data pass, or
    a verdict step, which reads one reply and never what is put beside it (one with code of
    its own reads what the code names, `catalog._outputs_read`; a callable that fills facts
    into a prompt takes them there, and one that may read ``files`` gets them, `_may_read`). 'to' is taken as it
    stands, never as a neighbour of what it names, so the refusal names the judge whose
    reply the verdict step reads, the step that can be told of the output."""
    from refactory_dsh.snippet import VERDICT

    node = graph.nodes[to]
    if node.kind in ("agent", "op") or node.code or _fills(node, state) \
            or _may_read(node, files) is not False:
        return
    judges = sorted(n.id for n in graph.nodes.values()
                    if n.kind == "agent" and set(n.writes) & set(node.reads))
    if node.kind == "gate" and node.evaluator == VERDICT and judges:
        raise _edits().EditError(
            f"'to' {to!r} only reads the verdict of its judge, so the output would reach "
            f"nothing; name the judge in 'to': {', '.join(judges)}", code="E-wiring")
    raise _edits().EditError(
        f"'to' {to!r} is a {node.kind} step with no prompt and no code of its own to take the output "
        "in, so it would reach nothing; name a model step in 'to'", code="E-wiring")


def _place(state: Mapping[str, Any], fact: str, *, readers: Sequence[str],
           to: str | None = None, guarded: bool = False) -> list[dict]:
    """The ``set_knob`` that puts ``{{fact}}`` where the next model step's prompt is filled:
    ``to`` (a step, an agent's prompt knob or a knob an op fills facts into), else the first
    of ``readers`` that is an agent whose prompt is a knob of its own, or an op filling
    facts into exactly one text knob (an op filling several is a choice for ``to``);
    guarded by ``{% if %}`` when the fact may not be there on every path. None when no such
    place is found and ``to`` was not given."""
    edits = _edits()
    graph = edits._graph(state)
    knob_to: str | None = None
    if to is not None and to not in graph.nodes:
        dead = dead_knob_reason(to, state)
        if dead is not None:
            raise edits.EditError(f"'to' {to!r}: {dead}, so the output would reach nothing; "
                                  "name a knob a step still reads", code="E-wiring")
    if to is not None:
        if to in graph.nodes:
            _refuse_no_reader(graph, state, to)
            readers = [to]
        else:
            readers, knob_to = [_knob_owner(graph, state, to, readers)], to
    knob_values = {n: e["value"] for n, e in (state.get("knobs") or {}).items()
                   if isinstance(e, dict) and "value" in e}
    avail = _available(graph, knobs=knob_values)
    for reader in readers:
        node = graph.nodes.get(reader)
        knob: str | None = None
        if node is not None and node.kind == "agent":
            knob = _task_knob(node)
            if knob is not None and len(_knob_owners(graph, knob)) > 1:
                knob = None
        elif node is not None:
            filled = _filled_text_knobs(node, state, graph)
            knob = knob_to if knob_to in filled else (filled[0] if len(filled) == 1 else None)
            if knob is None and to is None and filled:
                return []  # it fills several prompts: which one is the proposer's to say
        section = f"## {_heading(fact)}\n{{{{{fact}}}}}"
        if guarded or ("fact", fact) not in avail.get(reader, set()):
            section = f"{{% if {fact} %}}{section}{{% endif %}}"
        if knob is None:
            if to is not None and knob_to is None and node is not None \
                    and node.kind == "agent" and _task_knob(node) is None:
                # An agent 'to' names whose prompt is no knob (a template a step's fact
                # fills, say) is re-slotted in place, as `rewire` re-slots one: the same
                # step, with a section for the fact after its prompt (in a proposal, in
                # the knob the platform makes for it, which `remove` takes back).
                return _reslotted(state, node, fact, section, platform=_IN_PROPOSAL.get())
            if to is None and _IN_PROPOSAL.get() and node is not None \
                    and node.kind == "agent" and _task_knob(node) is None:
                # The next model step's prompt is no knob: a proposal's new output still
                # reaches it, in a knob the platform makes for it and takes back when the
                # step that made the output is removed.
                return _reslotted(state, node, fact, section, platform=True)
            if to is not None:
                raise edits.EditError(f"step {reader!r} has no prompt knob of its own to put "
                                      f"{{{{{fact}}}}} in; name the knob with 'to'",
                                      code="E-wiring")
            continue
        current = str(((state.get("knobs") or {}).get(knob) or {}).get("value") or "")
        if re.search(r"\{\{\s*" + re.escape(fact) + r"\s*\}\}", current):
            return []
        return [{"op": "set_knob", "name": knob, "value": f"{current.rstrip()}\n\n{section}".lstrip()}]
    return []


def _reslotted(state: Mapping[str, Any], node: Node, fact: str, section: str, *,
               platform: bool = False) -> list[dict]:
    """The steps that give agent ``node``, whose prompt is no knob, ``section`` (the slot
    for ``fact``) after its prompt, in place (`_respec`): its id, outputs, settings and
    place in any fork, join, loop or pass stay; its prompt becomes a knob of its own
    (``<id>__task``) when it is added again (`edits._own_bindings`), as a rewired one's
    does. Nothing when the prompt already fills ``fact``.

    With ``platform`` (no 'to' named the step: the platform chose it) the step itself
    stays as it is, its declared prompt too: only the ``<id>__task`` knob is new, marked
    as the platform's (`Knob.platform`), its default the prompt as it was and its value
    that prompt with the section, so `checks._strip_steps` can take it back exactly."""
    text = str(node.prompt_template or "")
    if re.search(r"\{\{\s*" + re.escape(fact) + r"\s*\}\}", text):
        return []
    new_state = node.to_state()
    value = f"{text.rstrip()}\n\n{section}".lstrip()
    if not platform:
        new_state["prompt_template"] = value
        return _respec(state, node.id, new_state)
    from refactory_dsh.nn.knob import Knob

    name = f"{node.id}__task"
    if name in (state.get("knobs") or {}):
        return []
    new_state["knobs"] = [*node.knobs, name]
    new_state["field_bindings"] = [*(list(pair) for pair in node.field_bindings),
                                   ["prompt_template", name]]
    spec = Knob(text, "str", description=f"task text (prompt) for {node.id}",
                platform=True).spec()
    return [{"op": "add_knob", "name": name, "spec": spec},
            *_respec(state, node.id, new_state, exact=True),
            {"op": "set_knob", "name": name, "value": value}]


def _place_all(build: _Steps, facts: Sequence[str], *, after: str, to: str | None = None,
               guarded: bool = False, files: Sequence[str] = (),
               writer: Sequence[str] | None = None) -> None:
    """`_place` each fact, readers from the first model step after ``after`` on. A 'to'
    whose reader never runs after ``after`` is refused: the output would never reach it.
    ``files`` and ``writer`` are `_wire_files`'s."""
    if to is not None and facts:
        graph = build.graph
        owners = [to] if to in graph.nodes else [
            n.id for n in graph.nodes.values()
            if _task_knob(n) == to or to in _filled_text_knobs(n, build.state)]
        later = _downstream(graph, after, reloops=True) - {after}
        if owners and not set(owners) & later:
            raise _edits().EditError(
                f"'to' {to!r} is read by {owners[0]}, which runs before {after!r}, so the output "
                f"would never reach it; insert before {owners[0]} instead", code="E-wiring")
    for fact in facts:
        graph = build.graph
        readers = _readers_from(graph, after, build.state)
        if readers and readers[0] == after:
            readers = readers[1:]
        build.add(_place(build.state, fact, readers=readers, to=to, guarded=guarded))
    # Wire each extra file the new step writes into the downstream step's reads.
    if files:
        _wire_files(build, list(files), after=after, to=to, writer=writer)


def _new_facts(nodes: Sequence[dict[str, Any]]) -> list[str]:
    """The facts a new step makes for later steps (not its collect step's)."""
    return list(nodes[-1].get("produces") or ()) if nodes else []


def _wire_files(build: _Steps, files: list[str], *, after: str,
                to: str | None = None, inclusive: bool = False,
                writer: Sequence[str] | None = None, optional: bool = False) -> None:
    """Add each of ``files`` (a new step's extra files) to the ``reads`` of the step that
    receives the new step's output: ``to`` (a step, or the step whose prompt knob it
    names), else the first model step after ``after`` (``after`` itself with
    ``inclusive``: the step a route's way leads to). A file a later step already reads,
    or the Task scores, has its reader. Refused when a file is left with none: the step
    told to open it could not (with ``optional``, a copy's reply, it is left as it is:
    a copy of a pass's last step has no step after it), and when ``to`` names nothing there
    (`_knob_owner`), whether or not a file is left to wire. With ``writer`` (the new steps whose only outputs are
    their files, `_file_writer`; several for a route's ways), the receiver's prompt also
    gets one line per file, naming it and the step that wrote it (`_file_line`)."""
    from refactory_dsh.task import graded_files

    graph = build.graph
    later = _downstream(graph, after, reloops=True) - (set() if inclusive else {after})
    read = {name for n in later if n in graph.nodes
            for name in (*graph.nodes[n].reads, *graph.nodes[n].required_reads)}
    readers = _readers_from(graph, after, build.state)
    if not inclusive and readers and readers[0] == after:
        readers = readers[1:]
    owner = (_knob_owner(graph, build.state, to, readers)
             if to is not None and to not in graph.nodes else None)
    files = [f for f in dict.fromkeys(files)
             if f not in read and f not in (graded_files(build.state) or ())]
    if not files:
        return
    target_id: str | None = None
    if to is not None and to in graph.nodes:
        _refuse_no_reader(graph, build.state, to, files)
        target_id = to
    elif owner is not None:
        target_id = owner
    if target_id is None and readers:
        target_id = readers[0]
    if target_id is None and optional:
        return
    if target_id is None:
        named = ", ".join(repr(f) for f in files)
        raise _Refused(
            f"no step reads {named}, which the new step writes: no model step runs after "
            f"{after!r}; put the new step before the step that should read it, name that step "
            "in 'to' (where the operator takes one), or leave the file out")
    if not inclusive and after in graph.nodes and target_id != after:
        # A file some path to the receiver does not make (the new step runs on one way of
        # a route, the receiver after the ways meet) cannot be one of its reads, which
        # every path must make. It goes on as a fact a collect step right after the new
        # step makes from it, in a section the receiver's prompt has only when the fact
        # is set: on the items that took the new step's way.
        knob_values = {n: e["value"] for n, e in (build.state.get("knobs") or {}).items()
                       if isinstance(e, dict) and "value" in e}
        have = _available(graph, knobs=knob_values).get(target_id, set())
        made = {name for n in graph.nodes.values() for name in n.writes}
        some = [f for f in files if f in made and ("file", f) not in have]
        if some:
            from refactory_dsh.nn.operators import collect_node

            carrier = _fresh(graph, f"{after}_files", (after,))
            build.add([{"op": "add_node", "node": collect_node(carrier, some, carrier),
                        "position": {"after": after}}])
            placed = _place(build.state, carrier, readers=[target_id], to=target_id,
                            guarded=True)
            if not placed:
                raise _Refused(f"step {target_id!r} has no one prompt to be told of "
                               f"{', '.join(repr(f) for f in some)} in, which only some "
                               "paths to it make; put the new step where every path "
                               "passes, or name another step in 'to'")
            build.add(placed)
            files = [f for f in files if f not in some]
            if not files:
                return
        graph = build.graph
    node = graph.nodes[target_id]
    current_reads = list(node.reads)
    new_state = node.to_state()
    new_state["reads"] = current_reads + [f for f in files if f not in current_reads]
    build.add(_respec(build.state, target_id, new_state))
    if writer:
        for name in files:
            build.add(_file_line(build.state, target_id, name, writer))


def _file_writer(nodes: Sequence[dict[str, Any]]) -> list[str]:
    """The new step's id when its only outputs are files (it makes no fact, so no
    ``{{slot}}`` carries its work on): the step `_wire_files` names to its receiver."""
    if not nodes or nodes[-1].get("produces") or not nodes[-1].get("writes"):
        return []
    return [str(nodes[-1]["id"])]


def _file_line(state: Mapping[str, Any], reader: str, name: str,
               writer: Sequence[str]) -> list[dict]:
    """The steps that end ``reader``'s prompt with one line naming the file ``name`` and
    the step ``writer`` that wrote it (one of a route's ways, when several): in its prompt knob when it has one of its own (an
    agent's, or the one text knob an op fills facts into), else in the agent's prompt in
    place (`_reslotted`'s way). Nothing when the prompt already says the line, or the
    step has no one prompt to put it in (its ``reads`` entry stands)."""
    graph = _edits()._graph(state)
    node = graph.nodes.get(reader)
    if node is None:
        return []
    steps = ", ".join(f"`{step}`" for step in writer)
    line = FILE_LINE.format(name=name, who=("the step " if len(writer) == 1
                                            else "one of the steps ") + steps)
    knob: str | None = None
    if node.kind == "agent":
        knob = _task_knob(node)
        if knob is not None and len(_knob_owners(graph, knob)) > 1:
            knob = None
    else:
        filled = _filled_text_knobs(node, state, graph)
        knob = filled[0] if len(filled) == 1 else None
    if knob is not None:
        current = str(((state.get("knobs") or {}).get(knob) or {}).get("value") or "")
        if line in current:
            return []
        return [{"op": "set_knob", "name": knob, "value": f"{current.rstrip()}\n\n{line}".lstrip()}]
    if node.kind != "agent":
        return []
    text = str(node.prompt_template or "")
    if line in text:
        return []
    new_state = node.to_state()
    new_state["prompt_template"] = f"{text.rstrip()}\n\n{line}".lstrip()
    return _respec(state, node.id, new_state)


def _new_files(nodes: Sequence[dict[str, Any]]) -> list[str]:
    """The files a new step writes that need explicit wiring to downstream reads.

    Excludes: (1) a file whose base name matches a produces fact (backed by that fact),
    and (2) the step's standard first output file ``<id>.txt`` (already carried through
    the step's fact or its edge).  Only additional files like ``audit_report.md`` need
    explicit wiring -- and the ``<id>.txt`` of a step that makes no fact beside them."""
    from refactory_dsh import snippet

    if not nodes:
        return []
    step = nodes[-1]
    writes = list(step.get("writes") or ())
    facts = set(step.get("produces") or ())
    step_id = str(step.get("id") or "")
    # A code step that makes no fact hands on every file it writes, its ``<id>.txt`` too;
    # so does an agent that makes none and writes files beside its reply: no fact carries
    # the reply, so it is handed on as its file, like the files written beside it.
    code_only = not facts and (step.get("call") == snippet.RUN or (
        step.get("kind") == "agent" and len(writes) > 1))
    standard = {f"{step_id}.txt"} if step_id and not code_only else set()
    return [f for f in writes
            if f not in standard and f.rsplit(".", 1)[0] not in facts]
