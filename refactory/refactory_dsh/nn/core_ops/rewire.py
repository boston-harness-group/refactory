from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from refactory_dsh.nn.graph import Graph, Node

from ._common import TASK, _IN_PROPOSAL, _PROPOSAL_PARENT, _Refused, _edits
from .state import _available, _consumed, _kind_of, _knob_values, _system_of, _task_knob
from .visibility import _readable, _seen, _strip_unseen, _with_sections, _without_sections
from .build import _Steps, _renamed, _respec
from .checks import _owned, _plain_step
from .remove import _bypass, _replace_hint
from .parallelize import _tools_beside


def _rewire_seen(graph: Graph, state: Mapping[str, Any], edit: Mapping[str, Any], node: Node
                 ) -> tuple[str, str | None, set[tuple[str, str]], list[tuple[str, str]]]:
    """A rewire's collect-step name, the collect step it made before (if any), what the
    step sees now and what it will see: what 'sees' names (default ``"task"``), or --
    when only 'text' is given -- what it sees now, so new instructions alone keep its
    inputs. With neither, an input a prompt it keeps names stays with it
    (`_prompt_inputs`)."""
    gather = f"{node.id}_inputs"
    helper = gather if gather in _owned(graph, node.id, state) else None
    there = set(_available(graph).get(helper or node.id, set()))
    now = _consumed(node, state)
    if helper is not None:
        now = (now - {("fact", gather)}) | _consumed(graph.nodes[helper], state)
    if edit.get("text") is not None and "sees" not in edit:
        seen = _seen(graph, state, there, _readable(graph, state, now), None)
    else:
        seen = _seen(graph, state, there, set(), edit.get("sees", [TASK]))
        # A rewire that names nothing ('sees' left to its default) takes away no input
        # the prompts it keeps are written around; one that names 'sees' is held to it.
        used = set() if "sees" in edit else _prompt_inputs(
            graph, node, state, edit, _readable(graph, state, now) & there)
        if used - set(seen):
            seen = sorted(set(seen) | used, key=lambda key: (key[0] != "fact", key[1]))
    return gather, helper, now, seen


def _prompt_inputs(graph: Graph, node: Node, state: Mapping[str, Any],
                   edit: Mapping[str, Any], given: set[tuple[str, str]]
                   ) -> set[tuple[str, str]]:
    """The inputs in ``given`` that the prompts a rewired agent keeps name: its system
    prompt, and its task prompt unless the rewire gives it new 'text', each as the step
    gets it, its knob slots filled with the knobs' values (`_filled`). A fact is named
    by its slot -- one that is not an input's own section (a heading with the slot alone
    under it, which goes with the input, `_without_sections`) -- and a file by its name
    in the text. An input its maker declares to carry a knob a named one from that step
    carries too (``knob_outputs``: one setting in two forms, a fact that says to read a
    file) stays with it. A rewire that names no 'sees' gives the step these as before,
    beside the task's inputs."""
    from refactory_dsh.nn.validate import template_names

    if node.kind != "agent":
        return set()
    values = _knob_values(state)
    system = _filled(_system_of(node, state), values)
    names, texts = set(template_names(system)), [system]
    if edit.get("text") is None:
        knob = _task_knob(node)
        text = _filled(str(values.get(knob) if knob else node.prompt_template), values)
        names |= set(template_names(_without_sections(text, set(template_names(text)))))
        texts.append(text)
    named = {(kind, name) for kind, name in given
             if (name in names if kind == "fact" else any(name in text for text in texts))}
    for maker in graph.nodes.values():
        carried = {name: set(knobs) for name, knobs in (maker.knob_outputs or {}).items()}
        held = set().union(*(carried.get(name, set()) for _kind, name in named), set())
        named |= {(kind, name) for kind, name in given if carried.get(name, set()) & held}
    return named


def _filled(text: str, values: Mapping[str, Any]) -> str:
    """``text`` with each ``{{knob}}`` slot filled with the knob's text value, slots
    inside a value too."""
    import re

    for _ in range(8):
        out = re.sub(r"\{\{\s*([\w.]+)\s*\}\}",
                     lambda m: values[m.group(1)] if isinstance(values.get(m.group(1)), str)
                     else m.group(0), text)
        if out == text:
            break
        text = out
    return text


def _own_text_slots(graph: Graph, state: Mapping[str, Any], node: Node, text: str,
                    seen: Sequence[tuple[str, str]], gather: str) -> None:
    """Refused when the proposer's 'text' names a slot the step would not be given: a fact
    or file it will not see (say which step to add to 'sees'), or a knob it does not read.
    An inherited prompt's unseen slots are taken out instead (`_strip_unseen`)."""
    from refactory_dsh.nn.operators import made_by
    from refactory_dsh.nn.validate import template_names

    facts = {name for kind, name in seen if kind == "fact"}
    if any(kind == "file" for kind, _name in seen):
        facts.add(gather)
    knobs = set(state.get("knobs") or {})
    makers = made_by(graph)
    system = {knob for field_name, knob in node.field_bindings
              if field_name == "system_prompt_template"}
    seen_files = {name for kind, name in seen if kind == "file"}
    for name in sorted(template_names(text)):
        if name in system:
            raise _Refused(f"'text' names {{{{{name}}}}}, {node.id!r}'s own system prompt, "
                           "which it is already given; set that knob to change it")
        if name in knobs:
            if name not in node.knobs:
                raise _Refused(f"'text' names knob {{{{{name}}}}}, which {node.id!r} does not "
                               "read; write what it should say into 'text' itself")
        elif name not in facts:
            files = {made_name for kind, made_name in makers
                     if kind == "file" and (made_name == name
                                            or made_name.rsplit(".", 1)[0] == name)}
            if files & seen_files:
                # A file it sees reaches an agent through its collect step, as one fact.
                raise _Refused(f"'text' names {{{{{name}}}}}: the files {node.id!r} sees reach "
                               f"it together as {{{{{gather}}}}}; use that slot")
            made = sorted({m for (kind, made_name), steps in makers.items()
                           if made_name == name or (kind == "file"
                                                    and made_name.rsplit(".", 1)[0] == name)
                           for m in steps})
            add = (f"add {' or '.join(made)} to 'sees'" if made
                   else "name only what it sees")
            raise _Refused(f"'text' names {{{{{name}}}}}, which {node.id!r} would not see; "
                           f"{add}")


#: What to do about a slot inside a sentence of the prompt a rewired step keeps.
_REWIRE_FIX = ("name its source in 'sees', or give the step its own 'text' in the same "
               "rewire")


def _given_in_proposal(edit: Mapping[str, Any], node: Node, seen: Any) -> bool:
    """Whether an earlier edit of the proposal being applied gave ``node`` what this
    rewire asks for (the platform wires what an operator adds to the step after it): the
    step did not see exactly that where the proposal started, so the rewire states what
    the proposal as a whole changes, and stands."""
    parent = _PROPOSAL_PARENT.get()
    if not _IN_PROPOSAL.get() or not isinstance(parent, Mapping):
        return False
    before = _edits()._graph(parent)
    if node.id not in before.nodes:
        return True
    try:
        _g, _h, was, _s = _rewire_seen(before, parent, edit, before.nodes[node.id])
    except (_Refused, _edits().EditError):
        return True
    return _readable(before, parent, was) != set(seen)


def _pre_rewire(edit: dict, state: dict) -> str | None:
    graph = _edits()._graph(state)
    node = _plain_step(graph, edit.get("step"), "rewire")
    kind = _kind_of(node)
    if kind == "op":
        raise _Refused(f"{node.id!r} is a plain op: what it reads is what its callable reads. "
                       "Rewire an agent or a code step")
    if _tools_beside(node):
        raise _Refused(f"{node.id!r} uses tools in the run directory, where it can read "
                       "anything; rewiring its declared inputs would not change what it sees")
    own = edit.get("text")
    if own is not None:
        if kind != "agent":
            raise _Refused(f"'text' is an agent's new instructions; {node.id!r} is a code "
                           "step, so rewire what it sees alone, or replace it (split into one "
                           "code step of your own text)")
        if not isinstance(own, str) or not own.strip():
            raise _Refused("'text' is the step's new instructions: a non-empty string")
    gather, _helper, now, seen = _rewire_seen(graph, state, edit, node)
    if own is None and set(seen) == _readable(graph, state, now) \
            and not _given_in_proposal(edit, node, seen):
        raise _Refused(f"{node.id!r} already sees exactly that "
                       f"({', '.join(name for _k, name in seen) or 'nothing'}), so rewiring "
                       "would change nothing")
    if kind == "agent":
        knob = _task_knob(node)
        if knob is not None and len(graph.knob_consumers().get(knob, ())) > 1:
            raise _Refused(f"{node.id!r}'s prompt knob {knob!r} is shared with other steps")
        if own is not None:
            _own_text_slots(graph, state, node, own, seen, gather)
            return None
        text = str(_knob_values(state).get(knob) if knob else node.prompt_template)
        keep = {name for k, name in seen if k == "fact"} | set(state.get("knobs") or {}) | {gather}
        if text.strip() and not _strip_unseen(text, keep).strip():
            raise _Refused(f"{node.id!r}'s whole prompt is a fact it would no longer see, so "
                           "rewiring would leave it no instructions; name that fact's step in "
                           "'sees', or "
                           f"{_own_text_hint(node, state, edit.get('sees', [TASK]))}")
        if _IN_PROPOSAL.get():
            # The prompt it keeps, with an input taken away: refused here, before any
            # step of the rewire, when that would leave a slot unfilled.
            _strip_unseen(text, keep, proposal=True, step_id=node.id, inherited=True,
                          system=_system_of(node, state),
                          fix="name its source in 'sees', or "
                              f"{_own_text_hint(node, state, edit.get('sees', [TASK]))}")
    return None


#: How a rewire refusal names the rewire that gives the step its own text (checked like
#: a replacing hint, `optim.base.checked_hint`).
OWN_TEXT_HINT = "give it its own text with "


def _own_text_hint(node: Node, state: dict, sees: Any) -> str:
    """How to give ``node`` its own instructions with what it sees: this rewire with
    'text', which keeps its id and so its place in a fork or join, when it applies to the
    graph; else the replacing split (`_replace_hint`)."""
    edit = {"op": "rewire", "step": node.id, "sees": sees, "text": "<what it does>"}
    try:
        # Its precondition only; an attempt checks the named edit on the candidate
        # (`optim.request.composition.checked_hint`).
        if _edits().precheck(edit, state) is None:
            return f"{OWN_TEXT_HINT}{json.dumps(edit)}"
    except _edits().EditError:
        pass
    return f"give it your own text: {_replace_hint(node, state, sees)}"


def _expand_rewire(edit: dict, state: dict) -> list[dict]:
    from refactory_dsh.nn.operators import collect_node

    build = _Steps(state)
    graph = build.graph
    node = graph.nodes[edit["step"]]
    gather, helper, _now, seen = _rewire_seen(graph, state, edit, node)
    facts = [name for kind, name in seen if kind == "fact"]
    files = [name for kind, name in seen if kind == "file"]
    new_state = node.to_state()
    if _kind_of(node) == "code":
        new_state.update({"reads": files, "inputs": facts})
        new_state.pop("required_reads", None)
        build.add(_respec(build.state, node.id, new_state))
        return build.steps
    knob = _task_knob(node)
    before = text = str(_knob_values(state).get(knob) if knob else node.prompt_template)
    if edit.get("text") is not None:
        # Its own instructions, in place: the same id, outputs and place in any fork or
        # join, so every reader and role name stays. A prompt that was not a knob becomes
        # its own ``<id>__task`` when the node is added again (`edits._own_bindings`).
        text = str(edit["text"])
    keep = set(facts) | set(state.get("knobs") or {})
    if helper is not None:
        build.add(_bypass(build.state, helper))
    from refactory_dsh.workspace import is_sealed

    # A sealed step reads its files in its own workspace, as a new one does (`_step_nodes`):
    # they are its reads, exactly what 'sees' says, never a collect step's text.
    sealed = is_sealed(node)
    if files and not sealed:
        keep.add(gather)
        facts.append(gather)
    knob_vals = {n: e["value"] for n, e in (build.state.get("knobs") or {}).items()
                 if isinstance(e, dict) and "value" in e}
    node_avail = _available(graph, knobs=knob_vals).get(node.id, set())
    # The collect step the rewire adds (gather) is not yet in the graph, so it's not
    # in node_avail; it will be guaranteed after the rewire, so count it as available.
    if files and not sealed:
        node_avail = node_avail | {("fact", gather)}
    # The prompt it keeps (its own 'text' was checked slot by slot, `_own_text_slots`).
    new_text = _with_sections(
        _strip_unseen(text, keep, proposal=_IN_PROPOSAL.get(), step_id=node.id,
                      inherited=True, fix=_REWIRE_FIX, system=_system_of(node, state)),
        facts, avail_at=node_avail)
    for key in ("reads", "required_reads", "inputs"):
        new_state.pop(key, None)
    if sealed and files:
        new_state["reads"] = files
    # Its prompt as a knob carries the new slots (the field too, so the knob's slot check
    # holds); a prompt that is not a knob is re-slotted in place: data wiring, no new text.
    new_state["prompt_template"] = new_text
    # Its own prompt knob (`<id>__...`) goes and comes back with it (`_respec`), at the new
    # text, so the restored value already holds the new slots.
    own_knob = knob is not None and knob.startswith(f"{node.id}__")
    build.add(_respec(build.state, node.id, new_state,
                      values={knob: new_text} if own_knob else None))
    if files and not sealed:
        build.add(_renamed(build.state, node.id, [gather], joins=False))
        build.add([{"op": "add_node", "position": {"before": node.id},
                    "node": collect_node(gather, files, gather,
                                         notes=f"Hands {node.id} the files it sees.")}])
    if knob is not None and not own_knob and new_text != before:
        build.add([{"op": "set_knob", "name": knob, "value": new_text}])
    return build.steps
