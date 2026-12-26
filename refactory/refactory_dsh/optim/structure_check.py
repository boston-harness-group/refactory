"""Structural check: whether a proposal is a legal single structural change.

Active only in a structure step. Enforces:
- ``edit_count.logical == 1``;
- the anchor operator is on the additive list (or removal list for removals);
- an addition adds ≥1 step and removes none of the parent's steps;
- a removal is one ``remove`` that adds no step, removes ≥1, touches no protected step;
- each addition's new step has at least one unfrozen text knob (from knob bindings);
- when ``kept_kinds`` is given, a duplicate kind is refused (at most one code variant);
- when ``kept_places`` is given (the neutral rule, `change_place`), only a change by
  the same operator at the same place that adds the same kind of step as one already
  kept is refused;
- with ``reshape``, one `RESHAPE_OPS` operator is a legal change too (`_check_reshape`).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from refactory_dsh.optim.edit_count import count as edit_count

#: Operators always allowed as additions in a structure step.
ADDITIVE_ALWAYS: frozenset[str] = frozenset({
    "insert", "branch", "map", "route", "fallback", "parallelize", "parallel", "loop",
})

#: Operators allowed as additions only when the per-candidate check passes
#: (the new step has an unfrozen text knob).
ADDITIVE_WITH_CHECK: frozenset[str] = frozenset({
    "insert_after", "insert_before", "wrap", "add_node", "duplicate",
})

#: Operators that are out for additions but allowed as removals.
REMOVAL_OPS: frozenset[str] = frozenset({"remove"})

#: Operators always out, even as removals.
ALWAYS_OUT: frozenset[str] = frozenset({
    "remove_edge", "reorder", "serialize", "rewire", "split", "merge",
    "remove_node", "bypass",
})


#: Operators that replace steps of the parent with steps the change makes (``split``,
#: ``merge``) or change what one step is given (``rewire``): `ALWAYS_OUT` unless the
#: structure step's ``reshape`` option is on (`_check_reshape`).
RESHAPE_OPS: frozenset[str] = frozenset({"split", "merge", "rewire"})

#: Operators that only go with a structural edit (`edit_count`): never an anchor's rival.
_COMPANION_OPS: frozenset[str] = frozenset({
    "add_edge", "remove_edge", "add_knob", "set_knob", "remove_knob"})


def refused_ops(phase: str, reshape: bool = False) -> frozenset[str]:
    """The operators a structure step in ``phase`` (``"addition"`` or ``"removal"``)
    accepts no change by, so the run lists none of them to a proposer: what a request
    or a session's reference lists is what `check_structure` takes. An edge or knob edit
    that goes with a change (`_COMPANION_OPS`) is never one."""
    if phase == "removal":
        return (ADDITIVE_ALWAYS | ADDITIVE_WITH_CHECK | ALWAYS_OUT) - _COMPANION_OPS
    return ((ALWAYS_OUT | REMOVAL_OPS) - _COMPANION_OPS
            - (RESHAPE_OPS if reshape else frozenset()))


def _nodes(state: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(((state or {}).get("graph") or {}).get("nodes") or {})


def _anchor_op(edits: Sequence[Mapping[str, Any]], tally: Mapping[str, Any]) -> str | None:
    """The anchor operator: the first structural edit in the first group."""
    groups = tally.get("groups") or []
    if not groups:
        return None
    first_group = groups[0]
    anchor_idx = first_group[0] if first_group else 0
    if anchor_idx < len(edits):
        return str(edits[anchor_idx].get("op") or "")
    return None


def _unfrozen_text_knobs(
    state: Mapping[str, Any], node_ids: set[str],
    parent_state: Mapping[str, Any] | None = None,
) -> list[str]:
    """Unfrozen text knobs bound to any of ``node_ids``, from knob bindings.

    When ``parent_state`` is given, only knobs the parent did not have count:
    a new node that lists an existing parent knob gains nothing tunable.
    """
    knobs_dict = (state or {}).get("knobs") or {}
    parent_knobs = set(((parent_state or {}).get("knobs") or {}).keys()) if parent_state else set()
    nodes = _nodes(state)
    found: list[str] = []
    for nid in sorted(node_ids):
        node = nodes.get(nid)
        if not isinstance(node, Mapping):
            continue
        for field_name, knob_name in node.get("field_bindings") or ():
            if field_name not in ("prompt_template", "system_prompt_template", "code"):
                continue
            if parent_state is not None and knob_name in parent_knobs:
                continue
            entry = knobs_dict.get(knob_name)
            if not isinstance(entry, Mapping):
                continue
            spec = entry.get("spec") or {}
            if spec.get("frozen"):
                continue
            kind = spec.get("kind", "str")
            if kind == "str":
                if knob_name not in found:
                    found.append(knob_name)
        for knob_name in node.get("knobs") or ():
            if parent_state is not None and knob_name in parent_knobs:
                continue
            entry = knobs_dict.get(knob_name)
            if not isinstance(entry, Mapping):
                continue
            spec = entry.get("spec") or {}
            if spec.get("frozen"):
                continue
            kind = spec.get("kind", "str")
            if kind != "str":
                continue
            if knob_name not in found:
                found.append(knob_name)
    return found


def step_kind(state: Mapping[str, Any], node_ids: set[str],
              anchor: str | None = None) -> str:
    """The kind of structural change from the new node(s): agent, judge/gate,
    parallel, loop/retry, route, code, or unknown.

    Uses the anchor operator as a hint when the node types alone are ambiguous
    (e.g. ``route`` and ``loop`` both add gate nodes).
    """
    if anchor == "route":
        return "route"
    nodes = _nodes(state)
    has_gate = False
    has_agent = False
    has_explicit_code = False
    has_op = False
    has_fork_join = False
    has_data = False
    for nid in sorted(node_ids):
        node = nodes.get(nid)
        if not isinstance(node, Mapping):
            continue
        nk = node.get("kind", "")
        if nk == "gate":
            has_gate = True
        elif nk == "agent":
            has_agent = True
        elif nk == "op":
            if node.get("code") or any(
                f == "code" for f, _k in (node.get("field_bindings") or ())
            ):
                has_explicit_code = True
            else:
                has_op = True
        elif nk in ("fork", "join"):
            has_fork_join = True
        elif nk == "data":
            has_data = True
    if has_fork_join:
        return "parallel"
    if has_data or anchor in ("loop",):
        return "loop/retry"
    if has_gate and not has_agent and not has_explicit_code and not has_op:
        return "judge/gate"
    if has_explicit_code:
        return "code"
    if has_agent:
        return "agent"
    if has_gate:
        return "judge/gate"
    if has_op:
        return "code"
    return "unknown"


def candidate_kind(
    edits: Sequence[Mapping[str, Any]],
    parent_state: Mapping[str, Any],
    applied_state: Mapping[str, Any],
) -> tuple[str | None, str]:
    """The anchor operator and kind of a structural candidate.

    Returns ``(anchor, kind)`` where *kind* is ``"removal"`` when the candidate
    removed steps, or the ``step_kind`` of the added nodes otherwise.
    """
    tally = edit_count(list(edits), parent_state)
    anchor = _anchor_op(list(edits), tally)
    added = set(_nodes(applied_state)) - set(_nodes(parent_state))
    if anchor == "rewire":
        return anchor, "rewire"  # it makes and removes no step: neither kind fits
    if not added:
        return anchor, "removal"
    return anchor, step_kind(applied_state, added, anchor)


def trial_steps(edits: Sequence[Mapping[str, Any]], parent_state: Mapping[str, Any],
                applied_state: Mapping[str, Any]) -> list[str]:
    """The steps a structural candidate's trial watches and its audit judges: each step
    it has that its parent does not (`feedback.added_steps`: an addition's, and the
    steps a split or a merge makes), and for a ``rewire``, which makes none, the step
    it rewires."""
    from refactory_dsh.optim.feedback import added_steps

    steps = [step for step, _kind in added_steps(parent_state, applied_state)]
    edits = list(edits)
    if edits and _anchor_op(edits, edit_count(edits, parent_state)) == "rewire":
        steps += [str(edit.get("step")) for edit in edits
                  if edit.get("op") == "rewire" and str(edit.get("step")) not in steps
                  and str(edit.get("step")) in _nodes(applied_state)][:1]
    return steps


#: The operators that put one new step on an edge: one operator, for the rule.
_INSERTS = ("insert", "insert_after", "insert_before")


#: How the platform marks a step it lays itself beside what a proposal adds (one that
#: hands a step its inputs, picks a file, lists a map's elements, or any later one): the
#: step calls one of the platform's own operator functions (`nn.operators`).
PLATFORM_CALLS = "refactory_dsh.nn.operators:"


def platform_step(node: Any) -> bool:
    """Whether ``node`` is a step the platform added of its own (`PLATFORM_CALLS`), not
    one a proposal wrote."""
    return (isinstance(node, Mapping) and node.get("kind") == "op"
            and str(node.get("call") or "").startswith(PLATFORM_CALLS))


def _added_kinds(parent_state: Mapping[str, Any], applied_state: Mapping[str, Any]) -> list[str]:
    """The kinds of the steps a proposal adds: ``agent``, ``code``, ``op`` (a step that
    calls a function); for a gate (a loop's or a route's judge) the kind of what
    answers it: ``agent``, ``code`` or ``callable``. A fork and its join only route,
    and a step the platform adds of its own (`platform_step`) is not the proposal's:
    neither counts."""
    from refactory_dsh import snippet
    from refactory_dsh.optim.feedback import PLUMBING_KINDS, _node_kind

    before, kinds = _nodes(parent_state), set()
    for node_id, node in _nodes(applied_state).items():
        if node_id in before or not isinstance(node, Mapping) or platform_step(node):
            continue
        kind = _node_kind(node)
        if kind in PLUMBING_KINDS:
            continue
        if kind == "gate":
            answered = node.get("evaluator") or node.get("call")
            kind = ("agent" if node.get("gate_kind", "fn") != "fn" else
                    "code" if node.get("code") or answered == snippet.GATE else "callable")
        kinds.add(kind)
    return sorted(kinds)


def change_place(edits: Sequence[Mapping[str, Any]], parent_state: Mapping[str, Any],
                 applied_state: Mapping[str, Any]) -> dict[str, Any]:
    """Where a structural change lands, and what kind of step it adds.

    ``op`` is its anchor operator, the inserting operators as one (`_INSERTS`).
    ``at`` is its place, read from the graph the change makes, not from the fields of
    its edit (each operator names its place its own way, and a field such as ``sees``
    is no place): the steps of the parent that hand on to the steps it adds, and the
    steps of the parent those hand on to (``[from, to]``). So ``insert`` with
    ``after``, ``insert_after``, an ``insert`` with ``before`` and an ``add_node`` that
    land on one edge are at one place, and so are two loops on one step whatever each
    sees. ``kind`` is the kinds of the steps added (`_added_kinds`). Two changes are
    the same for the structure step's rule when all three are equal: a new step's id,
    text or code is no part of it. ``said`` is the change in words, for a request or a
    refusal."""
    edits = list(edits)
    tally = edit_count(edits, parent_state)
    anchor = _anchor_op(edits, tally)
    groups = tally.get("groups") or []
    index = groups[0][0] if groups and groups[0] else 0
    edit = edits[index] if index < len(edits) else {}
    before = set(_nodes(parent_state))
    added = set(_nodes(applied_state)) - before
    if anchor in RESHAPE_OPS:
        return _reshape_place(str(anchor), edit, parent_state, applied_state)
    sources, targets = set(), set()
    for edge in ((applied_state or {}).get("graph") or {}).get("edges") or ():
        if not isinstance(edge, Mapping):
            continue
        source, target = str(edge.get("source")), str(edge.get("target"))
        if target in added and source in before:
            sources.add(source)
        if source in added and target in before:
            targets.add(target)
    at = [sorted(sources), sorted(targets)]

    def named(steps: list[str]) -> str:
        return ", ".join(f"`{step}`" for step in steps)

    said = (f"after {named(at[0])} and before {named(at[1])}" if at[0] and at[1] else
            f"after {named(at[0])}, handing on to no step of the parent" if at[0] else
            f"before {named(at[1])}, after no step of the parent" if at[1] else
            "joined to no step of the parent")
    op = "insert" if anchor in _INSERTS else anchor
    kind = _added_kinds(parent_state, applied_state)
    adds = f", adding {' and '.join(kind)}" if kind else ""
    return {"op": op, "at": at, "kind": kind, "said": f"`{op}` ({said}{adds})"}


def _replaced(parent_state: Mapping[str, Any], applied_state: Mapping[str, Any]) -> list[str]:
    """The parent's own steps a change took out: not a step the platform had laid beside
    one of them (`platform_step`), which goes with it."""
    after = _nodes(applied_state)
    return sorted(node_id for node_id, node in _nodes(parent_state).items()
                  if node_id not in after and not platform_step(node))


def _reshape_place(anchor: str, edit: Mapping[str, Any], parent_state: Mapping[str, Any],
                   applied_state: Mapping[str, Any]) -> dict[str, Any]:
    """`change_place` for a `RESHAPE_OPS` change. Its place is the parent's steps it
    works on (``at`` is ``[steps]``): the steps it replaces, or the one step a rewire
    names. Its kind is that of the steps it makes; a rewire makes none, so two rewires
    of one step are the same change whatever each gives it."""
    steps = ([str(edit.get("step"))] if anchor == "rewire"
             else _replaced(parent_state, applied_state))
    kind = [] if anchor == "rewire" else _added_kinds(parent_state, applied_state)
    named = " and ".join(f"`{step}`" for step in steps)
    said = (f"of {named}" if anchor == "rewire" else
            f"in place of {named}" + (f", adding {' and '.join(kind)}" if kind else ""))
    return {"op": anchor, "at": [steps], "kind": kind, "said": f"`{anchor}` ({said})"}


def _unmade(parent_state: Mapping[str, Any], applied_state: Mapping[str, Any]) -> list[str]:
    """What a step the change kept still reads that a step of the parent made and no
    step makes now, as ``"<step> reads <name>"``. A session log is no such output: it is
    the record of one step's own session, and goes with the step
    (`workspace.is_session_log`)."""
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops.state import _consumed
    from refactory_dsh.nn.operators import made_by
    from refactory_dsh.workspace import is_session_log

    old, new = (nn_edits._graph(dict(state)) for state in (parent_state, applied_state))
    was, now = made_by(old), made_by(new)
    return [f"{node.id} reads {name}" for node in new.nodes.values() if node.id in old.nodes
            for kind, name in sorted(_consumed(node, applied_state))
            if was.get((kind, name)) and not now.get((kind, name))
            and not (kind == "file" and is_session_log(name))]


def _given(state: Mapping[str, Any], step: str) -> set[tuple[str, str]]:
    """What ``step`` is given in ``state``: the files and facts it reads, with those the
    platform's own step beside it hands it (`platform_step`) in place of that step's
    fact. Its prompt, tools and settings are no part of it."""
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops.state import _consumed, _outputs

    graph = nn_edits._graph(dict(state))
    given = set(_consumed(graph.nodes[step], state))
    for edge in graph.in_edges(step):
        helper = graph.nodes[edge.source]
        if platform_step(helper.to_state()) and _outputs(helper) & given:
            given = (given - _outputs(helper)) | set(_consumed(helper, state))
    return given


def _without_wiring(edits: Sequence[Mapping[str, Any]], parent_state: Mapping[str, Any],
                    applied_state: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """``edits`` without each ``rewire`` that only connects the steps the proposal adds:
    one with no 'text', of a step of the parent, after which that step is given all it
    was and besides only what the added steps make. It goes with the addition, as an
    edge to a new step does (`edit_count`), so the two are one change -- the form a
    request's own examples and the operators' hints write an addition in. With the
    ``reshape`` option only: without it a rewire is a change the step does not take."""
    edits = list(edits)
    before, after = _nodes(parent_state), _nodes(applied_state)
    made = {str(name) for node_id, node in after.items()
            if node_id not in before and isinstance(node, Mapping)
            for key in ("writes", "produces") for name in node.get(key) or ()}
    if not made:
        return edits
    kept = []
    for edit in edits:
        step = str(edit.get("step"))
        if edit.get("op") == "rewire" and edit.get("text") is None \
                and step in before and step in after:
            was, now = _given(parent_state, step), _given(applied_state, step)
            if was < now and {name for _kind, name in now - was} <= made:
                continue
        kept.append(edit)
    return kept


def _check_reshape(anchor: str, edits_list: Sequence[Mapping[str, Any]],
                   parent_state: Mapping[str, Any], applied_state: Mapping[str, Any],
                   protected: Sequence[str]) -> list[str]:
    """Check one `RESHAPE_OPS` change (the ``reshape`` option): no protected step is
    replaced; every output a step it kept reads is still made; a ``split`` or ``merge``
    replaces steps of the parent with at least one step it makes, each of which has a
    text knob of its own that is not frozen; a ``rewire`` makes and replaces no step,
    and the step it rewires has a text knob that is not frozen (so the change it makes
    can be tuned), and is given other inputs than before (new text alone is a knob's
    tuning)."""
    from refactory_dsh.optim.feedback import PLUMBING_KINDS, _node_kind

    before, after = _nodes(parent_state), _nodes(applied_state)
    replaced = _replaced(parent_state, applied_state)
    made = sorted(node_id for node_id, node in after.items()
                  if node_id not in before and not platform_step(node)
                  and _node_kind(node) not in PLUMBING_KINDS)
    hit = sorted(set(protected) & set(replaced))
    if hit:
        return [f"E-structure: cannot replace protected step(s): {', '.join(hit)}"]
    unmade = _unmade(parent_state, applied_state)
    if unmade:
        return [f"E-structure: every output a later step reads must still be made, but "
                f"no step makes what {'; '.join(unmade)} (anchor: {anchor})"]
    if anchor == "rewire":
        if made or replaced:
            return [f"E-structure: a rewire makes and replaces no step, but this one "
                    f"made {', '.join(made) or 'none'} and replaced "
                    f"{', '.join(replaced) or 'none'}"]
        tally = edit_count(list(edits_list), parent_state)
        groups = tally.get("groups") or []
        index = groups[0][0] if groups and groups[0] else 0
        step = str(edits_list[index].get("step"))
        if step in before and _given(parent_state, step) == _given(applied_state, step):
            return [f"E-structure: this rewire gives {step} the inputs it already has, so it "
                    "changes only its text: that is a knob's tuning, not a structural change "
                    f"(anchor: {anchor})"]
        if not _unfrozen_text_knobs(applied_state, {step}):
            return [f"E-structure: the rewired step {step} has no unfrozen text knob to "
                    f"tune (anchor: {anchor})"]
        return []
    if not made or not replaced:
        return [f"E-structure: a {anchor} replaces steps of the parent with steps it makes, "
                f"but this one made {', '.join(made) or 'none'} and replaced "
                f"{', '.join(replaced) or 'none'}"]
    bare = [step for step in made if not _unfrozen_text_knobs(applied_state, {step},
                                                              parent_state)]
    if bare:
        return [f"E-structure: the new step(s) {', '.join(bare)} have no unfrozen text "
                f"knob to tune (anchor: {anchor})"]
    return []


def check_structure(
    edits_list: Sequence[Mapping[str, Any]],
    parent_state: Mapping[str, Any],
    applied_state: Mapping[str, Any],
    *,
    protected: Sequence[str] = (),
    is_removal: bool = False,
    kept_kinds: frozenset[str] | None = None,
    kept_places: Sequence[Mapping[str, Any]] | None = None,
    reshape: bool = False,
) -> list[str]:
    """Check whether a proposal is a legal structural change.

    Returns an empty list when it passes; a list of reason strings (mechanics
    refusals) when it does not.  When ``kept_kinds`` is given, an addition
    whose kind duplicates one already kept is refused with ``E-structure-kind``.
    When ``kept_places`` is given (each a `change_place`, with the ``candidate`` kept),
    an addition by the same operator at the same place, adding the same kind of step,
    as one of them is refused with ``E-structure-place``. With ``reshape``, a change
    by one `RESHAPE_OPS` operator is checked by `_check_reshape` in place of the
    addition's rules, and held to the same rule about the places kept.
    """
    if reshape:
        edits_list = _without_wiring(edits_list, parent_state, applied_state)
    tally = edit_count(list(edits_list), parent_state)

    # 1. logical == 1
    if tally["logical"] != 1:
        return [f"E-structure: a structure step allows exactly one logical change, "
                f"got {tally['logical']}"]

    # 2. Identify the anchor operator
    anchor = _anchor_op(list(edits_list), tally)
    if anchor is None:
        return ["E-structure: no anchor operator found"]

    parent_nodes = set(_nodes(parent_state))
    applied_nodes = set(_nodes(applied_state))
    added = applied_nodes - parent_nodes
    removed = parent_nodes - applied_nodes

    if is_removal:
        return _check_removal(anchor, added, removed, protected, applied_state, parent_state)
    reshaped = reshape and anchor in RESHAPE_OPS
    reasons = (_check_reshape(anchor, edits_list, parent_state, applied_state, protected)
               if reshaped else
               _check_addition(anchor, added, removed, applied_state, tally, edits_list,
                               parent_state))
    if reasons:
        return reasons

    # Kinds-differ: refuse a duplicate kind so the repair pipeline can fix it.
    if kept_kinds is not None and added:
        kind = step_kind(applied_state, added, anchor)
        if kind in kept_kinds:
            return [f"E-structure-kind: a {kind} variant is already kept "
                    f"(kinds taken: {', '.join(sorted(kept_kinds))}); "
                    "propose a different kind of step"]
    if kept_places and (added or reshaped):
        place = change_place(edits_list, parent_state, applied_state)
        for kept in kept_places:
            if ((kept.get("op"), kept.get("at"), kept.get("kind"))
                    == (place["op"], place["at"], place["kind"])):
                return [f"E-structure-place: this round already keeps a change by "
                        f"{place['said']}: candidate `{kept.get('candidate')}`. A change by "
                        "the same operator at the same place that adds the same kind of "
                        "step as one already kept is refused"]
    return []


def _check_addition(
    anchor: str,
    added: set[str],
    removed: set[str],
    applied_state: Mapping[str, Any],
    tally: Mapping[str, Any],
    edits_list: Sequence[Mapping[str, Any]],
    parent_state: Mapping[str, Any] | None = None,
) -> list[str]:
    """Check an addition: adds ≥1 step, removes none, anchor on additive list,
    new step has an unfrozen text knob (that the parent did not already have)."""
    if not added:
        return [f"E-structure: an addition must add at least one step, but none were added "
                f"(anchor: {anchor})"]
    if removed:
        return [f"E-structure: an addition must not remove any of the parent's steps, "
                f"but removed: {', '.join(sorted(removed))}"]

    # Only the additive operators anchor an addition (ADDITIVE_WITH_CHECK also needs
    # the text-knob check below); removals, ALWAYS_OUT and anything unlisted are out.
    if anchor not in ADDITIVE_ALWAYS | ADDITIVE_WITH_CHECK:
        return [f"E-structure: operator {anchor!r} is not allowed as an addition"]

    # Per-candidate check: new step has at least one unfrozen text knob
    text_knobs = _unfrozen_text_knobs(applied_state, added, parent_state)
    if not text_knobs:
        return [f"E-structure: the new step(s) {', '.join(sorted(added))} have no unfrozen "
                f"text knob to tune (anchor: {anchor})"]

    return []


def _check_removal(
    anchor: str,
    added: set[str],
    removed: set[str],
    protected: Sequence[str],
    applied_state: Mapping[str, Any],
    parent_state: Mapping[str, Any],
) -> list[str]:
    """Check a removal: anchor is ``remove``, adds no step, removes ≥1, none
    protected."""
    if anchor != "remove":
        return [f"E-structure: only 'remove' is allowed as a removal, got {anchor!r}"]
    if added:
        return [f"E-structure: a removal must not add any step, but added: "
                f"{', '.join(sorted(added))}"]
    if not removed:
        return [f"E-structure: a removal must remove at least one step"]
    protected_hit = sorted(set(protected) & removed)
    if protected_hit:
        return [f"E-structure: cannot remove protected step(s): "
                f"{', '.join(protected_hit)}"]
    return []
