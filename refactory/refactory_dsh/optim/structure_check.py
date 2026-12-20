"""Structural check: whether a proposal is a legal single structural change.

Active only in a structure step. Enforces:
- ``edit_count.logical == 1``;
- the anchor operator is on the additive list (or removal list for removals);
- an addition adds ≥1 step and removes none of the parent's steps;
- a removal is one ``remove`` that adds no step, removes ≥1, touches no protected step;
- each addition's new step has at least one unfrozen text knob (from knob bindings);
- when ``kept_kinds`` is given, a duplicate kind is refused (at most one code variant).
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
    if not added:
        return anchor, "removal"
    return anchor, step_kind(applied_state, added, anchor)


def check_structure(
    edits_list: Sequence[Mapping[str, Any]],
    parent_state: Mapping[str, Any],
    applied_state: Mapping[str, Any],
    *,
    protected: Sequence[str] = (),
    is_removal: bool = False,
    kept_kinds: frozenset[str] | None = None,
) -> list[str]:
    """Check whether a proposal is a legal structural change.

    Returns an empty list when it passes; a list of reason strings (mechanics
    refusals) when it does not.  When ``kept_kinds`` is given, an addition
    whose kind duplicates one already kept is refused with ``E-structure-kind``.
    """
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
    reasons = _check_addition(anchor, added, removed, applied_state, tally, edits_list,
                              parent_state)
    if reasons:
        return reasons

    # Kinds-differ: refuse a duplicate kind so the repair pipeline can fix it.
    if kept_kinds is not None and added:
        kind = step_kind(applied_state, added, anchor)
        if kind in kept_kinds:
            return [f"E-structure-kind: a {kind} variant is already kept "
                    f"(kinds taken: {', '.join(sorted(kept_kinds))}); "
                    "propose a different kind of step"]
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

    # Anchor operator check
    if anchor in ADDITIVE_ALWAYS:
        pass  # allowed
    elif anchor in ADDITIVE_WITH_CHECK:
        # Only in with per-candidate check (checked below together)
        pass
    elif anchor in REMOVAL_OPS or anchor in ALWAYS_OUT:
        return [f"E-structure: operator {anchor!r} is not allowed as an addition"]
    else:
        # Unknown operator - check if it's a known edit at all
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
