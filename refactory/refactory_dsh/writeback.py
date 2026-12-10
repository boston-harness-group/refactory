"""Minimal write-back: adopt a graph-route winner as a small diff of the original code.

The graph route re-renders all of build()/declare() at adopt, losing the author's
helpers, loops and comments even when the winner changed one step.  This module
computes the structural difference between the seed's state and the winner's state,
then writes each change into a copy of the original mode.py at the most local tier:

  Tier 1 (anchored patch): the change's anchors resolve in the source — a literal
          Node("id", ...) or a declare() key — so it is edited in place using
          code_edits' primitives.
  Tier 2 (fallback statement): the anchor doesn't resolve (loop- or helper-built
          steps), so a statement is inserted before ``return graph``.

Diffing the endpoints, not the edit history, means cancelled-out edits leave no trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any



# ── state differ ─────────────────────────────────────────────────────────


@dataclass
class StateDiff:
    """The structural difference between two graph states (seed → winner)."""
    nodes_added: list[dict[str, Any]] = field(default_factory=list)
    nodes_removed: list[str] = field(default_factory=list)
    nodes_changed: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    edges_added: list[dict[str, Any]] = field(default_factory=list)
    edges_removed: list[dict[str, Any]] = field(default_factory=list)
    start_changed: tuple[str, str] | None = None
    knobs_added: dict[str, dict[str, Any]] = field(default_factory=dict)
    knobs_removed: list[str] = field(default_factory=list)
    knobs_changed: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not (self.nodes_added or self.nodes_removed or self.nodes_changed
                    or self.edges_added or self.edges_removed or self.start_changed
                    or self.knobs_added or self.knobs_removed or self.knobs_changed)


def diff_states(seed_state: dict[str, Any], winner_state: dict[str, Any]) -> StateDiff:
    """Compute the structural diff between two full mode states (graph + knobs)."""
    result = StateDiff()

    seed_graph = seed_state.get("graph") or {}
    winner_graph = winner_state.get("graph") or {}

    seed_nodes = seed_graph.get("nodes") or {}
    winner_nodes = winner_graph.get("nodes") or {}

    for nid in sorted(set(winner_nodes) - set(seed_nodes)):
        result.nodes_added.append(winner_nodes[nid])

    for nid in sorted(set(seed_nodes) - set(winner_nodes)):
        result.nodes_removed.append(nid)

    for nid in sorted(set(seed_nodes) & set(winner_nodes)):
        changed_fields = _diff_node(seed_nodes[nid], winner_nodes[nid])
        if changed_fields:
            result.nodes_changed.append((nid, changed_fields))

    seed_edges = {_edge_key(e) for e in (seed_graph.get("edges") or [])}
    winner_edges = {_edge_key(e) for e in (winner_graph.get("edges") or [])}
    for e in (winner_graph.get("edges") or []):
        if _edge_key(e) not in seed_edges:
            result.edges_added.append(e)
    for e in (seed_graph.get("edges") or []):
        if _edge_key(e) not in winner_edges:
            result.edges_removed.append(e)

    seed_start = seed_graph.get("start", "")
    winner_start = winner_graph.get("start", "")
    if seed_start != winner_start:
        result.start_changed = (seed_start, winner_start)

    seed_knobs = seed_state.get("knobs") or {}
    winner_knobs = winner_state.get("knobs") or {}
    for name in sorted(set(winner_knobs) - set(seed_knobs)):
        result.knobs_added[name] = winner_knobs[name]
    for name in sorted(set(seed_knobs) - set(winner_knobs)):
        result.knobs_removed.append(name)
    for name in sorted(set(seed_knobs) & set(winner_knobs)):
        if seed_knobs[name] != winner_knobs[name]:
            result.knobs_changed[name] = winner_knobs[name]

    return result


def _auto_generated_knobs(
    graph_state: dict[str, Any],
    user_declared_knobs: set[str],
) -> dict[str, str]:
    from refactory_dsh.nn.mode import auto_system_prompt_knobs
    return auto_system_prompt_knobs(graph_state, user_declared_knobs)


def _strip_auto_fields(node_state: dict[str, Any], auto_name: str) -> dict[str, Any]:
    """Remove auto-generated knob/binding entries from a node state dict."""
    result = dict(node_state)
    if "knobs" in result:
        result["knobs"] = tuple(k for k in result["knobs"] if k != auto_name)
    if "field_bindings" in result:
        result["field_bindings"] = tuple(
            (f, k) for f, k in result["field_bindings"]
            if not (f == "system_prompt_template" and k == auto_name)
        )
    return result


def _auto_fields_last(node_state: dict[str, Any], auto_name: str) -> bool:
    """Whether the node's auto knob and binding come last, where Mode appends them."""
    knobs = list(node_state.get("knobs") or ())
    bindings = [tuple(b) for b in node_state.get("field_bindings") or ()]
    return ((not knobs or knobs[-1] == auto_name)
            and (not bindings or bindings[-1] == ("system_prompt_template", auto_name)))


def _edge_key(e: dict[str, Any]) -> tuple[str, str, str | None]:
    return (e.get("source", ""), e.get("target", ""), e.get("condition"))


def _diff_node(seed: dict[str, Any], winner: dict[str, Any]) -> dict[str, Any]:
    """Fields that changed between seed and winner for a single node."""
    changed: dict[str, Any] = {}
    all_keys = set(seed) | set(winner)
    all_keys.discard("id")
    for key in sorted(all_keys):
        sv = seed.get(key)
        wv = winner.get(key)
        if sv != wv:
            changed[key] = wv
    return changed


# ── write-back ───────────────────────────────────────────────────────────


@dataclass
class WritebackChange:
    """One change applied to the original source, with its tier."""
    description: str
    tier: int  # 1 = anchored patch, 2 = fallback statement


@dataclass
class WritebackResult:
    """The result of a minimal write-back."""
    source: str
    changes: list[WritebackChange]
    fell_back_to_full_render: bool = False


def write_back(
    original_source: str,
    class_name: str,
    seed_state: dict[str, Any],
    winner_state: dict[str, Any],
    *,
    package: str = "",
    exclude_knob_values: set[str] | None = None,
) -> WritebackResult:
    """Write the structural diff between seed and winner into a copy of the
    original source, using the smallest possible change at each point.

    Returns the patched source and a record of which changes landed at which
    tier.  If the round-trip check fails on the minimal write-back, falls back
    to a full re-render and says so.
    """
    from refactory_dsh.code_edits import (
        AnchorError,
        _ensure_build_override,
        _ensure_declare_override,
        _ensure_graph_var,
        _find_return_graph,
        _graph_var_name,
        _indent_at,
        _insert_line,
        add_node,
        connect,
        disconnect,
        remove_knob,
        remove_node,
        set_knob_default,
        set_node_field,
    )
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.render_mode import (
        _GRAPH_IMPORT,
        _KNOB_IMPORT,
        _ensure_imports,
        _render_value,
        add_knob_to_declare,
    )

    diff = diff_states(seed_state, winner_state)
    if diff.empty:
        return WritebackResult(source=original_source, changes=[])

    # Identify auto-generated knobs so we don't write them (Mode creates them).
    seed_graph = seed_state.get("graph") or {}
    seed_agents = {
        nid for nid, n in (seed_graph.get("nodes") or {}).items()
        if n.get("kind") == "agent"
    }
    seed_auto_names = {f"{nid}__system_prompt" for nid in seed_agents}
    user_declared = set(seed_state.get("knobs") or {}) - seed_auto_names
    winner_graph = winner_state.get("graph") or {}
    auto_knobs = _auto_generated_knobs(winner_graph, user_declared)
    # Left to Mode only where Mode makes the knob exactly: the same value and the spec it
    # gives an auto knob. A copied agent keeps the original's spec ("system prompt for
    # <original>"); that knob is declared, and then Mode does not bind it on the node, so
    # the node's own lists say it.
    winner_knobs = winner_state.get("knobs") or {}

    def _made_by_mode(name: str) -> bool:
        entry = winner_knobs.get(name)
        if entry is None:
            return True
        node_id = name.rsplit("__system_prompt", 1)[0]
        made = Knob(auto_knobs[name], "str", description=f"system prompt for {node_id}").spec()
        return entry.get("value") == auto_knobs[name] and (entry.get("spec") or {}) == made

    mode_made = auto_knobs
    auto_knobs = {name: value for name, value in auto_knobs.items() if _made_by_mode(name)}

    source = original_source
    changes: list[WritebackChange] = []

    source = _ensure_build_override(source, class_name)
    source = _ensure_declare_override(source, class_name)
    source = _ensure_graph_var(source, class_name)

    for nid in diff.nodes_removed:
        before = source
        source = remove_node(source, class_name, nid, package=package)
        tier = 1 if len(source.splitlines()) <= len(before.splitlines()) else 2
        changes.append(WritebackChange(f"remove node {nid!r}", tier))

    for node_state in diff.nodes_added:
        nid = node_state["id"]
        auto_name = auto_knobs.get(f"{nid}__system_prompt")
        clean_state = node_state
        if auto_name is not None and _auto_fields_last(node_state, f"{nid}__system_prompt"):
            # Mode appends them when it builds the node; elsewhere in the lists they are
            # written as they are, so the built order is the winner's.
            clean_state = _strip_auto_fields(node_state, f"{nid}__system_prompt")
        source = _ensure_imports(source, {"Graph": _GRAPH_IMPORT, "Node": _GRAPH_IMPORT})
        source = add_node(source, class_name, clean_state)
        changes.append(WritebackChange(f"add node {nid!r}", 2))

    # An automatic prompt knob the code now declares (a search changed its value, or it
    # is a copy's) is no longer made by Mode, and Mode then neither lists it on the step
    # nor binds it to the step's system prompt; the step's own lists say both. An added
    # step is written with its lists whole.
    nodes_changed = {nid: dict(fields) for nid, fields in diff.nodes_changed}
    added_ids = {n["id"] for n in diff.nodes_added}
    winner_nodes = winner_graph.get("nodes") or {}
    for name in sorted(mode_made.keys() - auto_knobs.keys()):
        nid = name.rsplit("__system_prompt", 1)[0]
        if nid in added_ids or nid not in winner_nodes:
            continue
        fields = nodes_changed.setdefault(nid, {})
        node = winner_nodes[nid]
        fields.setdefault("knobs", tuple(node.get("knobs") or ()))
        fields.setdefault("field_bindings",
                          tuple(tuple(b) for b in node.get("field_bindings") or ()))

    for nid, changed_fields in nodes_changed.items():
        # Each field on the node's own line where the author's code can say it. A field
        # that cannot be said there becomes a statement after the construction, and then
        # the node's whole change is one statement: its fields are checked against each
        # other when it is built (a binding names one of its knobs, a rename one of its
        # files), so they change together (``Node.with_fields``).
        gv = _graph_var_name(source, class_name)
        in_place: str | None = source
        for fname, fval in changed_fields.items():
            edited = _try_anchored(
                lambda s, f=fname, v=fval: set_node_field(s, class_name, nid, f, v),
                in_place)
            if edited is None or f"{gv}.nodes[{nid!r}].with_field(" in edited:
                in_place = None
                break
            in_place = edited
        if in_place is not None:
            source = in_place
            changes += [WritebackChange(f"set {nid!r}.{f}", 1) for f in changed_fields]
            continue
        insert_pos = _find_return_graph(source, class_name)
        indent = _indent_at(source, insert_pos)
        args = ", ".join(f"{f}={_render_value(v)}" for f, v in changed_fields.items())
        line = f"{indent}{gv}.nodes[{nid!r}] = {gv}.nodes[{nid!r}].with_fields({args})\n"
        source = _insert_line(source, insert_pos, line)
        changes += [WritebackChange(f"set {nid!r}.{f}", 2) for f in changed_fields]

    for e in diff.edges_removed:
        src, dst, cond = e.get("source", ""), e.get("target", ""), e.get("condition")
        before = source
        source = disconnect(source, class_name, src, dst, cond, package=package)
        tier = 1 if len(source.splitlines()) <= len(before.splitlines()) else 2
        changes.append(WritebackChange(f"disconnect {src!r} -> {dst!r}", tier))

    for e in diff.edges_added:
        src, dst, cond = e.get("source", ""), e.get("target", ""), e.get("condition")
        source = connect(source, class_name, src, dst, cond)
        changes.append(WritebackChange(f"connect {src!r} -> {dst!r}", 2))

    if diff.start_changed:
        _old_start, new_start = diff.start_changed
        gv = _graph_var_name(source, class_name)
        insert_pos = _find_return_graph(source, class_name)
        indent = _indent_at(source, insert_pos)
        source = _insert_line(source, insert_pos,
                              f"{indent}{gv}.start = {new_start!r}\n")
        changes.append(WritebackChange(f"set start to {new_start!r}", 2))

    for name in diff.knobs_removed:
        try:
            source = remove_knob(source, class_name, name, package=package)
            changes.append(WritebackChange(f"remove knob {name!r}", 1))
        except (AnchorError, ValueError):
            changes.append(WritebackChange(f"remove knob {name!r}", 2))

    for name, entry in diff.knobs_added.items():
        if name in auto_knobs:
            continue
        source = _ensure_imports(source, {"Knob": _KNOB_IMPORT})
        spec = entry.get("spec") or {}
        value = entry.get("value", spec.get("default"))
        knob_obj = Knob.from_spec({**spec, "default": value})
        source = add_knob_to_declare(source, class_name, name, knob_obj)
        changes.append(WritebackChange(f"add knob {name!r}", 2))

    _excluded = exclude_knob_values or set()
    for name, entry in diff.knobs_changed.items():
        if name in _excluded:
            continue
        if name in auto_knobs:
            value = entry.get("value")
            if value == auto_knobs[name]:
                continue
        value = entry.get("value")
        if value is not None:
            tier = _try_anchored(
                lambda s, n=name, v=value: set_knob_default(
                    s, class_name, n, v, package=package),
                source,
            )
            if tier is not None:
                source = tier
                changes.append(WritebackChange(f"set knob {name!r}", 1))
            else:
                spec = entry.get("spec") or {}
                knob_obj = Knob.from_spec({**spec, "default": value})
                source = _ensure_imports(source, {"Knob": _KNOB_IMPORT})
                source = add_knob_to_declare(source, class_name, name, knob_obj)
                changes.append(WritebackChange(f"set knob {name!r}", 2))

    return WritebackResult(source=source, changes=changes)


def _try_anchored(fn, source: str) -> str | None:
    """Try an anchored (tier 1) edit; return new source or None on AnchorError."""
    from refactory_dsh.code_edits import AnchorError
    try:
        return fn(source)
    except (AnchorError, ValueError):
        return None


def verify_round_trip(
    source: str,
    class_name: str,
    winner_state: dict[str, Any],
    *,
    package: str = "",
) -> str | None:
    """Load the written source and check its state matches the winner's.

    Returns None on success, or an error message on mismatch.
    """
    from refactory_dsh.code_edits import load_mode_from_source

    try:
        _mode, got = load_mode_from_source(source, class_name, package=package)
    except Exception as exc:  # noqa: BLE001
        return f"written source does not load: {exc}"

    got_knobs = got.get("knobs") or {}
    winner_knobs = winner_state.get("knobs") or {}

    if set(got_knobs) != set(winner_knobs):
        extra = sorted(set(got_knobs) - set(winner_knobs))
        missing = sorted(set(winner_knobs) - set(got_knobs))
        return f"knob set mismatch: extra={extra}, missing={missing}"

    for kname in winner_knobs:
        actual = got_knobs[kname]
        orig = winner_knobs[kname]
        if actual["value"] != orig["value"]:
            return f"knob {kname!r}: value mismatch"
        orig_spec = {k: v for k, v in orig["spec"].items() if k != "default"}
        got_spec = {k: v for k, v in actual["spec"].items() if k != "default"}
        if got_spec != orig_spec:
            return f"knob {kname!r}: spec mismatch"

    if got["graph"] != winner_state["graph"]:
        return "graph mismatch"
    if got.get("ports") != winner_state.get("ports"):
        return "ports mismatch"
    if got.get("memory") != winner_state.get("memory"):
        return "memory mismatch"
    return None
