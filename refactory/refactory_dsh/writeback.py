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
    """Knobs that ``Mode._auto_system_prompt_knobs`` would create.

    Replicates the rule in ``nn/mode.py``: for each agent node whose
    ``system_prompt_template`` is not already bound by a user knob,
    ``"{node_id}__system_prompt"`` is auto-generated with default =
    ``system_prompt_template or ""``.  Skipped when the name collides with
    a user-declared knob.
    """
    nodes = graph_state.get("nodes") or {}
    auto: dict[str, str] = {}
    for node_id in sorted(nodes):
        node = nodes[node_id]
        if node.get("kind") != "agent":
            continue
        auto_name = f"{node_id}__system_prompt"
        if auto_name in user_declared_knobs:
            continue
        field_bindings = node.get("field_bindings") or ()
        if any(f == "system_prompt_template" and k != auto_name
               for f, k in field_bindings):
            continue
        auto[auto_name] = node.get("system_prompt_template") or ""
    return auto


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
        if auto_name is not None:
            clean_state = _strip_auto_fields(node_state, f"{nid}__system_prompt")
        source = _ensure_imports(source, {"Graph": _GRAPH_IMPORT, "Node": _GRAPH_IMPORT})
        source = add_node(source, class_name, clean_state)
        changes.append(WritebackChange(f"add node {nid!r}", 2))

    for nid, changed_fields in diff.nodes_changed:
        for fname, fval in changed_fields.items():
            tier = _try_anchored(
                lambda s, f=fname, v=fval: set_node_field(s, class_name, nid, f, v),
                source,
            )
            if tier is not None:
                source = tier
                changes.append(WritebackChange(f"set {nid!r}.{fname}", 1))
            else:
                gv = _graph_var_name(source, class_name)
                insert_pos = _find_return_graph(source, class_name)
                indent = _indent_at(source, insert_pos)
                line = f"{indent}{gv}.nodes[{nid!r}].{fname} = {_render_value(fval)}\n"
                source = _insert_line(source, insert_pos, line)
                changes.append(WritebackChange(f"set {nid!r}.{fname}", 2))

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
            auto_default = auto_knobs[name]
            value = entry.get("value")
            if value == auto_default:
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
