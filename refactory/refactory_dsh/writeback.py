"""Write a run's winner back into the searched mode's code as the smallest change.

The outer loop searches on graph data: a candidate is a state, and an edit is
`nn.edits.apply` on it. The code is the output. When a winner is adopted, this module
writes the difference between the searched mode's own state and the winner's into a
copy of that mode's source, instead of re-rendering all of ``build()`` and
``declare()``. The author's loops, helpers and comments stay; the change reads as a
diff.

**What is written.** The two endpoint states are diffed (`diff_graphs`, then the knobs), never the
edit history, so edits that cancelled out or were superseded leave no trace. Each
change is written by the `code_edits` patch helpers, which pick the most local form
that works:

- ``in_place``: an existing line is edited or deleted -- a literal ``Node("id", ...)``
  keyword, a literal ``graph.connect``, a ``declare()`` entry;
- ``appended``: a statement goes after the author's construction and before
  ``return graph`` -- a new ``graph.add(Node(...))``, ``graph.nodes[id].field = ...``,
  an ``edges`` filter for a loop- or helper-built edge.

``appended`` can express nearly any graph difference. What it cannot reach is a part
the mode makes after ``build()`` returns, or a knob declared outside the class's own
``declare()`` (a shared helper's); there the writer stops at the first change that
did not take, and adopt renders the mode whole instead.

**How it is checked.** The written source is loaded and built, and its state must
equal the winner's (`state_mismatch`, the rule adopt has always checked). If it does
not after a few passes, `WriteBackError` says why and the caller falls back to the
full re-render (``--flatten`` asks for that outright).
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any

from refactory_dsh.nn.graph import Node

#: The suffix of the system-prompt knob a mode declares on every agent node by itself
#: (`Mode._auto_system_prompt_knobs`).
AUTO_SYSTEM_PROMPT_SUFFIX = "__system_prompt"

#: How many diff-and-write passes before giving up. A pass can expose more to write:
#: an added agent node brings its automatic system-prompt knob, whose value the next
#: pass sets.
MAX_PASSES = 3


class WriteBackError(ValueError):
    """The winner could not be written as a change to the searched mode's code."""


@dataclass(frozen=True)
class Change:
    """One difference written into the code, and how it landed."""

    kind: str  # add_node | remove_node | set_field | add_edge | remove_edge | set_start
    #          | add_knob | remove_knob | set_knob_default
    target: str
    tier: str  # in_place | appended

    def to_json(self) -> dict[str, str]:
        return {"kind": self.kind, "target": self.target, "tier": self.tier}


# ── comparing states ───────────────────────────────────────────────────────


def state_mismatch(got: dict[str, Any], want: dict[str, Any]) -> str | None:
    """Why ``got`` is not the state ``want`` names, or ``None`` when it is.

    A knob's ``spec.default`` may differ (writing a winner moves its values into the
    defaults); every other field -- knob values, the rest of each spec, the graph,
    ports and memory -- must match.
    """
    got_knobs = got.get("knobs") or {}
    want_knobs = want.get("knobs") or {}
    if set(got_knobs) != set(want_knobs):
        extra = sorted(set(got_knobs) - set(want_knobs))
        missing = sorted(set(want_knobs) - set(got_knobs))
        return f"knob set mismatch: extra={extra}, missing={missing}"
    for name in sorted(want_knobs):
        if got_knobs[name]["value"] != want_knobs[name]["value"]:
            return (f"knob {name!r}: got {_trunc(got_knobs[name]['value'])}, "
                    f"winner {_trunc(want_knobs[name]['value'])}")
        if _spec_sans_default(got_knobs[name]) != _spec_sans_default(want_knobs[name]):
            return f"knob {name!r}: spec (excluding default) differs"
    if got.get("graph") != want.get("graph"):
        return "graph differs from winner"
    if got.get("ports") != want.get("ports"):
        return "ports differ from winner"
    if got.get("memory") != want.get("memory"):
        return "memory differs from winner"
    return None


def _spec_sans_default(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in (entry.get("spec") or {}).items() if k != "default"}


def _trunc(value: Any, limit: int = 80) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _auto_name(node_id: str) -> str:
    return f"{node_id}{AUTO_SYSTEM_PROMPT_SUFFIX}"


def _auto_spec(node_id: str) -> dict[str, Any]:
    """The spec (excluding default) of the system-prompt knob a mode declares on an
    agent node by itself."""
    from refactory_dsh.nn.knob import Knob

    return _spec_sans_default({"spec": Knob("", "str", description=f"system prompt for {node_id}").spec()})


def _without_auto(node_state: dict[str, Any], knobs: dict[str, Any]) -> dict[str, Any]:
    """A node's state without the binding to its automatic system-prompt knob, when
    the mode would add that binding by itself as it builds (so writing it would declare
    it twice).

    Only a binding the mode would make the same way is dropped: the knob is the last
    in ``knobs`` and its binding the last in ``field_bindings`` (the mode appends
    them), and its spec is the one the mode gives it. Anything else -- a copied node
    whose bound knobs keep the original's order, or whose knob says it is the
    original's -- is kept, written as it is, and the knob declared explicitly.
    """
    nid = str(node_state.get("id", ""))
    auto = _auto_name(nid)
    node_knobs = list(node_state.get("knobs") or ())
    bindings = [tuple(pair) for pair in node_state.get("field_bindings") or ()]
    natural = (
        node_state.get("kind") == "agent"
        and node_knobs[-1:] == [auto]
        and bindings[-1:] == [("system_prompt_template", auto)]
        and auto in knobs
        and _spec_sans_default(knobs[auto]) == _auto_spec(nid)
    )
    if not natural:
        return dict(node_state)
    out = dict(node_state)
    out["knobs"] = node_knobs[:-1]
    if bindings[:-1]:
        out["field_bindings"] = [list(pair) for pair in bindings[:-1]]
    else:
        del out["field_bindings"]
    return out


def _edge_key(edge: dict[str, Any]) -> tuple[str, str, str | None]:
    return (str(edge["source"]), str(edge["target"]), edge.get("condition") or None)


# ── the diff ───────────────────────────────────────────────────────────────


@dataclass
class GraphDiff:
    """What turns one graph state into another."""

    removed_edges: list[tuple[str, str, str | None]]
    removed_nodes: list[str]
    added_nodes: list[dict[str, Any]]
    changed_fields: list[tuple[str, str, Any]]  # (node id, field, the winner's value)
    added_edges: list[tuple[str, str, str | None]]
    start: str | None  # the winner's start, when it moved

    def empty(self) -> bool:
        return not (self.removed_edges or self.removed_nodes or self.added_nodes
                    or self.changed_fields or self.added_edges or self.start is not None)


def diff_graphs(have: dict[str, Any], want: dict[str, Any],
                have_knobs: dict[str, Any] | None = None,
                want_knobs: dict[str, Any] | None = None) -> GraphDiff:
    """The structural difference from graph state ``have`` to ``want``.

    Node fields are compared without the automatic system-prompt binding
    (`_without_auto`). An edge whose endpoint goes with a removed node is not listed
    separately: removing the node removes it.
    """
    have_nodes = have.get("nodes") or {}
    want_nodes = want.get("nodes") or {}
    have_knobs = have_knobs or {}
    want_knobs = want_knobs or {}
    removed_nodes = sorted(set(have_nodes) - set(want_nodes))
    added_nodes = [_without_auto(want_nodes[nid], want_knobs) for nid in sorted(set(want_nodes) - set(have_nodes))]
    changed: list[tuple[str, str, Any]] = []
    for nid in sorted(set(have_nodes) & set(want_nodes)):
        before = _without_auto(have_nodes[nid], have_knobs)
        after = _without_auto(want_nodes[nid], want_knobs)
        if before == after:
            continue
        typed = Node.from_state(after)
        for field in sorted((set(before) | set(after)) - {"id"}):
            if before.get(field) != after.get(field):
                changed.append((nid, field, getattr(typed, field)))
    gone = set(removed_nodes)
    have_edges = {_edge_key(e) for e in have.get("edges") or ()}
    want_edges = {_edge_key(e) for e in want.get("edges") or ()}
    removed_edges = sorted((e for e in have_edges - want_edges
                            if e[0] not in gone and e[1] not in gone),
                           key=lambda e: (e[0], e[1], e[2] or ""))
    added_edges = sorted(want_edges - have_edges, key=lambda e: (e[0], e[1], e[2] or ""))
    start = want.get("start", "") if have.get("start", "") != want.get("start", "") else None
    return GraphDiff(removed_edges, removed_nodes, added_nodes, changed, added_edges, start)


# ── writing ────────────────────────────────────────────────────────────────


def _tier(before: str, after: str) -> str:
    """``in_place`` when the author's existing lines were edited or deleted;
    ``appended`` when the change only added lines."""
    ops = difflib.SequenceMatcher(None, before.splitlines(), after.splitlines(),
                                  autojunk=False).get_opcodes()
    return "in_place" if any(tag in ("replace", "delete") for tag, *_ in ops) else "appended"


class _Writer:
    """Applies changes to one source text, recording each `Change`."""

    def __init__(self, source: str, class_name: str, package: str, source_file: str) -> None:
        from refactory_dsh import code_edits as ce

        self.ce = ce
        self.class_name = class_name
        self.package = package
        self.source_file = source_file
        self.changes: list[Change] = []
        # Overrides the patch helpers need: a build()/declare() of the class's own
        # (``super()`` when inherited from another module) and a named graph.
        source = ce._ensure_build_override(source, class_name)
        source = ce._ensure_declare_override(source, class_name)
        self.source = ce._ensure_graph_var(source, class_name)

    def built(self) -> dict[str, Any]:
        try:
            return self.ce._built_state(self.source, self.class_name, package=self.package,
                                        source_file=self.source_file)
        except Exception as exc:  # noqa: BLE001 - reported, then the caller falls back
            raise WriteBackError(f"the written code does not load: {exc}") from exc

    def apply(self, kind: str, target: str, patch: Any) -> None:
        if any(c.kind == kind and c.target == target for c in self.changes):
            # Written once already and the build still disagrees: the mode's code makes
            # this part some other way (a knob added outside ``declare()``, say), and
            # writing it again would change nothing.
            raise WriteBackError(
                f"{kind} {target}: written, but the mode's code still builds it "
                "differently (it is made somewhere the patch does not reach)")
        before = self.source
        try:
            self.source = patch(before)
        except self.ce.AnchorError as exc:
            raise WriteBackError(f"{kind} {target}: {exc}") from exc
        self.changes.append(Change(kind, target, _tier(before, self.source)))

    # One pass over the graph, then one over the knobs.

    def write_graph(self, diff: GraphDiff) -> None:
        ce, cls, pkg = self.ce, self.class_name, self.package
        for src, dst, cond in diff.removed_edges:
            self.apply("remove_edge", _edge_label(src, dst, cond),
                       lambda s, a=src, b=dst, c=cond: ce.disconnect(s, cls, a, b, c, package=pkg))
        for nid in diff.removed_nodes:
            self.apply("remove_node", nid,
                       lambda s, n=nid: ce.remove_node(s, cls, n, package=pkg))
        for node in diff.added_nodes:
            self.apply("add_node", str(node["id"]),
                       lambda s, n=node: ce.add_node(s, cls, n))
        for nid, field, value in diff.changed_fields:
            self.apply("set_field", f"{nid}.{field}",
                       lambda s, n=nid, f=field, v=value: ce.set_node_field(s, cls, n, f, v))
        for src, dst, cond in diff.added_edges:
            self.apply("add_edge", _edge_label(src, dst, cond),
                       lambda s, a=src, b=dst, c=cond: ce.connect(s, cls, a, b, c))
        if diff.start is not None:
            self.apply("set_start", diff.start or '""',
                       lambda s, n=diff.start: ce._set_start(s, cls, n))

    def write_knobs(self, have: dict[str, Any], want: dict[str, Any]) -> None:
        from refactory_dsh.nn.knob import Knob

        ce, cls, pkg = self.ce, self.class_name, self.package
        have_knobs = have.get("knobs") or {}
        want_knobs = want.get("knobs") or {}
        for name in sorted(set(have_knobs) - set(want_knobs)):
            self.apply("remove_knob", name,
                       lambda s, n=name: ce.remove_knob(s, cls, n, package=pkg))
        for name in sorted(set(want_knobs) - set(have_knobs)):
            entry = want_knobs[name]
            knob = Knob.from_spec({**(entry.get("spec") or {}), "default": entry.get("value")})
            self.apply("add_knob", name, lambda s, n=name, k=knob: ce.add_knob(s, cls, n, k))
        changed = [name for name in sorted(set(have_knobs) & set(want_knobs))
                   if have_knobs[name]["value"] != want_knobs[name]["value"]
                   or _spec_sans_default(have_knobs[name]) != _spec_sans_default(want_knobs[name])]
        if not changed:
            return
        declared = set(ce._declared_knob_names(self.source, cls, package=pkg))
        graph_nodes = (want.get("graph") or {}).get("nodes") or {}
        for name in changed:
            if (_spec_sans_default(have_knobs[name]) != _spec_sans_default(want_knobs[name])
                    and name not in declared):
                # A knob the mode declares by itself (an agent's system prompt), with a
                # spec of the winner's own: declaring it overrides the automatic one.
                entry = want_knobs[name]
                knob = Knob.from_spec({**(entry.get("spec") or {}), "default": entry.get("value")})
                self.apply("add_knob", name, lambda s, n=name, k=knob: ce.add_knob(s, cls, n, k))
                continue
            if _spec_sans_default(have_knobs[name]) != _spec_sans_default(want_knobs[name]):
                raise WriteBackError(
                    f"knob {name!r}: its spec changed beyond its default, which a "
                    "change to its declaration cannot say")
            value = want_knobs[name]["value"]
            if name in declared:
                self.apply("set_knob_default", name,
                           lambda s, n=name, v=value: ce.set_knob_default(s, cls, n, v, package=pkg))
            elif (name.endswith(AUTO_SYSTEM_PROMPT_SUFFIX)
                  and name.removesuffix(AUTO_SYSTEM_PROMPT_SUFFIX) in graph_nodes):
                self.apply("set_knob_default", name,
                           lambda s, n=name, v=value: ce._promote_auto_knob(s, cls, n, v))
            else:
                raise WriteBackError(f"knob {name!r} is not declared by the mode's code")


def _edge_label(src: str, dst: str, cond: str | None) -> str:
    return f"{src} -> {dst}" + (f" [{cond}]" if cond else "")


def write_back(
    source: str,
    class_name: str,
    winner_state: dict[str, Any],
    *,
    package: str = "",
    source_file: str = "",
) -> tuple[str, list[Change]]:
    """``source`` with ``class_name`` changed so that it builds ``winner_state``.

    Returns the new source and the changes written, in order. Raises `WriteBackError`
    when the result does not build the winner's state after `MAX_PASSES` passes.
    """
    writer = _Writer(source, class_name, package, source_file)
    for _ in range(MAX_PASSES):
        have = writer.built()
        reason = state_mismatch(have, winner_state)
        if reason is None:
            return writer.source, writer.changes
        written = len(writer.changes)
        diff = diff_graphs(have.get("graph") or {}, winner_state.get("graph") or {},
                           have.get("knobs") or {}, winner_state.get("knobs") or {})
        if not diff.empty():
            writer.write_graph(diff)
            have = writer.built()
        writer.write_knobs(have, winner_state)
        if len(writer.changes) == written:
            # Nothing left this pass can write (ports, memory, a binding the mode's
            # code makes by itself): another pass would write nothing either.
            raise WriteBackError(reason)
    reason = state_mismatch(writer.built(), winner_state)
    if reason is not None:
        raise WriteBackError(reason)
    return writer.source, writer.changes
