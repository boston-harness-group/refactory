"""Code-patch primitives: every edit is a source-level change to mode.py.

Built on ``render_mode``'s AST tools, working on **any** ``build()``/``declare()``
body, hand-written or rendered.  Anchors are node ids (the ``Node(...)`` call whose
first positional argument is the string literal) and knob names (the ``declare()``
dict keys).  An unresolvable anchor refuses with ``E-code-anchor``.

Each primitive returns new source; the rest of the file stays byte-identical.
"""

from __future__ import annotations

import ast
import functools
import os
import contextlib
import contextvars
import json as _json
import sys
import types
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from refactory_dsh.nn.graph import Graph, Node
from refactory_dsh.nn.knob import Knob
from refactory_dsh.nn.mode import Mode
from refactory_dsh.render_mode import (
    _find_class,
    _find_method,
    _render_connect,
    _render_node_add,
    _render_value,
    _ensure_imports,
    _GRAPH_IMPORT,
    _KNOB_IMPORT,
    parse_source,
    value_end,
)


# ── result types ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CodeEdit:
    """A successful code patch: the new source, the state loaded from it, and the run
    inputs (launch values, ``Mode(knobs=...)``) that still apply: a knob whose default
    the patch changed is the edit's now, so its launch value no longer overrides it."""
    source: str
    state: dict[str, Any]
    run_inputs: dict[str, Any] | None = None


@dataclass(frozen=True)
class Refusal:
    """A code patch that cannot be applied, with a reason code."""
    code: str
    message: str


# ── anchor errors ─────────────────────────────────────────────────────────


class AnchorError(ValueError):
    """An anchor (node id or knob name) could not be found in the source."""

    def __init__(self, message: str, code: str = "E-code-anchor") -> None:
        super().__init__(message)
        self.code = code


# ── AST anchor helpers ────────────────────────────────────────────────────


def _node_id_from_call(call: ast.Call) -> str | None:
    """Extract the node id from a ``Node(...)`` call: its first positional arg."""
    if not call.args:
        return None
    first = call.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value
    return None


def _is_node_call(node: ast.expr) -> bool:
    """True when ``node`` is ``Node(...)``."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name) and func.id == "Node":
        return True
    if isinstance(func, ast.Attribute) and func.attr == "Node":
        return True
    return False


def _is_graph_add(stmt: ast.stmt) -> tuple[ast.Call, str] | None:
    """If ``stmt`` is ``graph.add(Node(...))`` or ``g.add(Node(...))``, return
    the Node call and the node id.  Otherwise None."""
    if not isinstance(stmt, ast.Expr):
        return None
    call = stmt.value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "add"):
        return None
    if len(call.args) != 1:
        return None
    inner = call.args[0]
    if not _is_node_call(inner):
        return None
    node_id = _node_id_from_call(inner)
    if node_id is None:
        return None
    return inner, node_id


def _is_graph_connect(stmt: ast.stmt) -> tuple[str, str, str | None] | None:
    """If ``stmt`` is ``graph.connect(src, dst)`` or with condition, return
    ``(src, dst, condition)``."""
    if not isinstance(stmt, ast.Expr):
        return None
    call = stmt.value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "connect"):
        return None
    if len(call.args) < 2:
        return None
    src_node = call.args[0]
    dst_node = call.args[1]
    if not (isinstance(src_node, ast.Constant) and isinstance(src_node.value, str)):
        return None
    if not (isinstance(dst_node, ast.Constant) and isinstance(dst_node.value, str)):
        return None
    condition = None
    if len(call.args) > 2:
        cond_node = call.args[2]
        if isinstance(cond_node, ast.Constant):
            condition = cond_node.value
    for kw in call.keywords:
        if kw.arg == "condition" and isinstance(kw.value, ast.Constant):
            condition = kw.value.value
    return src_node.value, dst_node.value, condition


def _find_build_body(source: str, class_name: str) -> tuple[ast.FunctionDef, ast.ClassDef]:
    """Return the class's own ``build`` method and the class, or raise AnchorError when
    the class does not define one itself (a patch goes into the class's own code; the
    caller adds an override first, `_ensure_build_override`)."""
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise AnchorError(f"class {class_name!r} not found in source")
    # Only the class's OWN build(): a base class's build (or a helper it calls) is
    # shared with other modes, so a patch there would change them too. An inherited
    # build gets an override first (`_ensure_build_override`).
    method = _find_method(cls, "build")
    if method is not None:
        return method, cls
    raise AnchorError(f"{class_name} has no build() of its own")


def _ensure_build_override(source: str, class_name: str) -> str:
    """If the class has no ``build()`` (inherited cross-module), insert a
    minimal override: ``def build(self) -> Graph: graph = super().build(); return graph``
    (``Graph`` imported, so the annotation resolves whatever the file imports)."""
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise AnchorError(f"class {class_name!r} not found in source")
    if _find_method(cls, "build") is not None:
        return source
    end_line = cls.end_lineno or cls.lineno
    lines = source.splitlines(keepends=True)
    indent = "    "
    override = (
        f"\n{indent}def build(self) -> Graph:\n"
        f"{indent}{indent}graph = super().build()\n"
        f"{indent}{indent}return graph\n"
    )
    lines.insert(end_line, override)
    source = "".join(lines)
    source = _ensure_imports(source, {"Graph": _GRAPH_IMPORT, "Node": _GRAPH_IMPORT})
    return source


def _ensure_declare_override(source: str, class_name: str) -> str:
    """If the class itself has no ``declare()`` (inherited from a parent),
    insert a minimal override: ``knobs = dict(super().declare()); return knobs``.

    Checks the class directly, not parent classes — the override is needed
    so ``add_knob`` can insert into the child's declare without losing the
    parent's knobs.
    """
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise AnchorError(f"class {class_name!r} not found in source")
    if _find_method(cls, "declare") is not None:
        return source
    end_line = cls.end_lineno or cls.lineno
    lines = source.splitlines(keepends=True)
    indent = "    "
    override = (
        f"\n{indent}@classmethod\n"
        f"{indent}def declare(cls) -> dict[str, Knob]:\n"
        f"{indent}{indent}knobs = dict(super().declare())\n"
        f"{indent}{indent}return knobs\n"
    )
    lines.insert(end_line, override)
    return _ensure_imports("".join(lines), {"Knob": _KNOB_IMPORT})


def _build_scopes(source: str, class_name: str) -> list[ast.FunctionDef]:
    """The code a patch may edit in place: the class's own ``build()`` only. Module
    helpers it calls and base classes are shared with other modes, so a node or edge
    made there is changed by a statement added to this ``build()`` instead."""
    method, _cls = _find_build_body(source, class_name)
    return [method]


def _find_declare_body(source: str, class_name: str) -> tuple[ast.FunctionDef, ast.ClassDef]:
    """Return the class's own ``declare`` method and the class, or raise AnchorError when
    the class does not define one itself (`_ensure_declare_override` adds one)."""
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise AnchorError(f"class {class_name!r} not found in source")
    # Only the class's OWN declare(), for the same reason as build().
    method = _find_method(cls, "declare")
    if method is not None:
        return method, cls
    raise AnchorError(f"{class_name} has no declare() of its own")


def _find_node_stmt(source: str, class_name: str, node_id: str,
                    *, literal_only: bool = False) -> tuple[int, int]:
    """Find the line range (0-indexed, start inclusive, end exclusive) of the
    ``graph.add(Node(node_id, ...))`` statement in ``build()`` or its helpers.

    Falls back to dynamic adds (``graph.add(<call>())``) when no literal match
    is found, matching by exclusion against the loaded state.  Set
    *literal_only* to skip the fallback (useful for position-aware insertion
    where a dynamic add inside a loop would be an incorrect anchor).
    """
    known: list[str] = []
    dynamic_adds: list[ast.stmt] = []
    for scope in _build_scopes(source, class_name):
        for stmt in ast.walk(scope):
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
                continue
            func = stmt.value.func
            if not (isinstance(func, ast.Attribute) and func.attr == "add"):
                continue
            if len(stmt.value.args) != 1:
                continue
            inner = stmt.value.args[0]
            result = _is_graph_add(stmt)
            if result is not None:
                _call, found_id = result
                if found_id == node_id:
                    start = stmt.lineno - 1
                    end = stmt.end_lineno or (start + 1)
                    return start, end
                known.append(found_id)
            elif isinstance(inner, ast.Call):
                dynamic_adds.append(stmt)
    if not literal_only and len(dynamic_adds) == 1 and node_id not in known:
        stmt = dynamic_adds[0]
        start = stmt.lineno - 1
        end = stmt.end_lineno or (start + 1)
        return start, end
    raise AnchorError(
        f"node {node_id!r} not found as a string literal in {class_name}.build(); "
        f"known nodes: {known or 'none'}"
    )


def _find_connect_stmts(source: str, class_name: str, node_id: str) -> list[tuple[int, int]]:
    """Find all ``graph.connect(...)`` statements that mention ``node_id``
    as source or target. Returns list of (start, end) line ranges."""
    ranges = []
    for scope in _build_scopes(source, class_name):
        for stmt in ast.walk(scope):
            result = _is_graph_connect(stmt)
            if result is not None:
                src, dst, _cond = result
                if src == node_id or dst == node_id:
                    start = stmt.lineno - 1
                    end = stmt.end_lineno or (start + 1)
                    ranges.append((start, end))
    return ranges


def _find_specific_connect(
    source: str, class_name: str, src: str, dst: str, condition: str | None,
) -> tuple[int, int]:
    """Find the LAST ``graph.connect(src, dst, condition=...)`` statement (patches run
    in order, so the last one is the one that made the edge as it stands)."""
    found: tuple[int, int] | None = None
    for scope in _build_scopes(source, class_name):
        for stmt in ast.walk(scope):
            result = _is_graph_connect(stmt)
            if result is not None:
                found_src, found_dst, found_cond = result
                if found_src == src and found_dst == dst and (found_cond or None) == (condition or None):
                    start = stmt.lineno - 1
                    end = stmt.end_lineno or (start + 1)
                    if found is None or start > found[0]:
                        found = (start, end)
    if found is not None:
        return found
    raise AnchorError(
        f"edge {src!r} -> {dst!r} (condition={condition!r}) not found in "
        f"{class_name}.build()"
    )


def _ensure_graph_var(source: str, class_name: str) -> str:
    """Ensure build() assigns its result to ``graph`` before returning.

    If build() ends with ``return <call>(...)`` instead of ``return graph``,
    rewrite to ``graph = <call>(...); return graph`` so subsequent patches
    can insert ``graph.add(...)`` statements.
    """
    method, _cls = _find_build_body(source, class_name)
    for stmt in method.body:
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            if isinstance(stmt.value, ast.Name):
                return source
            # Any other expression (a helper call, a chain): name it, so later
            # patches can add statements on the graph before it is returned.
            lines = source.splitlines(keepends=True)
            ret_line = stmt.lineno - 1
            ret_end = stmt.end_lineno or stmt.lineno
            old_text = "".join(lines[ret_line:ret_end])
            indent = old_text[: len(old_text) - len(old_text.lstrip())]
            call_text = old_text.strip().removeprefix("return").strip()
            new_text = f"{indent}graph = {call_text}\n{indent}return graph\n"
            return _replace_lines(source, ret_line, ret_end, new_text)
    return source


def _graph_var_name(source: str, class_name: str) -> str:
    """Return the name of the graph variable used in ``build()`` (e.g. ``graph`` or ``g``)."""
    try:
        scopes = _build_scopes(source, class_name)
    except AnchorError:
        return "graph"
    # The name build() returns is the graph, whatever it is called.
    for stmt in scopes[0].body if scopes else ():
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Name):
            return stmt.value.id
    for scope in scopes:
        for stmt in ast.walk(scope):
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                func = stmt.value.func
                if isinstance(func, ast.Attribute) and func.attr in ("add", "connect"):
                    if isinstance(func.value, ast.Name):
                        return func.value.id
    return "graph"


def _find_return_graph(source: str, class_name: str) -> int:
    """Find the line number (0-indexed) of ``return graph`` in build()."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in ast.walk(method):
        if isinstance(stmt, ast.Return):
            return stmt.lineno - 1
    raise AnchorError(f"no return statement in {class_name}.build()")


def _find_last_connect_or_add(source: str, class_name: str) -> int:
    """Find the last ``graph.add`` or ``graph.connect`` line in build(), or
    the line before ``return graph``."""
    method, _cls = _find_build_body(source, class_name)
    last = -1
    for stmt in ast.walk(method):
        if _is_graph_add(stmt) is not None or _is_graph_connect(stmt) is not None:
            end = stmt.end_lineno or stmt.lineno
            if end > last:
                last = end
    if last >= 0:
        return last  # 1-indexed end_lineno -> 0-indexed insert position
    return _find_return_graph(source, class_name)


def _resolve_constant(tree: ast.Module, name_node: ast.Name) -> str | None:
    """Try to resolve a module-level Name to a string constant."""
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == name_node.id:
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                        return stmt.value.value
    return None


def _find_knob_entry(source: str, class_name: str, knob_name: str) -> tuple[int, int]:
    """Find the line range of a knob entry in declare()'s return dict."""
    tree = parse_source(source)
    method, _cls = _find_declare_body(source, class_name)
    ret_dict = _find_return_dict_node(method)
    if ret_dict is None:
        raise AnchorError(f"{class_name}.declare() has no return dict")
    if not isinstance(ret_dict, ast.Dict):
        if isinstance(ret_dict, ast.Name):
            ret_dict = _resolve_local_to_dict(method, ret_dict, tree)
        if ret_dict is None or not isinstance(ret_dict, ast.Dict):
            raise AnchorError(
                f"{class_name}.declare() does not return a dict literal; "
                "its knobs cannot be anchored statically"
            )
    for key, value in zip(ret_dict.keys, ret_dict.values):
        resolved = None
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            resolved = key.value
        elif isinstance(key, ast.Name):
            resolved = _resolve_constant(tree, key)
        if resolved == knob_name:
            start = key.lineno - 1
            end = (value.end_lineno or key.lineno)
            return start, end
    known = []
    for k in ret_dict.keys:
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            known.append(k.value)
        elif isinstance(k, ast.Name):
            resolved = _resolve_constant(tree, k)
            if resolved:
                known.append(resolved)
    raise AnchorError(
        f"knob {knob_name!r} not found in {class_name}.declare(); "
        f"known knobs: {known or 'none'}"
    )


def _find_return_dict_node(method: ast.FunctionDef) -> ast.Dict | ast.DictComp | None:
    """Find the dict (or dict comp) in declare's return statement."""
    for node in ast.walk(method):
        if isinstance(node, ast.Return) and node.value is not None:
            return node.value
    return None


def _resolve_local_to_dict(
    method: ast.FunctionDef, name_node: ast.Name, tree: ast.Module,
) -> ast.Dict | None:
    """Follow a local variable in *method* back to a dict literal written in *method*
    itself (``knobs = {...}``). A dict a module-level helper returns is shared by every
    class that calls it, so it is never followed: a patch to one class's knobs goes into
    that class's own ``declare()`` (an override before its return)."""
    target_name = name_node.id
    for stmt in method.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == target_name:
                if isinstance(stmt.value, ast.Dict):
                    return stmt.value
    return None


def _resolve_helper_to_knob(
    call: ast.Call, tree: ast.Module,
) -> ast.Call | None:
    """Given a helper call like ``_target_knob()``, find the ``Knob(...)`` literal
    it returns in its module-level function body."""
    func_name: str | None = None
    if isinstance(call.func, ast.Name):
        func_name = call.func.id
    if func_name is None:
        return None
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == func_name:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Return) and node.value is not None:
                    ret = node.value
                    if isinstance(ret, ast.Call):
                        func = ret.func
                        is_knob = ((isinstance(func, ast.Name) and func.id == "Knob") or
                                   (isinstance(func, ast.Attribute) and func.attr == "Knob"))
                        if is_knob:
                            return ret
    return None


def _imperative_disconnect(
    source: str, class_name: str, src: str, dst: str, condition: str | None,
) -> str:
    """Insert an imperative edge-removal statement before ``return graph``."""
    gv = _graph_var_name(source, class_name)
    insert_pos = _find_return_graph(source, class_name)
    if condition:
        pred = (f"e.source == {src!r} and e.target == {dst!r} "
                f"and e.condition == {condition!r}")
    else:
        # A plain edge: no condition, whether stored as None or "".
        pred = (f"e.source == {src!r} and e.target == {dst!r} "
                f"and not e.condition")
    indent = _indent_at(source, insert_pos)
    line = f"{indent}{gv}.edges = [e for e in {gv}.edges if not ({pred})]\n"
    return _insert_line(source, insert_pos, line)


def _set_start(source: str, class_name: str, node_id: str) -> str:
    """Append ``graph.start = node_id`` before build() returns (``""`` leaves the graph
    without a start, which the validator reports, as the editor always did)."""
    gv = _graph_var_name(source, class_name)
    insert_pos = _find_return_graph(source, class_name)
    indent = _indent_at(source, insert_pos)
    return _insert_line(source, insert_pos, f"{indent}{gv}.start = {node_id!r}\n")


def _imperative_remove_node(source: str, class_name: str, node_id: str) -> str:
    """Insert imperative node-removal statements before ``return graph``."""
    gv = _graph_var_name(source, class_name)
    insert_pos = _find_return_graph(source, class_name)
    indent = _indent_at(source, insert_pos)
    lines = (
        f"{indent}del {gv}.nodes[{node_id!r}]\n"
        f"{indent}{gv}.edges = [e for e in {gv}.edges "
        f"if e.source != {node_id!r} and e.target != {node_id!r}]\n"
    )
    return _insert_line(source, insert_pos, lines)


def _find_node_kwarg(source: str, class_name: str, node_id: str,
                     field: str) -> tuple[int, int, ast.keyword | None]:
    """Find a keyword argument in a Node(...) call within build() or its helpers.
    Returns (call_start, call_end, keyword_node_or_None)."""
    for scope in _build_scopes(source, class_name):
        for stmt in ast.walk(scope):
            result = _is_graph_add(stmt)
            if result is not None:
                call, found_id = result
                if found_id == node_id:
                    for kw in call.keywords:
                        if kw.arg == field:
                            return stmt.lineno - 1, stmt.end_lineno or stmt.lineno, kw
                    return stmt.lineno - 1, stmt.end_lineno or stmt.lineno, None
    raise AnchorError(
        f"node {node_id!r} not found in {class_name}.build()"
    )


# ── source manipulation helpers ──────────────────────────────────────────


def _indent_at(source: str, line_no: int) -> str:
    """Return the leading whitespace of the nearest non-blank line at or before *line_no* (0-indexed)."""
    lines = source.splitlines()
    for i in (line_no, line_no - 1, line_no + 1):
        if 0 <= i < len(lines) and lines[i].strip():
            return lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    return "        "


def _delete_lines(source: str, ranges: list[tuple[int, int]]) -> str:
    """Delete the given line ranges from source. Ranges are (start, end) 0-indexed."""
    if not ranges:
        return source
    lines = source.splitlines(keepends=True)
    to_delete: set[int] = set()
    for start, end in ranges:
        for i in range(start, end):
            to_delete.add(i)
    result = [line for i, line in enumerate(lines) if i not in to_delete]
    return "".join(result)


def _insert_line(source: str, position: int, text: str) -> str:
    """Insert ``text`` at line ``position`` (0-indexed). Adds a newline if needed."""
    lines = source.splitlines(keepends=True)
    if not text.endswith("\n"):
        text += "\n"
    lines.insert(position, text)
    return "".join(lines)


def _replace_lines(source: str, start: int, end: int, text: str) -> str:
    """Replace lines [start, end) with ``text``."""
    lines = source.splitlines(keepends=True)
    if not text.endswith("\n"):
        text += "\n"
    before = lines[:start]
    after = lines[end:]
    return "".join(before) + text + "".join(after)


# ── code-patch primitives ────────────────────────────────────────────────


def add_node(source: str, class_name: str, node_state: dict[str, Any]) -> str:
    """Add a ``graph.add(Node(...))`` statement in build(), just before it returns."""
    node = Node.from_state(node_state)
    source = _ensure_imports(source, {"Graph": _GRAPH_IMPORT, "Node": _GRAPH_IMPORT})
    source = _ensure_graph_var(source, class_name)
    gv = _graph_var_name(source, class_name)
    # Appended just before build() returns, in the order patches are made (where
    # the new node sits in the graph is its edges' business, not its line's).
    insert_pos = _find_return_graph(source, class_name)
    indent = _indent_at(source, insert_pos)
    rendered = _render_node_add(node, graph_var=gv, indent=indent)
    return _insert_line(source, insert_pos, rendered)


def remove_node(source: str, class_name: str, node_id: str,
                *, package: str = "") -> str:
    """Remove the ``graph.add(Node(node_id, ...))`` and every ``graph.connect``
    naming it.  Falls back to imperative removal for dynamic patterns.

    Uses imperative removal if either the node or some of its edges are
    created dynamically (via loops or helper functions).
    """
    try:
        node_range = _find_node_stmt(source, class_name, node_id,
                                     literal_only=True)
    except AnchorError:
        return _imperative_remove_node(source, class_name, node_id)
    connect_ranges = _find_connect_stmts(source, class_name, node_id)
    st = _built_state(source, class_name, package=package)
    g = Graph.from_state(st["graph"])
    literal_edges = set()
    for start, _end in connect_ranges:
        result = None
        for scope in _build_scopes(source, class_name):
            for stmt in ast.walk(scope):
                res = _is_graph_connect(stmt)
                if res and stmt.lineno - 1 == start:
                    result = res
                    break
            if result:
                break
        if result:
            literal_edges.add(result)
    for e in g.edges:
        if e.source == node_id or e.target == node_id:
            key = (e.source, e.target, e.condition)
            if key not in literal_edges:
                return _imperative_remove_node(source, class_name, node_id)
    all_ranges = sorted([node_range] + connect_ranges, key=lambda r: r[0])
    trimmed = _delete_lines(source, all_ranges)
    # Proved by loading, as for an edge: a later statement may name the node (a
    # patch that re-added it), and then deleting lines is not removing the node.
    try:
        after = _built_state(trimmed, class_name, package=package)
    except Exception:  # noqa: BLE001
        return _imperative_remove_node(source, class_name, node_id)
    after_graph = after.get("graph") or {}
    if node_id in (after_graph.get("nodes") or {}) or any(
            node_id in (e.get("source"), e.get("target")) for e in after_graph.get("edges") or ()):
        return _imperative_remove_node(source, class_name, node_id)
    others_before = {(e.source, e.target, e.condition or None) for e in g.edges
                     if node_id not in (e.source, e.target)}
    others_after = {(e.get("source"), e.get("target"), e.get("condition") or None)
                    for e in after_graph.get("edges") or ()}
    if others_before != others_after:
        return _imperative_remove_node(source, class_name, node_id)
    return trimmed


def connect(source: str, class_name: str, src: str, dst: str,
            condition: str | None = None) -> str:
    """Add a ``graph.connect(src, dst, condition=...)`` statement."""
    from refactory_dsh.nn.graph import Edge
    edge = Edge(src, dst, condition)
    gv = _graph_var_name(source, class_name)
    source = _ensure_graph_var(source, class_name)
    gv = _graph_var_name(source, class_name)
    # Appended in order, just before build() returns: patches apply in the order they
    # were made, and a new edge comes after the edges already there.
    insert_pos = _find_return_graph(source, class_name)
    indent = _indent_at(source, insert_pos)
    rendered = _render_connect(edge, graph_var=gv, indent=indent)
    return _insert_line(source, insert_pos, rendered)


def disconnect(source: str, class_name: str, src: str, dst: str,
               condition: str | None = None, *, package: str = "") -> str:
    """Remove the edge ``src -> dst`` (``condition``) from what build() makes.

    Deletes its last literal ``graph.connect`` statement when that alone removes the
    edge (checked by loading the result: the edge may also come from a helper or an
    earlier statement); otherwise appends an explicit removal before the return.
    """
    try:
        start, end = _find_specific_connect(source, class_name, src, dst, condition)
    except AnchorError:
        return _imperative_disconnect(source, class_name, src, dst, condition)
    trimmed = _delete_lines(source, [(start, end)])
    try:
        state = _built_state(trimmed, class_name, package=package)
    except Exception:  # noqa: BLE001 - not provable this way; say it explicitly
        return _imperative_disconnect(source, class_name, src, dst, condition)
    still = any(e.get("source") == src and e.get("target") == dst
                and (e.get("condition") or None) == (condition or None)
                for e in (state.get("graph") or {}).get("edges") or ())
    return (_imperative_disconnect(source, class_name, src, dst, condition)
            if still else trimmed)


def set_node_field(source: str, class_name: str, node_id: str,
                   field: str, value: Any) -> str:
    """Change or add a keyword argument in the ``Node(node_id, ...)`` call.

    Falls back to inserting ``graph.nodes[id].field = value`` before return
    when the node's literal statement cannot be found.
    """
    try:
        _start, _end, existing_kw = _find_node_kwarg(source, class_name, node_id, field)
    except AnchorError:
        existing_kw = None
        _start = _end = None

    if existing_kw is not None:
        kw_start_line = existing_kw.lineno - 1
        kw_start_col = existing_kw.col_offset
        kw_end_line = (existing_kw.value.end_lineno or existing_kw.value.lineno) - 1
        kw_end_col = existing_kw.value.end_col_offset or 0

        all_lines = source.splitlines(keepends=True)
        kw_start_abs = sum(len(all_lines[i]) for i in range(kw_start_line)) + kw_start_col
        kw_end_abs = sum(len(all_lines[i]) for i in range(kw_end_line)) + kw_end_col

        new_kw = f"{field}={_render_value(value)}"
        return source[:kw_start_abs] + new_kw + source[kw_end_abs:]

    if _start is not None:
        method, _cls = _find_build_body(source, class_name)
        for stmt in ast.walk(method):
            result = _is_graph_add(stmt)
            if result is not None:
                call, found_id = result
                if found_id == node_id:
                    return _insert_kwarg_into_call(source, call, field, value)

    gv = _graph_var_name(source, class_name)
    insert_pos = _find_return_graph(source, class_name)
    indent = _indent_at(source, insert_pos)
    line = f"{indent}{gv}.nodes[{node_id!r}].{field} = {_render_value(value)}\n"
    return _insert_line(source, insert_pos, line)


def _insert_kwarg_into_call(
    source: str, call: ast.Call, field: str, value: Any,
) -> str:
    """Insert ``field=value`` as a new keyword argument at the end of a call."""
    end_line = (call.end_lineno or call.lineno) - 1
    end_col = (call.end_col_offset or 0) - 1  # before closing paren
    all_lines = source.splitlines(keepends=True)
    abs_pos = sum(len(all_lines[i]) for i in range(end_line)) + end_col
    last_arg = call.keywords[-1] if call.keywords else (call.args[-1] if call.args else None)
    if last_arg is not None:
        la_end_line = (last_arg.end_lineno or last_arg.lineno) - 1
        la_end_col = last_arg.end_col_offset or 0
        insert_abs = sum(len(all_lines[i]) for i in range(la_end_line)) + la_end_col
        indent = " " * (call.col_offset + 4)
        snippet = f",\n{indent}{field}={_render_value(value)}"
        return source[:insert_abs] + snippet + source[insert_abs:]
    snippet = f"{field}={_render_value(value)}"
    return source[:abs_pos] + snippet + source[abs_pos:]


def add_knob(source: str, class_name: str, knob_name: str,
             knob: Knob) -> str:
    """Add a knob entry to ``declare()``'s return dict."""
    from refactory_dsh.render_mode import add_knob_to_declare
    source = _ensure_imports(source, {"Knob": _KNOB_IMPORT})
    return add_knob_to_declare(source, class_name, knob_name, knob)


def _offset(source: str, lineno: int, col_bytes: int) -> int:
    """The character offset of an AST position (1-based line, UTF-8 byte column)."""
    lines = source.splitlines(keepends=True)
    return (sum(len(lines[i]) for i in range(lineno - 1))
            + len(lines[lineno - 1].encode()[:col_bytes].decode()))


def _ordered_layers(node: ast.expr) -> list[ast.Dict]:
    """Every dict literal that feeds declare()'s returned dict, in source order (a later
    key wins): the dict itself, dicts merged into it with ``**{...}``, and the dict an
    earlier patch's filter wraps (``{k: v for k, v in ({...}).items() if ...}``), never
    a dict passed as an argument to a call (a ``Knob(...)``'s own fields)."""
    found: list[ast.Dict] = []

    def visit(n: ast.AST) -> None:
        if isinstance(n, ast.Call):
            for sub in (n.func, *n.args):  # the receiver of ``(...).items()`` only
                if isinstance(n.func, ast.Attribute) and sub is n.func:
                    visit(n.func.value)
            return
        if isinstance(n, ast.Dict):
            found.append(n)
            for key, value in zip(n.keys, n.values):
                if key is None:
                    visit(value)
            return
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(node)
    return sorted(found, key=lambda d: (d.lineno, d.col_offset))


def _entry_name(tree: ast.Module, key: ast.expr | None) -> str | None:
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return key.value
    if isinstance(key, ast.Name):
        return _resolve_constant(tree, key)
    return None


def _cut_entry(source: str, tree: ast.Module, ret: ast.Dict, knob_name: str) -> str | None:
    """``source`` with the entry ``knob_name: ...`` of the dict literal ``ret`` cut by its
    exact span (its comma with it); ``None`` when ``ret`` has no such entry."""
    def start_of(i: int) -> int:
        key = ret.keys[i]
        if key is not None:
            return _offset(source, key.lineno, key.col_offset)
        # A ``**expr`` entry: its two stars come before, with any parentheses the
        # expression is written in (``**(expr)``) between them.
        at = _offset(source, ret.values[i].lineno, ret.values[i].col_offset)
        while at > 0 and (source[at - 1].isspace() or source[at - 1] == "("):
            at -= 1
        return at - 2 if source[at - 2:at] == "**" else at

    def end_of(i: int) -> int:
        # The entry's end, with the closing parentheses its value is written in.
        from refactory_dsh.render_mode import value_end

        return value_end(source, ret.values[i])

    for i, key in enumerate(ret.keys):
        if _entry_name(tree, key) != knob_name:
            continue
        if i + 1 < len(ret.keys):
            cut = (start_of(i), start_of(i + 1))
        elif i > 0:
            cut = (end_of(i - 1), end_of(i))
        else:
            cut = (start_of(i), end_of(i))
        text = source[:cut[0]] + source[cut[1]:]
        if len(ret.keys) == 1:
            # The dict is now empty: drop a trailing comma left inside the braces.
            close = _offset(source, ret.end_lineno or ret.lineno, ret.end_col_offset or 0)
            close -= cut[1] - cut[0]
            opening = _offset(source, ret.lineno, ret.col_offset)
            inner = text[opening + 1:close - 1]
            if inner.strip() in ("", ","):
                text = text[:opening] + "{}" + text[close:]
        return text
    return None


def _remove_dict_entry(source: str, class_name: str, knob_name: str) -> str | None:
    """``source`` with every literal entry ``knob_name: ...`` cut from declare()'s dict,
    including dicts merged into it with ``**{...}`` (an earlier patch writes those), by
    exact spans, whatever the layout; ``None`` when the knob is no literal entry there."""
    changed = False
    while True:
        tree = parse_source(source)
        try:
            method, _cls = _find_declare_body(source, class_name)
        except AnchorError:
            return None
        ret = _find_return_dict_node(method)
        if isinstance(ret, ast.Name):
            ret = _resolve_local_to_dict(method, ret, tree)
        if not isinstance(ret, ast.Dict):
            return source if changed else None
        for layer in _ordered_layers(ret):
            cut = _cut_entry(source, tree, layer, knob_name)
            if cut is not None:
                source, changed = cut, True
                break
        else:
            return source if changed else None


def remove_knob(source: str, class_name: str, knob_name: str, *,
                package: str | None = None) -> str:
    """Remove a knob entry from ``declare()``'s return dict.

    Falls back to inserting ``knobs.pop("name", None)`` before the return
    when the knob is declared dynamically (e.g. in a loop). With ``package`` given, a
    knob a parent class declares as well (the class's own entry overrode it) is
    filtered out of the returned dict too, so the knob is gone, not the parent's
    version of it put back.
    """
    spanned = _remove_dict_entry(source, class_name, knob_name)
    if spanned is not None:
        if package is not None and knob_name in _declared_knobs(spanned, class_name, package):
            from refactory_dsh.render_mode import remove_knob_around_return

            filtered = remove_knob_around_return(spanned, class_name, knob_name)
            if filtered is None:
                raise AnchorError(f"knob {knob_name!r} not removable from "
                                  f"{class_name}.declare(): a parent class declares it too")
            return filtered
        return spanned
    method, _cls = _find_declare_body(source, class_name)
    ret_dict = _find_return_dict_node(method)
    if isinstance(ret_dict, ast.Name):
        from refactory_dsh.render_mode import drop_knob_stmts

        # The knob's own assignment goes; the ``pop`` stays for a knob a parent class
        # declares. (A later add of the same knob drops the ``pop`` again.)
        source = drop_knob_stmts(source, class_name, knob_name)
        method, _cls = _find_declare_body(source, class_name)
        for stmt in ast.walk(method):
            if isinstance(stmt, ast.Return):
                insert_pos = stmt.lineno - 1
                indent = _indent_at(source, insert_pos)
                line = f"{indent}{ret_dict.id}.pop({knob_name!r}, None)\n"
                return _insert_line(source, insert_pos, line)
    from refactory_dsh.render_mode import remove_knob_around_return

    filtered = remove_knob_around_return(source, class_name, knob_name)
    if filtered is not None:
        return filtered
    raise AnchorError(
        f"knob {knob_name!r} not removable from {class_name}.declare()"
    )


def _declared_knobs(source: str, class_name: str, package: str) -> dict[str, Knob]:
    """What ``class_name.declare()`` returns, run from ``source``; ``E-load`` when that code
    does not load (never read as "no such knob")."""
    try:
        mode_obj, _st = load_mode_from_source(source, class_name, package=package)
    except Exception as exc:  # noqa: BLE001 - the code does not load
        raise AnchorError(f"the code does not load: {exc}", code="E-load") from exc
    return dict(type(mode_obj).declare())


def set_knob_default(source: str, class_name: str, knob_name: str,
                     value: Any, *, package: str = "") -> str:
    """Change a knob's default value in ``declare()``.

    Falls back to inserting ``knobs[name] = Knob(new_default, ...)`` for
    modes whose declare() builds knobs dynamically.
    """
    method, _cls = _find_declare_body(source, class_name)
    tree = parse_source(source)
    ret_dict = _find_return_dict_node(method)

    if isinstance(ret_dict, ast.Dict):
        # The entry Python keeps is the last one in evaluation order, a ``**{...}``
        # merge's entries in their place: that one is patched, never a new duplicate.
        winner = None
        for layer in _ordered_layers(ret_dict):
            for key_node, value_node in zip(layer.keys, layer.values):
                if _entry_name(tree, key_node) == knob_name:
                    winner = value_node if _later(value_node, winner) else winner
        if winner is not None:
            return _patch_knob_default(source, tree, winner, knob_name, class_name, value)

    if isinstance(ret_dict, ast.Name):
        resolved_dict = _resolve_local_to_dict(method, ret_dict, tree)
        if resolved_dict is not None and isinstance(resolved_dict, ast.Dict):
            for key_node, value_node in zip(resolved_dict.keys, resolved_dict.values):
                resolved = None
                if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                    resolved = key_node.value
                elif isinstance(key_node, ast.Name):
                    resolved = _resolve_constant(tree, key_node)
                if resolved != knob_name:
                    continue
                return _patch_knob_default(source, tree, value_node, knob_name,
                                           class_name, value)
        for stmt in method.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Subscript)):
                sub = stmt.targets[0]
                if (isinstance(sub.value, ast.Name) and sub.value.id == ret_dict.id
                        and isinstance(sub.slice, ast.Constant)
                        and sub.slice.value == knob_name):
                    return _patch_knob_default(source, tree, stmt.value, knob_name,
                                               class_name, value)
        knobs = _declared_knobs(source, class_name, package)
        if knob_name in knobs:
            new_knob = Knob.from_spec({**knobs[knob_name].spec(), "default": value})
            return add_knob(source, class_name, knob_name, new_knob)

    knobs = _declared_knobs(source, class_name, package)
    if knob_name in knobs:
        new_knob = Knob.from_spec({**knobs[knob_name].spec(), "default": value})
        return add_knob(source, class_name, knob_name, new_knob)

    raise AnchorError(
        f"knob {knob_name!r} not anchorable in {class_name}.declare()"
    )


def _later(node: ast.expr, other: ast.expr | None) -> bool:
    """Whether ``node`` comes after ``other`` in the source (a later dict entry wins)."""
    if other is None:
        return True
    return (node.lineno, node.col_offset) > (other.lineno, other.col_offset)


def _patch_knob_default(
    source: str, tree: ast.Module, value_node: ast.expr,
    knob_name: str, class_name: str, value: Any,
) -> str:
    """Patch the default argument of a Knob(...) call found at *value_node*.

    If *value_node* is a helper call (e.g. ``_target_knob()``), follows it to
    the ``Knob(...)`` literal inside the helper.
    """
    knob_call = _locate_knob_call(value_node, tree, knob_name, class_name)
    if not knob_call.args:
        raise AnchorError(f"Knob({knob_name!r}) has no positional default argument")
    default_arg = knob_call.args[0]
    return _replace_ast_span(source, default_arg, _render_value(value))


def _locate_knob_call(
    value_node: ast.expr, tree: ast.Module,
    knob_name: str, class_name: str,
) -> ast.Call:
    """Return the ``Knob(...)`` AST call for a dict entry's value.

    Handles three patterns:
    1. Direct ``Knob(...)`` literal.
    2. ``nn.Knob(...)`` attribute-access literal.
    3. Helper call like ``_target_knob()`` whose body returns ``Knob(...)``.
    """
    if not isinstance(value_node, ast.Call):
        raise AnchorError(
            f"knob {knob_name!r} in {class_name}.declare() is not a Knob(...) call; "
            "its default cannot be anchored statically"
        )
    func = value_node.func
    is_knob = ((isinstance(func, ast.Name) and func.id == "Knob") or
               (isinstance(func, ast.Attribute) and func.attr == "Knob"))
    if is_knob:
        return value_node
    resolved = _resolve_helper_to_knob(value_node, tree)
    if resolved is not None:
        return resolved
    raise AnchorError(
        f"knob {knob_name!r} in {class_name}.declare() is not a Knob(...) "
        "literal; its default cannot be anchored statically"
    )


def _replace_ast_span(source: str, node: ast.AST, replacement: str) -> str:
    """Replace the source span of *node* with *replacement*."""
    start_line = node.lineno - 1
    start_col = node.col_offset
    end_line = (node.end_lineno or node.lineno) - 1
    end_col = node.end_col_offset or 0
    all_lines = source.splitlines(keepends=True)
    abs_start = sum(len(all_lines[i]) for i in range(start_line)) + start_col
    abs_end = sum(len(all_lines[i]) for i in range(end_line)) + end_col
    return source[:abs_start] + replacement + source[abs_end:]


def _collect_known_knob_names(
    ret_dict: ast.Dict, tree: ast.Module,
) -> list[str]:
    """Collect resolved knob names from a dict literal's keys."""
    known: list[str] = []
    for k in ret_dict.keys:
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            known.append(k.value)
        elif isinstance(k, ast.Name):
            resolved = _resolve_constant(tree, k)
            if resolved:
                known.append(resolved)
    return known


# ── source loader ────────────────────────────────────────────────────────

_LOADER_COUNTER = 0

source_file_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "source_file_ctx", default="")


@functools.lru_cache(maxsize=256)
def _compiled(source: str, filename: str) -> types.CodeType:
    """``source`` compiled as its own file would be: never with this module's
    ``from __future__`` flags (lazy annotations would hide a missing name). Kept per
    (text, file name), as the same code is loaded again while an edit is planned."""
    # From the kept parse (`render_mode.parse_source`): the text is parsed once, here
    # and for the patch that made it. Compiling reads the tree and never changes it.
    return compile(parse_source(source), filename, "exec", dont_inherit=True)


_BUILT: "dict[tuple, tuple[bytes, tuple]]" = {}
_BUILT_MAX = 512


#: The files a harness opened while it was being built (Python's ``open`` audit event),
#: collected only inside `_built_state`.
_OPENED: "contextvars.ContextVar[list[str] | None]" = contextvars.ContextVar(
    "_code_edits_opened", default=None)
_AUDIT_HOOKED = False


def _note_open(event: str, args: tuple) -> None:
    # A file it read, or a folder it listed (``os.listdir``/``os.scandir``/``glob``):
    # either changes what the build makes once it changes (a folder's modification time
    # moves when an entry is added or removed).
    if event in ("open", "os.listdir", "os.scandir"):
        opened = _OPENED.get()
        if opened is not None and args and isinstance(args[0], (str, bytes, os.PathLike)):
            opened.append(os.fsdecode(args[0]))


def _stat(paths: "Sequence[str]") -> tuple:
    import os

    out = []
    for path in paths:
        try:
            info = os.stat(path)
            out.append((path, info.st_size, info.st_mtime_ns))
        except OSError:
            out.append((path, None, None))
    return tuple(out)


class StateNotFromCode(RuntimeError):
    """A candidate about to run holds a state its own code does not build. Every state
    a run uses is compiled from code; one that is not was edited as data somewhere, and
    its results would not be the harness's. A bug, never a refusal."""


def require_state_from_code(candidate: Any) -> None:
    """Raise `StateNotFromCode` unless ``candidate.state`` is what ``candidate.source``
    builds, with the candidate's launch values (``run_inputs``): the same graph and the
    same knob values (`optim.types.candidate_id`, which leaves declared defaults out).
    The build is kept per source text (`_built_state`), so a check after the edit that
    made the candidate costs a lookup, not a load."""
    from refactory_dsh.optim.types import candidate_id

    if not getattr(candidate, "source", ""):
        raise StateNotFromCode(
            f"candidate {getattr(candidate, 'id', '?')} carries no source code, so its state "
            "is not known to come from code; it is never run")
    try:
        built = _built_state(candidate.source, candidate.class_name,
                             package=candidate.package,
                             source_file=getattr(candidate, "source_file", "") or "",
                             knob_values=dict(candidate.run_inputs or {}) or None)
    except Exception as exc:  # noqa: BLE001 - code that does not load built nothing
        raise StateNotFromCode(
            f"candidate {candidate.id}'s code does not load ({exc}); it is never run") from exc
    if candidate_id(built) != candidate_id(candidate.state):
        raise StateNotFromCode(
            f"candidate {candidate.id}'s state is not what its code builds (its code builds "
            f"{candidate_id(built)}); a state edited as data is never run")


def _built_state(source: str, class_name: str, *, package: str = "", source_file: str = "",
                 knob_values: dict[str, Any] | None = None) -> dict[str, Any]:
    """The state ``class_name`` builds from ``source`` (`load_mode_from_source`), kept per
    exact text, class, package, file and run values: planning an edit loads the same
    text again (its precheck, its plan, its final check). A fresh copy every time."""
    import pickle

    try:
        # The run values exactly as given (a tuple is no list, ``1`` no ``"1"``).
        values = pickle.dumps(knob_values or None, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # noqa: BLE001 - values that cannot be kept exactly: load afresh
        return load_mode_from_source(source, class_name, package=package,
                                     source_file=source_file, knob_values=knob_values)[1]
    global _AUDIT_HOOKED
    key = (source, class_name, package, source_file or source_file_ctx.get(""), values)
    if key in _BUILT:
        kept, files = _BUILT.pop(key)
        # Only while every file the build read is as it was (a mode that reads its own
        # prompts or programs as it loads builds something else once one changes).
        if _stat([path for path, _size, _mtime in files]) == files:
            _BUILT[key] = (kept, files)
            return pickle.loads(kept)
    if not _AUDIT_HOOKED:
        sys.addaudithook(_note_open)
        _AUDIT_HOOKED = True
    opened: list[str] = []
    token = _OPENED.set(opened)
    try:
        _m, state = load_mode_from_source(source, class_name, package=package,
                                          source_file=source_file, knob_values=knob_values)
    finally:
        _OPENED.reset(token)
    while len(_BUILT) >= _BUILT_MAX:
        _BUILT.pop(next(iter(_BUILT)))
    # Kept as bytes: a later hit gets its own copy, and this caller keeps the original.
    _BUILT[key] = (pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL),
                   _stat(sorted(set(opened))))
    return state


def load_mode_from_source(
    source: str, class_name: str, *, package: str = "",
    source_file: str = "",
    knob_values: dict[str, Any] | None = None,
) -> tuple[Mode, dict[str, Any]]:
    """Load a Mode class from source, return ``(instance, state_dict)``.

    *package* is the dotted package the source belongs to (e.g.
    ``"refactory_packages.banking77"``), so relative imports resolve.
    *source_file* is the real path to the source file, so ``Path(__file__)``
    inside the loaded module resolves sibling files (programs/, prompts/).
    When omitted the package directory is used if the package is importable.
    """
    global _LOADER_COUNTER
    _LOADER_COUNTER += 1
    module_name = f"_code_edits_loader_{_LOADER_COUNTER}"
    full_name = f"{package}.{module_name}" if package else module_name

    file_path = source_file or source_file_ctx.get("")
    if not file_path and package:
        import importlib, os
        try:
            pkg_mod = importlib.import_module(package)
        except ImportError:
            pkg_mod = None
        if pkg_mod is not None and hasattr(pkg_mod, "__path__"):
            pkg_dirs = list(pkg_mod.__path__)
            if pkg_dirs:
                file_path = os.path.join(pkg_dirs[0], f"{module_name}.py")

    mod = types.ModuleType(full_name)
    mod.__file__ = file_path or f"<code_edits:{module_name}>"
    mod.__package__ = package
    mod.__loader__ = None
    if package:
        mod.__path__ = []

    from refactory_dsh.task import TASKS as _task_registry
    saved_tasks = dict(_task_registry)

    sys.modules[full_name] = mod
    try:
        # ``dont_inherit``: compiled as its own file would be, never with this
        # module's ``from __future__`` flags (lazy annotations would hide a missing name).
        # Compiled under a stable name (the module's own name is new on every load).
        stable = source_file or source_file_ctx.get("")
        code = _compiled(source, stable or f"<code edit: {package}.{class_name}>")
        exec(code, mod.__dict__)  # noqa: S102
        cls = getattr(mod, class_name, None)
        if cls is None:
            raise ValueError(f"class {class_name!r} not found in loaded source")
        if not (isinstance(cls, type) and issubclass(cls, Mode)):
            raise ValueError(f"{class_name!r} is not a Mode subclass")
        if knob_values:
            try:
                instance = cls(knobs=knob_values)
            except TypeError:
                instance = cls()
                instance._apply_knob_values(knob_values)
        else:
            instance = cls()
        return instance, instance.state_dict()
    finally:
        sys.modules.pop(full_name, None)
        _task_registry.clear()
        _task_registry.update(saved_tasks)


# ── apply_code_op ────────────────────────────────────────────────────────

#: Results of example edits a proposal request shows, kept per (code text, edit,
#: settings): a run renders several requests for the same candidate, each trying the
#: same examples on the same code. Request rendering only; an attempt always applies its
#: edit afresh (`apply_code_op`).
_EXAMPLE_RESULTS: "dict[tuple, Any]" = {}
_EXAMPLE_RESULTS_MAX = 4096


def _example_key(*parts: Any) -> tuple:
    """The parts exactly (a tuple is no list, ``1`` no ``"1"``): pickled, or their JSON
    text when they cannot be."""
    import pickle

    out = []
    for p in parts:
        if isinstance(p, str):
            out.append(p)
            continue
        try:
            out.append(pickle.dumps(p, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception:  # noqa: BLE001 - not picklable: its JSON text, type-tagged
            out.append((type(p).__name__, _json.dumps(p, sort_keys=True, default=repr)))
    return tuple(out)


def _remember(key: tuple, compute: Any) -> Any:
    import copy

    if key in _EXAMPLE_RESULTS:
        value = _EXAMPLE_RESULTS.pop(key)
    else:
        value = compute()
        while len(_EXAMPLE_RESULTS) >= _EXAMPLE_RESULTS_MAX:
            _EXAMPLE_RESULTS.pop(next(iter(_EXAMPLE_RESULTS)))
    _EXAMPLE_RESULTS[key] = value
    return copy.deepcopy(value)


def example_apply(source: str, class_name: str, op: dict[str, Any], *, package: str = "",
                  frozen: Sequence[str] = (),
                  knob_values: dict[str, Any] | None = None) -> "CodeEdit | Refusal":
    """`apply_code_op` for an example a request shows: the same result, kept per code
    text and edit (an edited file is a new text, so never served stale)."""
    key = _example_key("apply", source, class_name, op, package, list(frozen),
                       knob_values or {})
    return _remember(key, lambda: apply_code_op(source, class_name, op, package=package,
                                                frozen=tuple(frozen),
                                                knob_values=knob_values))


def example_precheck(source: str, class_name: str, package: str, edit: dict[str, Any],
                     state: Mapping[str, Any],
                     knob_values: dict[str, Any] | None = None) -> str | None:
    """The operator's precheck of an example, planned on ``source`` (`simulate_with_code`)
    under the run's launch values, kept per code text, edit and values. ``state`` is what
    that code builds with them."""
    from refactory_dsh.nn import edits as nn_edits

    def compute() -> str | None:
        try:
            with simulate_with_code(source, class_name, package=package,
                                    knob_values=knob_values):
                return nn_edits.precheck(edit, dict(state))
        except ValueError as exc:  # a plan the code cannot take is not an example
            return str(exc) or type(exc).__name__

    return _remember(_example_key("precheck", source, class_name, package, edit,
                                  knob_values or {}), compute)


def clear_example_results() -> None:
    """Forget every kept example result and built state (tests that swap an operator or
    a module out use this)."""
    _EXAMPLE_RESULTS.clear()
    _BUILT.clear()


#: The run's launch values (``Mode(knobs=...)``) an edit is applied under, with the code
#: it starts from: every state built while the edit is planned, applied and checked is
#: built with the launch values that still apply to that code (`_launch_values`).
_LAUNCH: "contextvars.ContextVar[tuple[str, dict[str, Any]] | None]" = \
    contextvars.ContextVar("_code_edits_launch", default=None)


def _launch_values(source: str, class_name: str, package: str) -> dict[str, Any] | None:
    """The launch values that apply to ``source``, the code an edit has patched so far:
    each one whose knob ``source`` still declares with the spec (default included) the
    edit's starting code declared. A knob the patch removed or whose default it changed
    is the edit's, and its launch value no longer applies; the patch was planned on the
    state built with it, so it builds on that value."""
    launch = _LAUNCH.get()
    if not launch or not launch[1]:
        return None
    origin, values = launch
    before = _built_state(origin, class_name, package=package).get("knobs") or {}
    after = before if source == origin else (
        _built_state(source, class_name, package=package).get("knobs") or {})
    kept = {name: value for name, value in values.items()
            if name in after and (after[name] or {}).get("spec") == (before.get(name) or {}).get("spec")}
    return kept or None


def apply_code_op(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
    knob_values: dict[str, Any] | None = None,
) -> CodeEdit | Refusal:
    """Apply an edit operation as a code patch, load the result, and validate (see
    `_apply_code_op`). With launch values (``knob_values``) every state the edit is
    planned and checked on is built with them, as the candidate's own state was; the
    result says which still apply (`CodeEdit.run_inputs`, `_launch_values`)."""
    token = _LAUNCH.set((source, dict(knob_values or {})))
    try:
        return _apply_code_op(source, class_name, op, protected=protected, frozen=frozen,
                              graders=graders, package=package, knob_values=knob_values)
    finally:
        _LAUNCH.reset(token)


def _apply_code_op(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
    knob_values: dict[str, Any] | None = None,
) -> CodeEdit | Refusal:
    """Apply an edit operation as a code patch, load the result, and validate.

    ``set_knob`` patches the source surgically (anchored rewrite).
    Structural ops (insert, remove, parallelize, ...) expand into a plan
    of primitive edits, then each primitive is applied as a minimal AST
    edit to the source: ``add_node`` inserts a ``graph.add(Node(...))``
    statement, ``connect`` inserts ``graph.connect(...)``, etc.  The
    author's code outside the touched statements stays byte-identical.
    """
    from refactory_dsh.nn import edits as nn_edits

    op_name = op.get("op")
    msg = nn_edits.unknown(op_name)
    if msg:
        return Refusal("E-op", msg)

    if op_name == "set_knob":
        return _apply_set_knob(source, class_name, op, protected=protected,
                               frozen=frozen, graders=graders, package=package,
                               knob_values=knob_values)

    if op_name == "remove_knob":
        return _apply_remove_knob(source, class_name, op, protected=protected,
                                  frozen=frozen, graders=graders, package=package,
                                  knob_values=knob_values)

    spec = nn_edits._specs().get(op_name)
    if spec is not None and not spec.macro:
        return _apply_bare_primitive(source, class_name, op, protected=protected,
                                     frozen=frozen, graders=graders, package=package,
                                     knob_values=knob_values)

    return _apply_structural(source, class_name, op, protected=protected,
                             frozen=frozen, graders=graders, package=package,
                             knob_values=knob_values)


_AUTO_SYSTEM_PROMPT_SUFFIX = "__system_prompt"


def _apply_set_knob(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
    knob_values: dict[str, Any] | None = None,
) -> CodeEdit | Refusal:
    """Apply ``set_knob`` as ``set_knob_default`` in declare()."""
    name = op.get("name")
    if not isinstance(name, str):
        return Refusal("E-knob", "set_knob needs a 'name'")

    if name in set(frozen):
        return Refusal("E-frozen", f"knob {name!r} is frozen for this run")

    if "value" not in op:
        return Refusal("E-knob", "set_knob needs a 'value'")
    # The same rules the knob and its readers set as on any route: declared, not
    # frozen, read by a node, within bounds, keeping its prompt's template slots
    # (``E-knob``), asked of what the code builds now, before any patch.
    from refactory_dsh.nn.edits import EditError, checked_knob_value

    try:
        current = _built_state(source, class_name, package=package,
                                               knob_values=knob_values)
    except Exception as exc:  # noqa: BLE001 - the parent's code does not load
        return Refusal("E-load", f"cannot load source: {exc}")
    try:
        value = checked_knob_value(current, {**op, "name": name})
    except EditError as exc:
        return Refusal(exc.code or "E-knob", str(exc))

    try:
        source = _ensure_declare_override(source, class_name)
        new_source = set_knob_default(source, class_name, name, value,
                                      package=package)
    except AnchorError:
        if name.endswith(_AUTO_SYSTEM_PROMPT_SUFFIX):
            mode_obj, _ = load_mode_from_source(source, class_name,
                                                package=package)
            if name in type(mode_obj).declare():
                return Refusal("E-code-anchor",
                               f"knob {name!r} declared via helper; not anchorable")
            new_source = _promote_auto_knob(source, class_name, name, value)
        else:
            return Refusal("E-code-anchor",
                           f"knob {name!r} not found in {class_name}.declare()")

    result = _load_and_check(new_source, class_name, source,
                             protected=protected, frozen=frozen, graders=graders,
                             package=package, knob_values=knob_values)
    if isinstance(result, Refusal):
        return result
    return result


def _apply_remove_knob(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
    knob_values: dict[str, Any] | None = None,
) -> CodeEdit | Refusal:
    """Apply ``remove_knob`` as source-level removal from declare()."""
    name = op.get("name")
    if not isinstance(name, str):
        return Refusal("E-knob", "remove_knob needs a 'name'")
    if name in set(frozen):
        return Refusal("E-frozen", f"knob {name!r} is frozen for this run")
    try:
        source = _ensure_declare_override(source, class_name)
        new_source = remove_knob(source, class_name, name, package=package)
    except AnchorError as exc:
        if exc.code == "E-load":
            return Refusal("E-load", str(exc))
        return Refusal("E-code-anchor",
                       f"knob {name!r} not removable from {class_name}.declare()")
    return _load_and_check(new_source, class_name, source,
                           protected=protected, frozen=frozen, graders=graders,
                           package=package, knob_values=knob_values)


def _apply_bare_primitive(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
    knob_values: dict[str, Any] | None = None,
) -> CodeEdit | Refusal:
    """Apply a bare primitive (add_node, remove_node, add_edge, etc.) via code."""
    try:
        current_state = _reload(source, class_name, package)
    except AnchorError as exc:
        return Refusal("E-load", f"cannot load source: {exc}")
    try:
        new_source = _apply_code_primitive(
            source, class_name, op, current_state, package=package)
    except (AnchorError, ValueError) as exc:  # any other exception is a bug, and raises
        return Refusal(getattr(exc, "code", None) or "E-code-anchor", str(exc))
    return _load_and_check(new_source, class_name, source,
                           protected=protected, frozen=frozen, graders=graders,
                           package=package, knob_values=knob_values)


def _state_cache_key(state: Mapping[str, Any]) -> str:
    """Content-based key for matching a state to its source snapshot."""
    kv = {}
    for k, entry in (state.get("knobs") or {}).items():
        kv[k] = entry.get("value")
    return _json.dumps({"g": state.get("graph"), "k": kv},
                       sort_keys=True, default=str)


@contextlib.contextmanager
def simulate_with_code(source: str, class_name: str, *, package: str = "",
                       knob_values: dict[str, Any] | None = None):
    """While open, an operator's planning (``core_ops._simulate``: the precheck and expand
    of a structural op) runs each primitive as a patch of ``source`` and reads back what
    the patched code builds, never by editing graph data. Yields the list whose last
    item is the latest patched source. Without code (``source`` empty) planning is
    refused (``E-code-source``) rather than done on the graph."""
    from refactory_dsh.nn.core_ops.build import _simulate_override

    if not source:
        def refuse(state: Mapping[str, Any], steps: Sequence[dict]) -> dict[str, Any]:
            raise AnchorError("no code to plan this edit on", code="E-code-source")
        token = _simulate_override.set(refuse)
        try:
            yield [""]
        finally:
            _simulate_override.reset(token)
        return
    launch = _LAUNCH.set((source, dict(knob_values or {})))
    try:
        start_state = _reload(source, class_name, package)
    except AnchorError:
        start_state = None  # the candidate's code does not load: every plan is refused
    cache: dict[str, str] = {}
    if start_state is not None:
        cache[_state_cache_key(start_state)] = source
    latest = [source]

    def code_sim(state: Mapping[str, Any], steps: Sequence[dict]) -> dict[str, Any]:
        src = cache.get(_state_cache_key(state))
        if src is None:
            # Planning reached a state no code here builds: refused, never planned by
            # patching some other code as if it built that state.
            raise AnchorError("the operator planned on a state the candidate's code "
                              "does not build", code="E-code-source")
        current = dict(state)
        stale = False
        for step in steps:
            if stale and step.get("op") in _READS_STATE:
                current, stale = _reload(src, class_name, package), False
            src = _apply_code_primitive(src, class_name, step, current, package=package)
            stale = True
        if stale:
            current = _reload(src, class_name, package)
        cache[_state_cache_key(current)] = src
        latest[0] = src
        return current

    token = _simulate_override.set(code_sim)
    try:
        yield latest
    finally:
        _simulate_override.reset(token)
        _LAUNCH.reset(launch)


def _apply_structural(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
    knob_values: dict[str, Any] | None = None,
) -> CodeEdit | Refusal:
    """Apply a structural op as minimal AST edits to the source.

    Planning and application are unified: the expand function's internal
    ``_simulate`` calls are routed through code-patch primitives and
    ``load_mode_from_source``, so intermediate state comes from the patched
    source, not from ``nn_edits.apply``.

    No ``nn_edits.apply``, ``render_build`` or ``render_declare`` anywhere
    in this path: the code IS the state.
    """
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops.build import _simulate_override

    try:
        orig_state = _reload(source, class_name, package)
    except AnchorError as exc:
        return Refusal("E-load", f"cannot load source: {exc}")

    op_name = op.get("op")
    spec = nn_edits._specs().get(op_name)
    if spec is None:
        return Refusal("E-op", nn_edits._unknown_message(op_name))

    if not spec.macro:
        return Refusal("E-op", f"{op_name!r} is a primitive, not a structural op")

    new_source = source
    try:
        new_source = _ensure_build_override(new_source, class_name)
    except AnchorError:
        pass
    try:
        new_source = _ensure_declare_override(new_source, class_name)
    except AnchorError:
        pass

    try:
        prepared_state = _reload(new_source, class_name, package)
    except AnchorError as exc:  # the override the patch added does not load
        return Refusal("E-load", f"cannot load source: {exc}")

    # Code-based simulator: each _simulate call applies primitives as
    # source patches and reloads, so expand plans from the actual code.
    source_cache: dict[str, str] = {}
    initial_key = _state_cache_key(prepared_state)
    source_cache[initial_key] = new_source
    final_source = [new_source]

    def _code_sim(state: Mapping[str, Any],
                  steps: Sequence[dict]) -> dict[str, Any]:
        key = _state_cache_key(state)
        src = source_cache.get(key)
        if src is None:
            # Planning reached a state no code here builds: refused, never planned by
            # patching the starting code as if it built that state.
            raise AnchorError("the operator planned on a state the candidate's code "
                              "does not build", code="E-code-source")
        current_state = dict(state)
        stale = False
        for step in steps:
            if stale and step.get("op") in _READS_STATE:
                current_state, stale = _reload(src, class_name, package), False
            src = _apply_code_primitive(
                src, class_name, step, current_state, package=package)
            stale = True
        if stale:
            current_state = _reload(src, class_name, package)
        source_cache[_state_cache_key(current_state)] = src
        final_source[0] = src
        return current_state

    token = _simulate_override.set(_code_sim)
    try:
        # Precheck with code simulator (save/restore source state).
        saved_cache = dict(source_cache)
        saved_final = final_source[0]
        try:
            reason = nn_edits.precheck(op, dict(prepared_state))
        except AnchorError:
            raise
        except ValueError as exc:  # a plan the code cannot take; any other error raises
            reason = str(exc)
        finally:
            source_cache.clear()
            source_cache.update(saved_cache)
            final_source[0] = saved_final
        if reason:
            return Refusal("E-precondition", reason)

        primitives = spec.expand(op, dict(prepared_state))
        # The code is the plan's primitives applied to the starting code, never the
        # last state the planner happened to simulate (it may probe alternatives).
        final_source[0] = new_source
        if primitives:
            _code_sim(prepared_state, primitives)
    except (AnchorError, ValueError) as exc:
        from refactory_dsh.nn.graph import GraphError
        if isinstance(exc, GraphError):
            try:
                err = nn_edits._unreadable_loops(prepared_state, exc)
            except GraphError:
                return Refusal("E-precondition", str(exc))
            return Refusal(err.code, str(err))
        return Refusal(getattr(exc, "code", "E-code-anchor"), str(exc))
    finally:
        _simulate_override.reset(token)

    new_source = final_source[0]

    result = _load_and_check(new_source, class_name, source,
                             protected=protected, frozen=frozen, graders=graders,
                             package=package, knob_values=knob_values)
    if isinstance(result, Refusal):
        return result

    from refactory_dsh.nn.core_ops import CORE_OPS, lost_inputs
    if op_name in CORE_OPS:
        lost = lost_inputs(orig_state, result.state)
        if lost:
            return Refusal("E-precondition", lost)

    return result


#: The primitives that read the graph the code builds before they patch it (a new
#: node's position and own knobs, a removed node's start and knobs, a frozen knob).
#: The others patch text alone, so the code is reloaded only before one of these and
#: at the end of a plan; the end state is always loaded and checked.
_READS_STATE = frozenset({"add_node", "remove_node", "set_knob"})


def _reload(source: str, class_name: str, package: str) -> dict[str, Any]:
    """What ``source`` builds under the launch values that still apply to it, or
    ``E-load`` when the patched code does not load."""
    try:
        return _built_state(source, class_name, package=package,
                            knob_values=_launch_values(source, class_name, package))
    except Exception as exc:  # noqa: BLE001 - the patched code does not load
        raise AnchorError(f"the patched code does not load: {exc}", code="E-load") from exc


def _apply_code_primitive(
    source: str,
    class_name: str,
    prim: dict[str, Any],
    running_state: dict[str, Any],
    *,
    package: str = "",
) -> str:
    """Apply one primitive edit to the source as a minimal AST edit."""
    op = prim.get("op")
    source = _ensure_build_override(source, class_name)
    source = _ensure_declare_override(source, class_name)
    is_chain = _is_chain_source(source, class_name)

    if not is_chain and op in ("add_node", "remove_node", "add_edge", "remove_edge"):
        source = _ensure_graph_var(source, class_name)

    if is_chain and op in ("add_node", "remove_node", "add_edge", "remove_edge",
                           "set_knob"):
        return _apply_chain_code_primitive(source, class_name, prim, running_state,
                                          package=package)

    if op == "add_node":
        return _code_add_node(source, class_name, prim, running_state, package=package)
    if op == "remove_node":
        node_id = prim["id"]
        source = remove_node(source, class_name, node_id, package=package)
        graph = Graph.from_state(running_state["graph"])
        if graph.start == node_id:
            source = _set_start(source, class_name, "")
        node = graph.nodes.get(node_id)
        if node is not None:
            other_nodes = {nid: n for nid, n in graph.nodes.items()
                          if nid != node_id}
            other_readers: set[str] = set()
            for n in other_nodes.values():
                for _f, k in n.field_bindings:
                    other_readers.add(k)
                for k in (n.knobs or ()):
                    other_readers.add(k)
            for _field, knob in node.field_bindings:
                if knob.startswith(f"{node_id}__") and knob not in other_readers:
                    try:
                        source = remove_knob(source, class_name, knob)
                    except AnchorError:
                        pass
        return source
    if op == "add_edge":
        src = prim["source"]
        dst = prim["target"]
        cond = prim.get("condition")
        return connect(source, class_name, src, dst, cond)
    if op == "remove_edge":
        src = prim["source"]
        dst = prim["target"]
        cond = prim.get("condition")
        return disconnect(source, class_name, src, dst, cond, package=package)
    if op == "set_knob":
        name = prim["name"]
        entry = (running_state.get("knobs") or {}).get(name) or {}
        if (entry.get("spec") or {}).get("frozen"):
            from refactory_dsh.nn.edits import EditError
            raise EditError(f"knob {name!r} is frozen and cannot be moved",
                            code="E-knob")
        if "value" in prim:
            return set_knob_default(source, class_name, name, prim["value"],
                                    package=package)
        return source
    if op == "add_knob":
        name = prim["name"]
        spec = dict(prim.get("spec") or {})
        knob_obj = Knob.from_spec(spec)
        return add_knob(source, class_name, name, knob_obj)
    if op == "remove_knob":
        name = prim["name"]
        try:
            return remove_knob(source, class_name, name, package=package)
        except AnchorError:
            return source
    raise ValueError(f"unknown primitive {op!r}")


def _code_add_node(
    source: str,
    class_name: str,
    prim: dict[str, Any],
    running_state: dict[str, Any],
    *,
    package: str = "",
) -> str:
    """Apply ``add_node`` as AST edits: add graph.add, handle position edges,
    add own knobs to declare()."""
    from refactory_dsh.nn.edits import _own_bindings, _position
    from refactory_dsh.nn.graph import Edge

    from refactory_dsh.nn.edits import (
        EditError,
        _check_new_node_texts,
        _require,
        _resolve_knob_pointers,
        _sole_out_edge,
    )
    from refactory_dsh.nn.graph import GraphError

    node_state = prim.get("node")
    if not isinstance(node_state, dict):
        raise EditError("add_node needs a 'node' object")
    # As the graph primitive does: a knob pointer becomes the knob's text, and a new
    # node's texts carry no clip marker and no unclosed ``{{``.
    node_state = _resolve_knob_pointers(node_state, running_state)
    _check_new_node_texts(node_state)
    if node_state.get("kind") == "agent" and "tool_policy" not in node_state:
        node_state["tool_policy"] = "none"
    try:
        node = Node.from_state(node_state)
    except GraphError as exc:
        raise EditError(str(exc)) from exc
    kind, value = _position(prim.get("position"))
    graph = Graph.from_state(running_state["graph"])
    # Refused as the graph primitive refuses them, before any code is written: a taken
    # id, a position naming no step, and an "after" whose step has several ways out
    # (which one to splice is the optimizer's to say, not the operator's).
    if node.id in graph.nodes:
        raise EditError(f"node {node.id!r} already exists")
    if kind in ("after", "before"):
        _require(graph, value)
    if kind == "after":
        _sole_out_edge(graph, value)

    node, own_knobs = _own_bindings(
        node, graph, running_state,
        exact=prim.get("_exact") is True,
        respec=prim.get("_respec") is True,
    )

    source = _ensure_imports(source, {"Graph": _GRAPH_IMPORT, "Node": _GRAPH_IMPORT})
    source = add_node(source, class_name, node.to_state())

    if kind == "after":
        out_edges = graph.out_edges(value)
        if len(out_edges) == 1:
            edge = out_edges[0]
            source = disconnect(source, class_name, edge.source, edge.target, edge.condition)
            source = connect(source, class_name, value, node.id)
            source = connect(source, class_name, node.id, edge.target, edge.condition)
        elif not out_edges:
            source = connect(source, class_name, value, node.id)

        for data_node in graph.nodes.values():
            if data_node.kind == "data" and data_node.subgraph_exit == value:
                source = set_node_field(source, class_name, data_node.id,
                                        "subgraph_exit", node.id)

    elif kind == "before":
        incoming = list(graph.in_edges(value))
        for edge in incoming:
            source = disconnect(source, class_name, edge.source, edge.target, edge.condition)
            source = connect(source, class_name, edge.source, node.id, edge.condition)
        source = connect(source, class_name, node.id, value)
        if graph.start == value:
            source = _set_start(source, class_name, node.id)

        for data_node in graph.nodes.values():
            if data_node.kind == "data" and data_node.subgraph_entry == value:
                source = set_node_field(source, class_name, data_node.id,
                                        "subgraph_entry", node.id)

    elif kind == "start":
        old_start = graph.start
        if old_start:
            source = connect(source, class_name, node.id, old_start)
        source = _set_start(source, class_name, node.id)

    elif kind == "terminal":
        from refactory_dsh.nn.edits import _data_pass_nodes
        in_passes = _data_pass_nodes(graph)
        for terminal in graph.terminals():
            if terminal not in in_passes:
                source = connect(source, class_name, terminal, node.id)

    # A knob the new node reads that only exists as another agent's automatic
    # system-prompt knob (`Mode._auto_system_prompt_knobs`) is made code: declared,
    # and bound to its agent explicitly, so it outlives that agent (a split or merge
    # removes it) and the new node's reading of it is in the code.
    auto = [k for k in node.knobs
            if k.endswith(_AUTO_SYSTEM_PROMPT_SUFFIX) and k not in own_knobs
            and k != f"{node.id}{_AUTO_SYSTEM_PROMPT_SUFFIX}"
            and k in (running_state.get("knobs") or {})]
    if auto:
        declared = set(_declared_knob_names(source, class_name, package=package))
        for k in auto:
            if k not in declared and k.removesuffix(_AUTO_SYSTEM_PROMPT_SUFFIX) in graph.nodes:
                source = _promote_auto_knob(
                    source, class_name, k, running_state["knobs"][k].get("value"))
    if own_knobs:
        source = _ensure_imports(source, {"Knob": _KNOB_IMPORT})
        for knob_name, entry in own_knobs.items():
            knob_obj = Knob.from_spec(entry.get("spec") or {})
            source = add_knob(source, class_name, knob_name, knob_obj)

    return source


def _chain_edge_ref(
    source: str, class_name: str, node_id: str,
    running_state: dict[str, Any],
    *,
    as_source: bool = False,
) -> str:
    """Resolve a prefixed node id to the reference used in chain.connect().

    Collapses ``comp__inner`` to the component name only when ``inner``
    is the role's boundary node: the terminal (exit) for a source, the
    start (entry) for a target.  Other internal nodes pass through as
    flat ids, which ``_resolve_ref`` handles directly.
    """
    from refactory_dsh.nn.chain import SEP
    if SEP not in node_id:
        return node_id
    comp_name, inner = node_id.split(SEP, 1)
    try:
        _find_component_stmt(source, class_name, comp_name)
    except AnchorError:
        return node_id
    graph_state = running_state.get("graph") or {}
    graph = Graph.from_state(graph_state)
    comp_nids = [nid for nid in graph.nodes
                 if nid.startswith(comp_name + SEP)]
    sub = Graph()
    for nid in sorted(comp_nids):
        sub.add(graph.nodes[nid])
    for e in graph.edges:
        if e.source in sub.nodes and e.target in sub.nodes:
            sub.connect(e.source, e.target, e.condition)
    if as_source:
        terminals = sub.terminals()
        boundary = terminals[0] if terminals else sub.start
    else:
        boundary = sub.start
    if node_id == boundary:
        return comp_name
    return node_id


def _apply_chain_code_primitive(
    source: str,
    class_name: str,
    prim: dict[str, Any],
    running_state: dict[str, Any],
    *,
    package: str = "",
) -> str:
    """Dispatch a code primitive on a chain source to chain-level AST edits."""
    op = prim.get("op")
    if op == "add_node":
        node_state = prim.get("node") or {}
        return chain_add_node(source, class_name, node_state)
    if op == "remove_node":
        return chain_remove_node(source, class_name, prim["id"])
    if op == "add_edge":
        src = _chain_edge_ref(source, class_name, prim["source"],
                              running_state, as_source=True)
        dst = _chain_edge_ref(source, class_name, prim["target"],
                              running_state, as_source=False)
        return chain_connect(source, class_name, src, dst,
                             prim.get("condition"))
    if op == "remove_edge":
        src = _chain_edge_ref(source, class_name, prim["source"],
                              running_state, as_source=True)
        dst = _chain_edge_ref(source, class_name, prim["target"],
                              running_state, as_source=False)
        return chain_disconnect(source, class_name, src, dst,
                                prim.get("condition"))
    if op == "set_knob":
        name = prim["name"]
        if "value" in prim:
            return set_knob_default(source, class_name, name, prim["value"],
                                    package=package)
        return source
    raise ValueError(f"unsupported chain primitive {op!r}")


def _declared_knob_names(source: str, class_name: str, *, package: str = "") -> list[str]:
    """The knob names ``class_name.declare()`` returns, by running it (in its package, so
    its relative imports resolve). A source that does not load raises: never read as
    "nothing declared", which would re-declare the author's own knobs."""
    mode_obj, _ = load_mode_from_source(source, class_name, package=package)
    return list(type(mode_obj).declare())


def _promote_auto_knob(
    source: str, class_name: str, name: str, value: Any,
) -> str:
    """Promote an auto-system-prompt knob for a cross-module node.

    When a node is created by a function call in ``build()`` (e.g.
    ``wire_verification``), its auto-system-prompt knob can't be anchored to the
    node's source. This:
    1. Adds the knob to ``declare()`` with the new default.
    2. Patches ``build()`` to bind the knob to the node after the function call
       creates it, so the validator sees the knob consumed.
    """
    node_id = name.removesuffix(_AUTO_SYSTEM_PROMPT_SUFFIX)
    knob = Knob(value, "str", description=f"system prompt for {node_id}")
    source = _ensure_declare_override(source, class_name)
    source = add_knob(source, class_name, name, knob)
    source = _ensure_build_override(source, class_name)
    source = _ensure_graph_var(source, class_name)
    gv = _graph_var_name(source, class_name)
    return_pos = _find_return_graph(source, class_name)
    indent = _indent_at(source, return_pos)
    extra = indent + "    "
    # Only when the agent does not bind it already (its code may say so itself).
    inner = extra
    bind_lines = (
        f'{indent}if "{name}" not in {gv}.nodes["{node_id}"].knobs:\n'
        f'{inner}{gv}.nodes["{node_id}"] = __import__("dataclasses").replace(\n'
        f'{inner}    {gv}.nodes["{node_id}"],\n'
        f'{inner}    knobs=(*{gv}.nodes["{node_id}"].knobs, "{name}"),\n'
        f'{inner}    field_bindings=(*{gv}.nodes["{node_id}"].field_bindings,\n'
        f'{inner}                    ("system_prompt_template", "{name}")),\n'
        f'{inner})\n'
    )
    return _insert_line(source, return_pos, bind_lines)


def _load_and_check(
    new_source: str,
    class_name: str,
    original_source: str,
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
    knob_values: dict[str, Any] | None = None,
) -> CodeEdit | Refusal:
    """Load the patched source and run the same checks ``Optimizer.attempt`` runs. It
    is built with the launch values that still apply to it (`_launch_values`: not one
    whose knob the patch removed or rewrote), and the result says which those are."""
    applied = _launch_values(new_source, class_name, package) if _LAUNCH.get() else knob_values
    try:
        mode, state = load_mode_from_source(new_source, class_name, package=package,
                                            knob_values=applied)
    except Exception as exc:  # noqa: BLE001 - the patched code does not load
        return Refusal("E-load", f"patched source cannot be loaded: {exc}")

    from refactory_dsh.nn.edits import EditError, _graph, _refuse_baked_items, protected_violation
    try:
        # As every graph primitive refused it: no edit bakes its items into the harness.
        _refuse_baked_items(_graph(state))
    except EditError as exc:
        return Refusal(exc.code or "E-items", str(exc))
    orig_state: dict[str, Any] = {}
    if protected or frozen or graders:
        try:
            orig_state = _built_state(
                original_source, class_name, package=package,
                knob_values=knob_values)
        except Exception as exc:  # noqa: BLE001 - never judged against an empty parent
            return Refusal("E-load", f"the parent's source cannot be loaded: {exc}")

    if protected:
        violation = protected_violation(orig_state, state, protected)
        if violation:
            return Refusal("E-protected", violation)

    frozen_set = set(frozen)
    if frozen_set:
        for knob_name in frozen_set:
            orig_val = orig_state.get("knobs", {}).get(knob_name)
            new_val = state.get("knobs", {}).get(knob_name)
            if orig_val is not None and orig_val != new_val:
                return Refusal("E-frozen",
                               f"knob {knob_name!r} must retain its value and declaration")

    if graders:
        for grader in graders:
            old_node = _graph(orig_state).nodes.get(grader)
            new_node = _graph(state).nodes.get(grader)
            if old_node is not None and (new_node is None or
                                          new_node.to_state() != old_node.to_state()):
                return Refusal("E-protected",
                               f"node {grader!r} grades, and the edit changes its declaration")

    return CodeEdit(source=new_source, state=state, run_inputs=dict(applied or {}))


# ── keeping pure lookups per source text ─────────────────────────────────
# Planning an edit asks the same questions of the same text for every primitive
# (where is build(), what is the graph variable). These depend only on the text and
# the class name; parsed trees are shared and read-only (`render_mode.parse_source`).
# The lookups that return tree nodes keep few texts: each kept node holds its class's
# tree alive, and hundreds of kept trees make every garbage collection walk them
# (a sixth of the time of an edit-heavy test).
_find_build_body = functools.lru_cache(maxsize=32)(_find_build_body)
_find_declare_body = functools.lru_cache(maxsize=32)(_find_declare_body)
_ensure_build_override = functools.lru_cache(maxsize=256)(_ensure_build_override)
_ensure_declare_override = functools.lru_cache(maxsize=256)(_ensure_declare_override)
_graph_var_name = functools.lru_cache(maxsize=256)(_graph_var_name)
_find_return_graph = functools.lru_cache(maxsize=256)(_find_return_graph)
_ensure_graph_var = functools.lru_cache(maxsize=256)(_ensure_graph_var)
_kept_build_scopes = functools.lru_cache(maxsize=32)(lambda source, class_name: tuple(
    _build_scopes_uncached(source, class_name)))
_build_scopes_uncached = _build_scopes


def _build_scopes(source: str, class_name: str) -> list[ast.FunctionDef]:  # noqa: F811
    return list(_kept_build_scopes(source, class_name))


# ── one edit, as the attempt path applies it ─────────────────────────────


def apply_edit_via_code(
    edit: dict[str, Any],
    state: dict[str, Any],
    source: str,
    class_name: str,
    package: str,
    *,
    knob_values: dict[str, Any] | None = None,
    source_file: str = "",
) -> tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, Any]]:
    """Apply one edit via ``apply_code_op``, returning (state, source, reports, the run
    inputs that still apply after it).

    For ``set_knob`` with ``patch``, resolves the patch to a plain value first
    using the text-patch helper, then sets the resolved value via code.
    Raises ``nn_edits.EditError`` on refusal so the caller's error handling works.
    """

    from refactory_dsh.nn import edits as nn_edits

    token = source_file_ctx.set(source_file)
    try:
        reports: list[dict[str, Any]] = []
        if edit.get("op") == "set_knob" and "patch" in edit:
            from refactory_dsh.nn.edits import _patch_knob
            from refactory_dsh.nn.knob import Knob

            name = edit["name"]
            entries = dict(state.get("knobs") or {})
            knob = Knob.from_spec(entries[name]["spec"])
            patched = _patch_knob(state, edit, name, knob, entries)
            report = patched.pop("_patch_report", None)
            if report is not None:
                reports.append(report)
            value = patched["knobs"][name]["value"]
            resolved = {k: v for k, v in edit.items() if k not in ("patch", "config")}
            resolved["value"] = value
            result = apply_code_op(source, class_name, resolved, package=package,
                                   knob_values=knob_values)
        else:
            result = apply_code_op(source, class_name, edit, package=package,
                                   knob_values=knob_values)
        if isinstance(result, Refusal):
            raise nn_edits.EditError(result.message, code=result.code)
        return result.state, result.source, reports, (result.run_inputs or {})
    finally:
        source_file_ctx.reset(token)


# ── chain-level code-edit primitives ──────────────────────────────────────

_CHAIN_IMPORT = "from refactory_dsh.nn.chain import Chain, Component\n"


def _is_chain_source(source: str, class_name: str) -> bool:
    """True when ``class_name.build()`` uses ``Chain`` (returns ``chain.compile()``)."""
    try:
        method, _cls = _find_build_body(source, class_name)
    except AnchorError:
        return False
    for stmt in ast.walk(method):
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            call = stmt.value
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                if call.func.attr == "compile":
                    return True
            if isinstance(call, ast.Name) and call.id == "graph":
                # check if 'graph' was assigned from chain.compile()
                for s2 in method.body:
                    if (isinstance(s2, ast.Assign) and len(s2.targets) == 1
                            and isinstance(s2.targets[0], ast.Name)
                            and s2.targets[0].id == "graph"
                            and isinstance(s2.value, ast.Call)
                            and isinstance(s2.value.func, ast.Attribute)
                            and s2.value.func.attr == "compile"):
                        return True
    return False


def _chain_var_name(source: str, class_name: str) -> str:
    """The variable name for the Chain object in build() (usually ``chain``)."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in method.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call)):
            func = stmt.value.func
            if isinstance(func, ast.Name) and func.id == "Chain":
                return stmt.targets[0].id
            if isinstance(func, ast.Attribute) and func.attr == "Chain":
                return stmt.targets[0].id
    return "chain"


def _is_component_add(stmt: ast.stmt) -> tuple[str, ast.Call] | None:
    """If ``stmt`` is ``chain.add(Component(name, ...))``, return (name, Component call)."""
    if not isinstance(stmt, ast.Expr):
        return None
    call = stmt.value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "add"):
        return None
    if len(call.args) != 1:
        return None
    inner = call.args[0]
    if not isinstance(inner, ast.Call):
        return None
    inner_func = inner.func
    is_comp = ((isinstance(inner_func, ast.Name) and inner_func.id == "Component")
               or (isinstance(inner_func, ast.Attribute) and inner_func.attr == "Component"))
    if not is_comp:
        return None
    if not inner.args:
        return None
    name_arg = inner.args[0]
    if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
        return name_arg.value, inner
    return None


def _is_chain_node_add(stmt: ast.stmt) -> tuple[str, ast.Call] | None:
    """If ``stmt`` is ``chain.add(nn.Node(id, ...))``, return (node_id, Node call)."""
    if not isinstance(stmt, ast.Expr):
        return None
    call = stmt.value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == "add"):
        return None
    if len(call.args) != 1:
        return None
    inner = call.args[0]
    if not _is_node_call(inner):
        return None
    nid = _node_id_from_call(inner)
    if nid is None:
        return None
    return nid, inner


def _is_chain_connect(stmt: ast.stmt) -> tuple[str, str, str | None] | None:
    """If ``stmt`` is ``chain.connect(src, dst, ...)``, return (src, dst, condition)."""
    return _is_graph_connect(stmt)


def _find_chain_return(source: str, class_name: str) -> int:
    """The 0-indexed line of ``return chain.compile(...)`` or ``return graph``
    after ``graph = chain.compile(...)``."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in method.body:
        if isinstance(stmt, ast.Return):
            return stmt.lineno - 1
    raise AnchorError(f"no return statement in {class_name}.build()")


def _find_last_chain_stmt(source: str, class_name: str) -> int:
    """The 0-indexed line just after the last chain.add or chain.connect in build()."""
    method, _cls = _find_build_body(source, class_name)
    last = -1
    for stmt in method.body:
        if (_is_component_add(stmt) is not None
                or _is_chain_node_add(stmt) is not None
                or _is_chain_connect(stmt) is not None):
            end = stmt.end_lineno or stmt.lineno
            if end > last:
                last = end
    if last >= 0:
        return last
    return _find_chain_return(source, class_name)


def _find_component_stmt(
    source: str, class_name: str, comp_name: str,
) -> tuple[int, int]:
    """Find the line range of ``chain.add(Component(comp_name, ...))``.
    Returns (start, end) 0-indexed."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in method.body:
        result = _is_component_add(stmt)
        if result is not None and result[0] == comp_name:
            start = stmt.lineno - 1
            end = stmt.end_lineno or (start + 1)
            return start, end
    raise AnchorError(f"component {comp_name!r} not found in {class_name}.build()")


def _find_chain_node_stmt(
    source: str, class_name: str, node_id: str,
) -> tuple[int, int]:
    """Find the line range of ``chain.add(nn.Node(node_id, ...))``.
    Returns (start, end) 0-indexed."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in method.body:
        result = _is_chain_node_add(stmt)
        if result is not None and result[0] == node_id:
            start = stmt.lineno - 1
            end = stmt.end_lineno or (start + 1)
            return start, end
    raise AnchorError(
        f"chain-level node {node_id!r} not found in {class_name}.build()"
    )


def _find_chain_connect_stmts(
    source: str, class_name: str, node_id: str,
) -> list[tuple[int, int]]:
    """Find all ``chain.connect(...)`` statements mentioning ``node_id``."""
    method, _cls = _find_build_body(source, class_name)
    ranges = []
    for stmt in method.body:
        result = _is_chain_connect(stmt)
        if result is not None:
            src, dst, _cond = result
            if src == node_id or dst == node_id:
                start = stmt.lineno - 1
                end = stmt.end_lineno or (start + 1)
                ranges.append((start, end))
    return ranges


def _find_specific_chain_connect(
    source: str, class_name: str, src: str, dst: str,
    condition: str | None,
) -> tuple[int, int]:
    """Find the last ``chain.connect(src, dst, ...)`` statement."""
    method, _cls = _find_build_body(source, class_name)
    found: tuple[int, int] | None = None
    for stmt in method.body:
        result = _is_chain_connect(stmt)
        if result is not None:
            found_src, found_dst, found_cond = result
            if (found_src == src and found_dst == dst
                    and (found_cond or None) == (condition or None)):
                start = stmt.lineno - 1
                end = stmt.end_lineno or (start + 1)
                if found is None or start > found[0]:
                    found = (start, end)
    if found is not None:
        return found
    raise AnchorError(
        f"chain edge {src!r} -> {dst!r} (condition={condition!r}) "
        f"not found in {class_name}.build()"
    )


def chain_add_node(
    source: str, class_name: str, node_state: dict[str, Any],
) -> str:
    """Add a chain-level ``chain.add(nn.Node(...))`` statement."""
    node = Node.from_state(node_state)
    source = _ensure_imports(source, {
        "Chain": _CHAIN_IMPORT, "Component": _CHAIN_IMPORT,
        "Node": _GRAPH_IMPORT, "nn": "from refactory_dsh import nn\n",
    })
    cv = _chain_var_name(source, class_name)
    insert_pos = _find_chain_return(source, class_name)
    indent = _indent_at(source, insert_pos)
    rendered = _render_node_add(node, graph_var=cv, indent=indent)
    return _insert_line(source, insert_pos, rendered)


def chain_remove_node(
    source: str, class_name: str, node_id: str,
) -> str:
    """Remove a chain-level node and its connects from build()."""
    try:
        node_range = _find_chain_node_stmt(source, class_name, node_id)
    except AnchorError:
        raise
    connect_ranges = _find_chain_connect_stmts(source, class_name, node_id)
    all_ranges = sorted([node_range] + connect_ranges, key=lambda r: r[0])
    return _delete_lines(source, all_ranges)


def chain_connect(
    source: str, class_name: str, src: str, dst: str,
    condition: str | None = None,
) -> str:
    """Add a ``chain.connect(src, dst, ...)`` statement."""
    from refactory_dsh.nn.graph import Edge
    edge = Edge(src, dst, condition)
    cv = _chain_var_name(source, class_name)
    insert_pos = _find_chain_return(source, class_name)
    indent = _indent_at(source, insert_pos)
    rendered = _render_connect(edge, graph_var=cv, indent=indent)
    return _insert_line(source, insert_pos, rendered)


def chain_disconnect(
    source: str, class_name: str, src: str, dst: str,
    condition: str | None = None,
) -> str:
    """Remove a ``chain.connect(src, dst, ...)`` statement."""
    start, end = _find_specific_chain_connect(
        source, class_name, src, dst, condition)
    return _delete_lines(source, [(start, end)])


def chain_set_component_knob(
    source: str, class_name: str, comp_name: str,
    inner_knob: str, chain_knob: str,
) -> str:
    """Patch a Component's ``knobs={...}`` mapping to add or update an entry."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in method.body:
        result = _is_component_add(stmt)
        if result is not None and result[0] == comp_name:
            comp_call = result[1]
            for kw in comp_call.keywords:
                if kw.arg == "knobs" and isinstance(kw.value, ast.Dict):
                    for key_node, val_node in zip(kw.value.keys, kw.value.values):
                        if (isinstance(key_node, ast.Constant)
                                and key_node.value == inner_knob):
                            return _replace_ast_span(
                                source, val_node, repr(chain_knob))
                    last_val = kw.value.values[-1] if kw.value.values else None
                    if last_val is not None:
                        at = value_end(source, last_val)
                        entry = f", {inner_knob!r}: {chain_knob!r}"
                        return source[:at] + entry + source[at:]
                    at_pos = kw.value.col_offset + 1
                    line = kw.value.lineno
                    lines = source.splitlines(keepends=True)
                    abs_pos = sum(len(lines[i]) for i in range(line - 1)) + at_pos
                    entry = f"{inner_knob!r}: {chain_knob!r}"
                    return source[:abs_pos] + entry + source[abs_pos:]
            return _insert_kwarg_into_call(
                source, comp_call, "knobs",
                {inner_knob: chain_knob},
            )
    raise AnchorError(
        f"component {comp_name!r} not found in {class_name}.build()"
    )


def chain_set_wire(
    source: str, class_name: str, comp_name: str,
    input_port: str, source_ref: str,
) -> str:
    """Patch a Component's ``wire={...}`` mapping."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in method.body:
        result = _is_component_add(stmt)
        if result is not None and result[0] == comp_name:
            comp_call = result[1]
            for kw in comp_call.keywords:
                if kw.arg == "wire" and isinstance(kw.value, ast.Dict):
                    for key_node, val_node in zip(kw.value.keys, kw.value.values):
                        if (isinstance(key_node, ast.Constant)
                                and key_node.value == input_port):
                            return _replace_ast_span(
                                source, val_node, repr(source_ref))
                    last_val = kw.value.values[-1] if kw.value.values else None
                    if last_val is not None:
                        at = value_end(source, last_val)
                        entry = f", {input_port!r}: {source_ref!r}"
                        return source[:at] + entry + source[at:]
                    return source
            return _insert_kwarg_into_call(
                source, comp_call, "wire",
                {input_port: source_ref},
            )
    raise AnchorError(
        f"component {comp_name!r} not found in {class_name}.build()"
    )
