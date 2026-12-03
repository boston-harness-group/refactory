"""Code-patch primitives: every edit is a source-level change to mode.py.

Built on ``render_mode``'s AST tools, working on **any** ``build()``/``declare()``
body, hand-written or rendered.  Anchors are node ids (the ``Node(...)`` call whose
first positional argument is the string literal) and knob names (the ``declare()``
dict keys).  An unresolvable anchor refuses with ``E-code-anchor``.

Each primitive returns new source; the rest of the file stays byte-identical.
"""

from __future__ import annotations

import ast
import sys
import types
from dataclasses import dataclass
from typing import Any, Sequence

from refactory_dsh.nn.graph import Node
from refactory_dsh.nn.knob import Knob
from refactory_dsh.nn.mode import Mode
from refactory_dsh.nn.validate import validate_state as _validate_state
from refactory_dsh.render_mode import (
    _find_class,
    _find_method,
    _render_connect,
    _render_node_add,
    _render_value,
    _ensure_imports,
    _GRAPH_IMPORT,
    _KNOB_IMPORT,
)


# ── result types ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CodeEdit:
    """A successful code patch: the new source and the state loaded from it."""
    source: str
    state: dict[str, Any]


@dataclass(frozen=True)
class Refusal:
    """A code patch that cannot be applied, with a reason code."""
    code: str
    message: str


# ── anchor errors ─────────────────────────────────────────────────────────


class AnchorError(ValueError):
    """An anchor (node id or knob name) could not be found in the source."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = "E-code-anchor"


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
    """Return the ``build`` method and its class, or raise AnchorError."""
    tree = ast.parse(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise AnchorError(f"class {class_name!r} not found in source")
    method = _find_method(cls, "build")
    if method is None:
        raise AnchorError(f"{class_name}.build() not found")
    return method, cls


def _find_declare_body(source: str, class_name: str) -> tuple[ast.FunctionDef, ast.ClassDef]:
    """Return the ``declare`` method and its class, or raise AnchorError."""
    tree = ast.parse(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise AnchorError(f"class {class_name!r} not found in source")
    method = _find_method(cls, "declare")
    if method is None:
        raise AnchorError(f"{class_name}.declare() not found")
    return method, cls


def _find_node_stmt(source: str, class_name: str, node_id: str) -> tuple[int, int]:
    """Find the line range (0-indexed, start inclusive, end exclusive) of the
    ``graph.add(Node(node_id, ...))`` statement in ``build()``."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in ast.walk(method):
        result = _is_graph_add(stmt)
        if result is not None:
            _call, found_id = result
            if found_id == node_id:
                start = stmt.lineno - 1
                end = stmt.end_lineno or (start + 1)
                return start, end
    known = []
    for stmt in ast.walk(method):
        result = _is_graph_add(stmt)
        if result is not None:
            known.append(result[1])
    raise AnchorError(
        f"node {node_id!r} not found as a string literal in {class_name}.build(); "
        f"known nodes: {known or 'none'}"
    )


def _find_connect_stmts(source: str, class_name: str, node_id: str) -> list[tuple[int, int]]:
    """Find all ``graph.connect(...)`` statements that mention ``node_id``
    as source or target. Returns list of (start, end) line ranges."""
    method, _cls = _find_build_body(source, class_name)
    ranges = []
    for stmt in ast.walk(method):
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
    """Find the specific ``graph.connect(src, dst, condition=...)`` statement."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in ast.walk(method):
        result = _is_graph_connect(stmt)
        if result is not None:
            found_src, found_dst, found_cond = result
            if found_src == src and found_dst == dst and found_cond == condition:
                start = stmt.lineno - 1
                end = stmt.end_lineno or (start + 1)
                return start, end
    raise AnchorError(
        f"edge {src!r} -> {dst!r} (condition={condition!r}) not found in "
        f"{class_name}.build()"
    )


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
    tree = ast.parse(source)
    method, _cls = _find_declare_body(source, class_name)
    ret_dict = _find_return_dict_node(method)
    if ret_dict is None:
        raise AnchorError(f"{class_name}.declare() has no return dict")
    if not isinstance(ret_dict, ast.Dict):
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


def _find_node_kwarg(source: str, class_name: str, node_id: str,
                     field: str) -> tuple[int, int, ast.keyword | None]:
    """Find a keyword argument in a Node(...) call within build().
    Returns (call_start, call_end, keyword_node_or_None)."""
    method, _cls = _find_build_body(source, class_name)
    for stmt in ast.walk(method):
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
    """Append a ``graph.add(Node(...))`` statement in build(), before ``return graph``."""
    node = Node.from_state(node_state)
    source = _ensure_imports(source, {"Graph": _GRAPH_IMPORT, "Node": _GRAPH_IMPORT})
    insert_pos = _find_return_graph(source, class_name)
    rendered = _render_node_add(node)
    return _insert_line(source, insert_pos, rendered)


def remove_node(source: str, class_name: str, node_id: str) -> str:
    """Remove the ``graph.add(Node(node_id, ...))`` and every ``graph.connect``
    naming it."""
    node_range = _find_node_stmt(source, class_name, node_id)
    connect_ranges = _find_connect_stmts(source, class_name, node_id)
    all_ranges = sorted([node_range] + connect_ranges, key=lambda r: r[0])
    return _delete_lines(source, all_ranges)


def connect(source: str, class_name: str, src: str, dst: str,
            condition: str | None = None) -> str:
    """Add a ``graph.connect(src, dst, condition=...)`` statement."""
    from refactory_dsh.nn.graph import Edge
    edge = Edge(src, dst, condition)
    rendered = _render_connect(edge)
    insert_pos = _find_last_connect_or_add(source, class_name)
    return _insert_line(source, insert_pos, rendered)


def disconnect(source: str, class_name: str, src: str, dst: str,
               condition: str | None = None) -> str:
    """Remove a specific ``graph.connect(src, dst, condition=...)`` statement."""
    start, end = _find_specific_connect(source, class_name, src, dst, condition)
    return _delete_lines(source, [(start, end)])


def set_node_field(source: str, class_name: str, node_id: str,
                   field: str, value: Any) -> str:
    """Change or add a keyword argument in the ``Node(node_id, ...)`` call."""
    _start, _end, existing_kw = _find_node_kwarg(source, class_name, node_id, field)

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
    else:
        # Need to re-render the whole Node(...) call with the new field
        method, _cls = _find_build_body(source, class_name)
        for stmt in ast.walk(method):
            result = _is_graph_add(stmt)
            if result is not None:
                call, found_id = result
                if found_id == node_id:
                    stmt_start = stmt.lineno - 1
                    stmt_end = stmt.end_lineno or (stmt_start + 1)
                    state = _node_call_to_state(call, source)
                    state[field] = value
                    node = Node.from_state(state)
                    rendered = _render_node_add(node)
                    return _replace_lines(source, stmt_start, stmt_end, rendered)
        raise AnchorError(f"node {node_id!r} not found in {class_name}.build()")


def _node_call_to_state(call: ast.Call, source: str) -> dict[str, Any]:
    """Extract a state dict from a Node(...) AST call by evaluating it safely."""
    state: dict[str, Any] = {}
    if call.args:
        if len(call.args) >= 1 and isinstance(call.args[0], ast.Constant):
            state["id"] = call.args[0].value
        if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
            state["kind"] = call.args[1].value
    for kw in call.keywords:
        if kw.arg is not None:
            try:
                state[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                pass
    return state


def add_knob(source: str, class_name: str, knob_name: str,
             knob: Knob) -> str:
    """Add a knob entry to ``declare()``'s return dict."""
    from refactory_dsh.render_mode import add_knob_to_declare
    source = _ensure_imports(source, {"Knob": _KNOB_IMPORT})
    return add_knob_to_declare(source, class_name, knob_name, knob)


def remove_knob(source: str, class_name: str, knob_name: str) -> str:
    """Remove a knob entry from ``declare()``'s return dict."""
    start, end = _find_knob_entry(source, class_name, knob_name)
    lines = source.splitlines(keepends=True)
    to_remove = set(range(start, end))
    result = [line for i, line in enumerate(lines) if i not in to_remove]
    return "".join(result)


def set_knob_default(source: str, class_name: str, knob_name: str,
                     value: Any) -> str:
    """Change a knob's default value in ``declare()``."""
    method, _cls = _find_declare_body(source, class_name)
    tree = ast.parse(source)
    ret_dict = _find_return_dict_node(method)
    if ret_dict is None:
        raise AnchorError(f"{class_name}.declare() has no return dict")
    if not isinstance(ret_dict, ast.Dict):
        raise AnchorError(
            f"{class_name}.declare() does not return a dict literal; "
            "its knobs cannot be anchored statically"
        )

    for key_node, value_node in zip(ret_dict.keys, ret_dict.values):
        resolved = None
        if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
            resolved = key_node.value
        elif isinstance(key_node, ast.Name):
            resolved = _resolve_constant(tree, key_node)
        if resolved == knob_name:
            if not isinstance(value_node, ast.Call):
                raise AnchorError(
                    f"knob {knob_name!r} in {class_name}.declare() is not a Knob(...) call; "
                    "its default cannot be anchored statically"
                )
            func = value_node.func
            is_knob = ((isinstance(func, ast.Name) and func.id == "Knob") or
                       (isinstance(func, ast.Attribute) and func.attr == "Knob"))
            if not is_knob:
                raise AnchorError(
                    f"knob {knob_name!r} in {class_name}.declare() is not a Knob(...) "
                    "literal; its default cannot be anchored statically"
                )
            if not value_node.args:
                raise AnchorError(
                    f"Knob({knob_name!r}) has no positional default argument"
                )
            default_arg = value_node.args[0]
            da_start_line = default_arg.lineno - 1
            da_start_col = default_arg.col_offset
            da_end_line = (default_arg.end_lineno or default_arg.lineno) - 1
            da_end_col = default_arg.end_col_offset or 0

            all_lines = source.splitlines(keepends=True)
            abs_start = sum(len(all_lines[i]) for i in range(da_start_line)) + da_start_col
            abs_end = sum(len(all_lines[i]) for i in range(da_end_line)) + da_end_col

            rendered = _render_value(value)
            return source[:abs_start] + rendered + source[abs_end:]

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


# ── source loader ────────────────────────────────────────────────────────

_LOADER_COUNTER = 0


def load_mode_from_source(
    source: str, class_name: str, *, package: str = "",
) -> tuple[Mode, dict[str, Any]]:
    """Load a Mode class from source, return ``(instance, state_dict)``.

    *package* is the dotted package the source belongs to (e.g.
    ``"refactory_packages.banking77"``), so relative imports resolve.
    """
    global _LOADER_COUNTER
    _LOADER_COUNTER += 1
    module_name = f"_code_edits_loader_{_LOADER_COUNTER}"
    full_name = f"{package}.{module_name}" if package else module_name

    mod = types.ModuleType(full_name)
    mod.__file__ = f"<code_edits:{module_name}>"
    mod.__package__ = package
    mod.__loader__ = None
    if package:
        mod.__path__ = []

    sys.modules[full_name] = mod
    try:
        code = compile(source, mod.__file__, "exec")
        exec(code, mod.__dict__)  # noqa: S102
        cls = getattr(mod, class_name, None)
        if cls is None:
            raise ValueError(f"class {class_name!r} not found in loaded source")
        if not (isinstance(cls, type) and issubclass(cls, Mode)):
            raise ValueError(f"{class_name!r} is not a Mode subclass")
        instance = cls()
        return instance, instance.state_dict()
    finally:
        sys.modules.pop(full_name, None)


# ── apply_code_op ────────────────────────────────────────────────────────

#: Operations supported in Phase 1 (non-structural).
_PHASE1_OPS = frozenset({"set_knob"})

#: Structural ops deferred to Phase 2.
_STRUCTURAL_OPS = frozenset({
    "add_node", "remove_node", "connect", "disconnect",
    "set_node_field", "insert", "insert_after", "insert_before",
    "remove", "wrap", "unwrap", "parallelize", "serialize",
    "split", "merge", "route", "map", "branch", "rewire",
    "fallback", "loop",
})


def apply_code_op(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
) -> CodeEdit | Refusal:
    """Apply an edit operation as a code patch, load the result, and validate.

    Phase 1 supports ``set_knob`` → ``set_knob_default``.  Structural ops
    return ``Refusal("E-not-yet", ...)``.
    """
    op_name = op.get("op")

    if op_name in _STRUCTURAL_OPS or op_name not in _PHASE1_OPS:
        if op_name is not None and (op_name in _STRUCTURAL_OPS or
                                     op_name in {"add_knob", "remove_knob",
                                                 "add_edge", "remove_edge",
                                                 "set_field"}):
            return Refusal("E-not-yet",
                           f"structural op {op_name!r} is not yet supported as a code edit; "
                           "Phase 2 will add it")
        from refactory_dsh.nn.edits import unknown
        msg = unknown(op_name)
        if msg:
            return Refusal("E-op", msg)
        return Refusal("E-not-yet",
                       f"op {op_name!r} is not yet supported as a code edit")

    if op_name == "set_knob":
        return _apply_set_knob(source, class_name, op, protected=protected,
                               frozen=frozen, graders=graders, package=package)

    return Refusal("E-not-yet", f"op {op_name!r} is not yet supported as a code edit")


def _apply_set_knob(
    source: str,
    class_name: str,
    op: dict[str, Any],
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
) -> CodeEdit | Refusal:
    """Apply ``set_knob`` as ``set_knob_default`` in declare()."""
    name = op.get("name")
    if not isinstance(name, str):
        return Refusal("E-knob", "set_knob needs a 'name'")

    if name in set(frozen):
        return Refusal("E-frozen", f"knob {name!r} is frozen for this run")

    if "value" not in op:
        return Refusal("E-knob", "set_knob needs a 'value'")
    value = op["value"]

    try:
        new_source = set_knob_default(source, class_name, name, value)
    except AnchorError as exc:
        return Refusal(exc.code, str(exc))

    return _load_and_check(new_source, class_name, source,
                           protected=protected, frozen=frozen, graders=graders,
                           package=package)


def _load_and_check(
    new_source: str,
    class_name: str,
    original_source: str,
    *,
    protected: Sequence[str] = (),
    frozen: Sequence[str] = (),
    graders: Sequence[str] = (),
    package: str = "",
) -> CodeEdit | Refusal:
    """Load the patched source and run the same checks ``Optimizer.attempt`` runs."""
    try:
        mode, state = load_mode_from_source(new_source, class_name, package=package)
    except Exception as exc:
        return Refusal("E-load", f"patched source cannot be loaded: {exc}")

    issues = _validate_state(state, resolve_calls=False)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        return Refusal("E-validate", "; ".join(str(e) for e in errors))

    from refactory_dsh.nn.edits import protected_violation
    orig_state: dict[str, Any] = {}
    if protected or frozen or graders:
        try:
            _orig_mode, orig_state = load_mode_from_source(
                original_source, class_name, package=package)
        except Exception:
            orig_state = {}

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
        from refactory_dsh.nn.edits import _graph
        for grader in graders:
            old_node = _graph(orig_state).nodes.get(grader)
            new_node = _graph(state).nodes.get(grader)
            if old_node is not None and (new_node is None or
                                          new_node.to_state() != old_node.to_state()):
                return Refusal("E-protected",
                               f"node {grader!r} grades, and the edit changes its declaration")

    return CodeEdit(source=new_source, state=state)
