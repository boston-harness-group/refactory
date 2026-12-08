"""Render a mode's state as Python source: ``build()`` and ``declare()`` methods.

The renderer is deterministic: the same state always produces the same source,
and it is lossless — every field the graph schema has is preserved.  The output
is plain ``graph.add(Node(...))`` / ``graph.connect(...)`` calls that an author
would write.

``replace_build`` splices the rendered method into an existing ``mode.py``,
keeping every other byte intact (imports, other methods, helpers).  The
companion ``replace_declare`` does the same for ``declare()``.

Ports and memory are not rendered: the outer loop cannot edit them.

Designed to be SHARED: the outer loop's ``adopt`` and the create stack's
``graph-op`` both use the same renderer to write mode source from a state dict.
"""

from __future__ import annotations

import ast
import functools
from collections import deque
from dataclasses import MISSING, fields
from typing import Any, Iterator

from refactory_dsh.nn.graph import Edge, Graph, Node
from refactory_dsh.nn.knob import Knob

# ── field metadata ────────────────────────────────────────────────────────

_NODE_FIELD_DEFAULTS: dict[str, Any] = {}
for _f in fields(Node):
    if _f.default is not MISSING:
        _NODE_FIELD_DEFAULTS[_f.name] = _f.default
    elif _f.default_factory is not MISSING:
        _NODE_FIELD_DEFAULTS[_f.name] = _f.default_factory()
_NODE_FIELD_ORDER = [f.name for f in fields(Node)]

_KNOB_DEFAULTS = {
    "kind": "float",
    "lo": None,
    "hi": None,
    "enum": (),
    "values": (),
    "frozen": False,
    "description": "",
    "required": False,
}

# ── import lines the replace_* functions inject when missing ─────────────

_GRAPH_IMPORT = "from refactory_dsh.nn.graph import Graph, Node\n"
_KNOB_IMPORT = "from refactory_dsh.nn.knob import Knob\n"



@functools.lru_cache(maxsize=64)
def parse_source(source: str) -> ast.Module:
    """``ast.parse(source)``, kept per source text: a code edit reads the same text many
    times (each primitive finds its anchors again). The tree is shared, so callers only
    read it, never change it (tests/test_code_edits_standalone.py checks the edits
    leave every kept tree as a fresh parse would be).

    A patch changes a few lines of a text parsed just before, so only the text from
    the first top-level statement it touches to the end is parsed again; the
    statements before it are the earlier parse's (`_reparse_tail`)."""
    tree = _reparse_tail(source)
    if tree is None:
        tree = ast.parse(source)
    if "\r" not in source and "barry_as_FLUFL" not in source:
        _RECENT_PARSES.append((source, tree))
    return tree


#: The last texts parsed and their trees: the texts a new one is most likely a patch of.
_RECENT_PARSES: "deque[tuple[str, ast.Module]]" = deque(maxlen=8)


def _common_prefix(a: str, b: str) -> int:
    """The length of the longest common prefix of ``a`` and ``b``: equal blocks of
    doubling size first, then a halving search inside the first block that differs."""
    n = min(len(a), len(b))
    lo, step = 0, 1024
    while lo < n:
        hi = min(lo + step, n)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, step * 2
    else:
        return n
    # a[:lo] == b[:lo] and a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def _reparse_tail(source: str) -> ast.Module | None:
    """``ast.parse(source)`` from the recently parsed text that ``source`` shares the
    longest beginning with, or ``None`` when that does not help.

    The module's top-level statements before the first changed line, and before any
    line that could carry into the next one, are taken from the earlier tree; the rest
    of the text is parsed on its own, behind as many blank lines as it starts after, so
    every line and column is what the whole parse gives. A top-level statement starts
    at column 0 with nothing open (no bracket, string, indented block or backslash
    continuation), so the tokens and tree of what follows do not depend on the lines
    before it. Anything unusual (a ``\\r``, a parse error, a backslash before the cut,
    a future import that changes the grammar) parses the whole text instead."""
    if not _RECENT_PARSES or "\r" in source or "barry_as_FLUFL" in source:
        return None
    same, base, tree = max(((_common_prefix(base, source), base, tree)
                            for base, tree in reversed(_RECENT_PARSES)), key=lambda c: c[0])
    cut = _tail_cut(base, tree, same)
    if cut is None:
        return None
    offset, line, index = cut
    try:
        tail = ast.parse("\n" * (line - 1) + source[offset:])
    except Exception:  # noqa: BLE001 - the whole parse says what is wrong
        return None
    return ast.Module(body=[*tree.body[:index], *tail.body], type_ignores=[])


def _tail_cut(base: str, tree: ast.Module, same: int) -> tuple[int, int, int] | None:
    """Where the part to parse again starts: ``(offset, line, statement index)`` of the
    last top-level statement of ``tree`` that starts at or before the line of ``base``
    holding offset ``same`` (its first change) and can be cut at, or ``None``. Line 1 is
    no cut (all is parsed). Only ``\\n`` ends a line, as for the parser (no ``\\r``
    here; a form feed or ``\\u2028`` in a string is no line end)."""
    # Line offsets, found backwards from the changed line (statements are visited last
    # first, so the lines asked for only go back).
    at_line = base.count("\n", 0, same) + 1
    at = base.rfind("\n", 0, same) + 1

    def offset_of(line: int) -> int:
        nonlocal at_line, at
        while at_line > line:
            at = base.rfind("\n", 0, at - 1) + 1
            at_line -= 1
        return at

    body = tree.body
    first_changed = at_line
    for index in range(len(body) - 1, 0, -1):
        stmt = body[index]
        line = min([stmt.lineno, *(d.lineno for d in getattr(stmt, "decorator_list", ()))])
        if line > first_changed or line <= 1:
            continue
        prev_end = body[index - 1].end_lineno or body[index - 1].lineno
        if prev_end >= line:
            continue  # ``a = 1; b = 2``: two statements on one line
        offset = offset_of(line)
        # The statement's first line starts it, at column 0 (a decorator's ``@``).
        head = base[offset:offset + 1]
        decorated = line != stmt.lineno
        if (decorated and head != "@") or (not decorated and (
                stmt.col_offset != 0 or not head or head.isspace())):
            continue
        # No line between the two statements continues onto the next (``\\``).
        if any(gap.endswith("\\") for gap in base[offset_of(prev_end):offset].split("\n")):
            continue
        return offset, line, index
    return None


@functools.lru_cache(maxsize=1024)
def _has_bare_name(source: str, name: str) -> bool:
    """True when *name* is importable as a bare name in *source*.

    Checks ``from ... import ..., name, ...`` and ``import name``.  Also
    matches ``from refactory_dsh import nn`` when the rendered code uses bare
    ``Graph``/``Node``/``Knob`` — but those come through ``nn.Graph``, not
    bare ``Graph``, so this returns False and the import is added.
    """
    tree = parse_source(source)
    for node in _module_level(tree.body):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound == name:
                    return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound == name:
                    return True
    return False


def _module_level(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """The statements that run when the module is imported: the module body and the
    blocks of its top-level ``if``/``try``, never a function's or class's body (an
    import there binds a local name only) nor an ``if TYPE_CHECKING:`` block."""
    for stmt in body:
        yield stmt
        if isinstance(stmt, ast.If):
            test = stmt.test
            if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"):
                yield from _module_level(stmt.orelse)
                continue
            yield from _module_level(stmt.body)
            yield from _module_level(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            for block in (stmt.body, stmt.orelse, stmt.finalbody,
                          *(h.body for h in stmt.handlers)):
                yield from _module_level(block)


def _ensure_imports(source: str, needed: dict[str, str]) -> str:
    """Add import lines for names not already importable as bare names."""
    missing_lines: list[str] = []
    seen: set[str] = set()
    for name, import_line in needed.items():
        if not _has_bare_name(source, name) and import_line not in seen:
            missing_lines.append(import_line)
            seen.add(import_line)
    if not missing_lines:
        return source
    tree = parse_source(source)
    last_import_line = 0
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = node.end_lineno or node.lineno
            if end > last_import_line:
                last_import_line = end
    lines = source.splitlines(keepends=True)
    insert_pos = last_import_line
    block = "".join(missing_lines)
    before = "".join(lines[:insert_pos])
    after = "".join(lines[insert_pos:])
    if before and not before.endswith("\n"):
        before += "\n"
    return before + block + after


# ── public API ────────────────────────────────────────────────────────────


def render_build(state: dict[str, Any]) -> str:
    """Render the graph portion of a state dict as a ``build()`` method.

    The start node is added first so ``Graph``'s auto-start picks it up.
    Non-default fields only, in declaration order.
    """
    graph_state = state["graph"]
    graph = Graph.from_state(graph_state)
    start = graph_state.get("start", "")

    lines: list[str] = [
        "    def build(self) -> Graph:",
        "        graph = Graph()",
    ]

    ordered = _flow_order(graph, start)
    for node_id in ordered:
        lines.append(_render_node_add(graph.nodes[node_id]))

    if not start and graph.nodes:
        lines.append('        graph.start = ""')

    node_pos = {nid: i for i, nid in enumerate(ordered)}
    for edge in sorted(graph.edges,
                       key=lambda e: (node_pos.get(e.source, len(ordered)),
                                      e.key())):
        lines.append(_render_connect(edge))

    lines.append("        return graph")
    return "\n".join(lines)


def render_declare(
    state: dict[str, Any],
    *,
    defaults: str = "values",
) -> str:
    """Render the knobs portion of a state dict as a ``declare()`` class method.

    *defaults* controls what becomes the rendered ``Knob`` default:

    * ``"values"`` (the default): the knob's current *value* becomes the
      default, so the rendered class reproduces the exact same state.
      This is what ``adopt`` wants.
    * ``"original"``: the knob's ``spec.default`` is kept as the default,
      and the current value is left as-is.  This is what ``graph-op``'s
      in-place edits want, so the author's declared defaults survive.
    """
    if defaults not in ("values", "original"):
        raise ValueError(f"defaults must be 'values' or 'original', got {defaults!r}")
    knobs = state.get("knobs") or {}
    if not knobs:
        return (
            "    @classmethod\n"
            "    def declare(cls) -> dict[str, Knob]:\n"
            "        return {}"
        )

    lines: list[str] = [
        "    @classmethod",
        "    def declare(cls) -> dict[str, Knob]:",
        "        return {",
    ]
    for name in sorted(knobs):
        entry = knobs[name]
        spec = entry.get("spec", {})
        if defaults == "values":
            value = entry.get("value", spec.get("default"))
        else:
            value = spec.get("default")
        prefix = f"            {name!r}: "
        knob_str = _render_knob(spec, value, line_budget=100 - len(prefix) - 1)
        lines.append(f"{prefix}{knob_str},")
    lines.append("        }")
    return "\n".join(lines)


def replace_build(source: str, class_name: str, new_build: str) -> str:
    """Replace ``build()`` in the class *class_name* with *new_build*.

    Everything outside the method is preserved byte-for-byte.
    *class_name* is the Python class name (e.g. ``RandomWalk``), not the
    mode's ``name`` attribute.  Missing ``Graph`` / ``Node`` imports are added.
    """
    source = _ensure_imports(source, {"Graph": _GRAPH_IMPORT, "Node": _GRAPH_IMPORT})
    return _replace_method(source, class_name, "build", new_build)


def replace_declare(source: str, class_name: str, new_declare: str) -> str:
    """Replace ``declare()`` in the class *class_name* with *new_declare*.

    Missing ``Knob`` import is added.
    """
    source = _ensure_imports(source, {"Knob": _KNOB_IMPORT})
    return _replace_method(source, class_name, "declare", new_declare)


def add_knob_to_declare(source: str, class_name: str, knob_name: str,
                        knob: Knob) -> str:
    """Add a knob entry to *class_name*'s ``declare()`` return dict.

    If ``declare()`` does not exist, it is created.  If the knob already
    exists, the source is returned unchanged.
    """
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise ValueError(f"class {class_name!r} not found")
    method = _find_method(cls, "declare")
    if method is None:
        rendered = _render_knob(knob.spec(), knob.default)
        new_declare = (
            "    @classmethod\n"
            "    def declare(cls) -> dict[str, Knob]:\n"
            f"        return {{\n"
            f"            {knob_name!r}: {rendered},\n"
            f"        }}"
        )
        return _insert_method(source, cls, new_declare)
    if isinstance(_find_return_dict(method), ast.Name):
        # A ``var.pop(name)`` left by an earlier removal would undo the knob again.
        dropped = drop_knob_stmts(source, class_name, knob_name)
        if dropped != source:
            return add_knob_to_declare(dropped, class_name, knob_name, knob)
    if _knob_exists_in_declare(method, knob_name):
        return source
    ret = _find_return_dict(method)
    if ret is not None and not isinstance(ret, (ast.Dict, ast.Name)):
        # Any other expression (a comprehension, a call, a merge): the new knob is
        # added around it, ``{**(expr), name: Knob(...)}``, so whatever the author
        # wrote still builds the rest.
        return _wrap_return(source, ret, lambda expr: (
            f"{{**({expr}), {knob_name!r}: {_render_knob(knob.spec(), knob.default)}}}"))
    source_lines = source.splitlines(keepends=True)
    start_line = method.lineno - 1
    end_line = method.end_lineno or len(source_lines)
    # declare() returns a variable — insert ``var[knob] = Knob(...)``
    # before the return.  Must be checked FIRST because a method that
    # returns a Name may still contain ``}`` from other dict literals.
    if ret is not None and isinstance(ret, ast.Name):
        for i in range(end_line - 1, start_line - 1, -1):
            line = source_lines[i]
            if line.lstrip().startswith("return "):
                leading_ws = line[: len(line) - len(line.lstrip())]
                prefix_len = len(leading_ws) + len(ret.id) + 2 + len(repr(knob_name)) + 4
                rendered = _render_knob(knob.spec(), knob.default,
                                        line_budget=100 - prefix_len - 1)
                update_line = f"{leading_ws}{ret.id}[{knob_name!r}] = {rendered}\n"
                source_lines.insert(i, update_line)
                return "".join(source_lines)
    if isinstance(ret, ast.Dict):
        # Placed by the dict's own syntax tree, never by scanning text for a brace: the
        # entry goes right after the last value (or inside an empty ``{}``), so any
        # layout -- one line, many, a ``**`` merge, nested calls -- stays valid.
        if ret.values:
            last = ret.values[-1]
            line_text = source_lines[(ret.keys[-1] or last).lineno - 1]
            indent = line_text[: len(line_text) - len(line_text.lstrip())]
            multi = (ret.end_lineno or ret.lineno) > ret.lineno
            rendered = _render_knob(knob.spec(), knob.default,
                                    line_budget=100 - len(indent) - len(repr(knob_name)) - 3)
            entry = (f",\n{indent}{knob_name!r}: {rendered}" if multi
                     else f", {knob_name!r}: {rendered}")
            at = value_end(source, last)  # after any ``)`` the value is written in
            return source[:at] + entry + source[at:]
        rendered = _render_knob(knob.spec(), knob.default)
        return _insert_at(source, ret.lineno, ret.col_offset + 1,
                          f"{knob_name!r}: {rendered}")
    return source



def _knob_stmts(method: ast.FunctionDef, var: str, knob_name: str) -> list[ast.stmt]:
    """The top-level statements of ``method`` that set ``var[knob_name] = ...`` or call
    ``var.pop(knob_name, ...)``: the lines a later add or remove of that knob replaces."""
    found: list[ast.stmt] = []
    for stmt in method.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Subscript)
                and isinstance(stmt.targets[0].value, ast.Name)
                and stmt.targets[0].value.id == var
                and isinstance(stmt.targets[0].slice, ast.Constant)
                and stmt.targets[0].slice.value == knob_name):
            found.append(stmt)
        elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
              and isinstance(stmt.value.func, ast.Attribute)
              and stmt.value.func.attr == "pop"
              and isinstance(stmt.value.func.value, ast.Name)
              and stmt.value.func.value.id == var
              and stmt.value.args and isinstance(stmt.value.args[0], ast.Constant)
              and stmt.value.args[0].value == knob_name):
            found.append(stmt)
    return found


def drop_knob_stmts(source: str, class_name: str, knob_name: str) -> str:
    """``source`` without the whole-line ``var[knob_name] = ...`` / ``var.pop(knob_name)``
    statements of a ``declare()`` that returns a variable, so a knob removed and then
    added again (or added and then removed) ends as one statement, never an assignment
    that a later ``pop`` silently undoes."""
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    method = _find_method(cls, "declare") if cls is not None else None
    if method is None:
        return source
    ret = _find_return_dict(method)
    if not isinstance(ret, ast.Name):
        return source
    lines = source.splitlines(keepends=True)
    for stmt in sorted(_knob_stmts(method, ret.id, knob_name),
                       key=lambda s: s.lineno, reverse=True):
        del lines[stmt.lineno - 1:(stmt.end_lineno or stmt.lineno)]
    return "".join(lines)



def value_end(source: str, value: ast.expr) -> int:
    """The character offset just past ``value`` as written, with the closing parentheses
    it is written in (``**(expr)``, ``(2)``): between a dict value's end and the comma or
    brace after it only whitespace and ``)`` can come."""
    lines = source.splitlines(keepends=True)
    line = (value.end_lineno or value.lineno) - 1
    at = sum(len(lines[i]) for i in range(line)) + len(
        lines[line].encode()[: value.end_col_offset or 0].decode())
    scan = at
    while scan < len(source) and (source[scan].isspace() or source[scan] == ")"):
        if source[scan] == ")":
            at = scan + 1
        scan += 1
    return at


def _insert_at(source: str, lineno: int, col_offset: int, text: str) -> str:
    """``source`` with ``text`` inserted at an AST position (1-based line, byte column)."""
    lines = source.splitlines(keepends=True)
    col = len(lines[lineno - 1].encode()[:col_offset].decode())
    at = sum(len(lines[i]) for i in range(lineno - 1)) + col
    return source[:at] + text + source[at:]


def _wrap_return(source: str, ret: ast.expr, wrap: Any) -> str:
    """``source`` with the expression ``ret`` replaced by ``wrap(its text)``."""
    lines = source.splitlines(keepends=True)
    encoded = [line.encode() for line in lines]
    start = sum(len(lines[i]) for i in range(ret.lineno - 1)) + len(
        encoded[ret.lineno - 1][: ret.col_offset].decode())
    end_line = (ret.end_lineno or ret.lineno) - 1
    end = sum(len(lines[i]) for i in range(end_line)) + len(
        encoded[end_line][: ret.end_col_offset or 0].decode())
    return source[:start] + wrap(source[start:end]) + source[end:]


def remove_knob_around_return(source: str, class_name: str, knob_name: str) -> str | None:
    """``source`` with ``knob_name`` filtered out of ``declare()``'s returned dict, for a
    knob that is not one literal entry of it (made by a comprehension, a call, a ``**``
    merge): ``{k: v for k, v in (expr).items() if k != name}``. ``None`` when declare()
    returns a variable (the caller pops from it instead)."""
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    method = _find_method(cls, "declare") if cls is not None else None
    ret = _find_return_dict(method) if method is not None else None
    if ret is None or isinstance(ret, ast.Name):
        return None
    return _wrap_return(source, ret, lambda expr: (
        f"{{_k: _v for _k, _v in ({expr}).items() if _k != {knob_name!r}}}"))


# ── rendering helpers ─────────────────────────────────────────────────────


def _flow_order(graph: Graph, start: str) -> list[str]:
    """Node ids in flow order: start first, DFS along edges, remaining by id.

    Data-node subgraphs and fork targets are visited before the continuation
    edge, so a subgraph's entry-to-exit block stays together.
    """
    if not start or start not in graph.nodes:
        return sorted(graph.nodes)

    ordered: list[str] = []
    visited: set[str] = set()
    stack: list[str] = [start]

    while stack:
        node_id = stack.pop()
        if node_id in visited or node_id not in graph.nodes:
            continue
        visited.add(node_id)
        ordered.append(node_id)

        node = graph.nodes[node_id]
        successors: list[str] = []
        seen_succ: set[str] = set()

        def _add(nid: str) -> None:
            if nid not in seen_succ:
                successors.append(nid)
                seen_succ.add(nid)

        if node.kind == "data" and node.subgraph_entry:
            _add(node.subgraph_entry)

        if node.kind == "fork":
            for t in node.targets:
                _add(t)

        for edge in sorted(graph.out_edges(node_id),
                           key=lambda e: (e.target, e.condition or "")):
            _add(edge.target)

        for s in reversed(successors):
            if s not in visited:
                stack.append(s)

    for nid in sorted(graph.nodes):
        if nid not in visited:
            ordered.append(nid)

    return ordered


_WRAP_WIDTH = 88
_ARG_INDENT = "            "
_VAL_INDENT = "                "


def _split_for_concat(s: str, target_chars: int) -> list[str]:
    """Split a string into chunks for implicit concatenation.

    Prefers splitting after ``\\n``, then after a space.
    """
    if len(s) <= target_chars:
        return [s]

    chunks: list[str] = []
    pos = 0
    while pos < len(s):
        if len(s) - pos <= target_chars:
            chunks.append(s[pos:])
            break
        end = pos + target_chars
        segment = s[pos:end]
        nl = segment.rfind("\n")
        if nl >= 0:
            chunks.append(s[pos : pos + nl + 1])
            pos += nl + 1
            continue
        sp = segment.rfind(" ")
        if sp > 0:
            chunks.append(s[pos : pos + sp + 1])
            pos += sp + 1
            continue
        chunks.append(s[pos:end])
        pos = end
    return chunks


def _wrap_string(s: str) -> str:
    """Render a long string using implicit concatenation inside parens."""
    target = _WRAP_WIDTH - len(_VAL_INDENT) - 2
    chunks = _split_for_concat(s, target)
    if len(chunks) <= 1:
        return repr(s)
    lines = ["("]
    for chunk in chunks:
        lines.append(f"{_VAL_INDENT}{repr(chunk)}")
    lines.append(f"{_ARG_INDENT})")
    return "\n".join(lines)


def _wrap_tuple(t: tuple) -> str:
    """Render a long tuple across multiple lines, packing elements."""
    if not t:
        return "()"
    if len(t) == 1:
        return f"({_render_value(t[0])},)"
    elements = [_render_value(v) for v in t]
    avail = _WRAP_WIDTH - len(_VAL_INDENT)
    result_lines: list[str] = ["("]
    current: list[str] = []
    used = 0
    for elem in elements:
        cost = len(elem) + (2 if current else 0)
        if current and used + cost + 1 > avail:
            result_lines.append(f"{_VAL_INDENT}{', '.join(current)},")
            current = [elem]
            used = len(elem)
        else:
            current.append(elem)
            used += cost
    if current:
        result_lines.append(f"{_VAL_INDENT}{', '.join(current)},")
    result_lines.append(f"{_ARG_INDENT})")
    return "\n".join(result_lines)


def _wrap_dict(d: dict) -> str:
    """Render a long dict across multiple lines."""
    if not d:
        return "{}"
    pairs = [f"{_render_value(k)}: {_render_value(v)}" for k, v in d.items()]
    result_lines: list[str] = ["{"]
    for pair in pairs:
        result_lines.append(f"{_VAL_INDENT}{pair},")
    result_lines.append(f"{_ARG_INDENT}}}")
    return "\n".join(result_lines)


def _render_node_add(node: Node, *, graph_var: str = "graph",
                     indent: str = "        ") -> str:
    entries: list[tuple[str | None, Any]] = [
        (None, node.id),
        (None, node.kind),
    ]
    for fname in _NODE_FIELD_ORDER:
        if fname in ("id", "kind"):
            continue
        value = getattr(node, fname)
        default = _NODE_FIELD_DEFAULTS.get(fname)
        if value == default:
            continue
        entries.append((fname, value))

    parts = [
        f"{name}={_render_value(val)}" if name else repr(val)
        for name, val in entries
    ]
    joined = ", ".join(parts)
    single_line = f"{indent}{graph_var}.add(Node({joined}))"
    if len(single_line) <= 100:
        return single_line

    arg_indent = indent + "    "
    threshold = _WRAP_WIDTH - len(arg_indent)
    wrapped: list[str] = []
    for (name, val), part in zip(entries, parts):
        if len(part) <= threshold:
            wrapped.append(part)
        elif name and isinstance(val, str):
            wrapped.append(f"{name}={_wrap_string(val)}")
        elif name and isinstance(val, tuple):
            wrapped.append(f"{name}={_wrap_tuple(val)}")
        elif name and isinstance(val, dict):
            wrapped.append(f"{name}={_wrap_dict(val)}")
        else:
            wrapped.append(part)

    return (
        f"{indent}{graph_var}.add(Node(\n{arg_indent}"
        + f",\n{arg_indent}".join(wrapped)
        + f",\n{indent}))"
    )


def _render_connect(edge: Edge, *, graph_var: str = "graph",
                    indent: str = "        ") -> str:
    if edge.condition:
        return f"{indent}{graph_var}.connect({edge.source!r}, {edge.target!r}, condition={edge.condition!r})"
    return f"{indent}{graph_var}.connect({edge.source!r}, {edge.target!r})"


def _render_value(value: Any) -> str:
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, bool):
        return repr(value)
    if isinstance(value, float):
        if value != value:
            return "float('nan')"
        if value == float("inf"):
            return "float('inf')"
        if value == float("-inf"):
            return "float('-inf')"
        return repr(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, tuple):
        if not value:
            return "()"
        if len(value) == 1:
            return f"({_render_value(value[0])},)"
        return "(" + ", ".join(_render_value(v) for v in value) + ")"
    if isinstance(value, list):
        if not value:
            return "[]"
        # Check if items are complex (dicts/lists) for multi-line
        if any(isinstance(v, (dict, list)) for v in value):
            inner = ", ".join(_render_value(v) for v in value)
            return f"[{inner}]"
        return "[" + ", ".join(_render_value(v) for v in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        pairs = ", ".join(
            f"{_render_value(k)}: {_render_value(v)}" for k, v in value.items()
        )
        return "{" + pairs + "}"
    if value is None:
        return "None"
    return repr(value)


_KNOB_ARG_INDENT = "                "


def _render_knob(spec: dict[str, Any], value: Any,
                 line_budget: int = _WRAP_WIDTH) -> str:
    """Render a Knob constructor call with *value* as the default."""
    parts = _knob_parts(spec, value)
    single = f"Knob({', '.join(parts)})"
    if len(single) <= line_budget:
        return single
    return (
        f"Knob(\n{_KNOB_ARG_INDENT}"
        + f",\n{_KNOB_ARG_INDENT}".join(parts)
        + f",\n{_ARG_INDENT})"
    )


def _knob_parts(spec: dict[str, Any], value: Any) -> list[str]:
    """Build the argument list for a Knob(...) call."""
    if isinstance(value, str):
        parts: list[str] = [_wrap_string(value)]
    else:
        parts = [_render_value(value)]
    kind = spec.get("kind", "float")
    parts.append(repr(kind))
    lo = spec.get("lo")
    hi = spec.get("hi")
    if lo is not None:
        parts.append(f"lo={_render_value(lo)}")
    if hi is not None:
        parts.append(f"hi={_render_value(hi)}")
    enum_vals = tuple(spec.get("enum") or ())
    if enum_vals:
        parts.append(f"enum={_render_value(enum_vals)}")
    str_values = tuple(spec.get("values") or ())
    if str_values:
        parts.append(f"values={_wrap_tuple(str_values)}")
    if spec.get("frozen"):
        parts.append("frozen=True")
    desc = spec.get("description", "")
    if desc:
        parts.append(f"description={_wrap_string(desc)}")
    if spec.get("required"):
        parts.append("required=True")
    return parts


# ── AST helpers ──────────────────────────────────────────────────────────


def _knob_exists_in_declare(method: ast.FunctionDef, knob_name: str) -> bool:
    """Check via AST whether *knob_name* is a key in declare's return dict."""
    ret = _find_return_dict(method)
    if ret is None:
        return False
    if isinstance(ret, ast.Dict):
        for key in ret.keys:
            if isinstance(key, ast.Constant) and key.value == knob_name:
                return True
    if isinstance(ret, ast.Name):
        for stmt in method.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Subscript)):
                sub = stmt.targets[0]
                if (isinstance(sub.value, ast.Name) and sub.value.id == ret.id
                        and isinstance(sub.slice, ast.Constant)
                        and sub.slice.value == knob_name):
                    return True
    return False


def _find_return_dict(method: ast.FunctionDef) -> ast.expr | None:
    """Find the dict (or dict comp) in declare's return statement."""
    for node in ast.walk(method):
        if isinstance(node, ast.Return) and node.value is not None:
            return node.value
    return None


# ── AST-located method replacement ────────────────────────────────────────


def _replace_method(source: str, class_name: str, method_name: str,
                    new_source: str) -> str:
    tree = parse_source(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise ValueError(f"class {class_name!r} not found")
    method = _find_method(cls, method_name)
    if method is None:
        raise ValueError(f"{class_name}.{method_name}() not found")

    source_lines = source.splitlines(keepends=True)

    start = method.lineno - 1
    for dec in method.decorator_list:
        if dec.lineno - 1 < start:
            start = dec.lineno - 1

    end = method.end_lineno
    if end is None:
        end = _method_end_fallback(source_lines, method)

    before = "".join(source_lines[:start])
    after = "".join(source_lines[end:])
    return before + new_source + "\n" + after


def _insert_method(source: str, cls: ast.ClassDef, method_source: str) -> str:
    """Insert a method at the end of a class body."""
    source_lines = source.splitlines(keepends=True)
    end = cls.end_lineno or len(source_lines)
    cls_indent = cls.col_offset
    body_indent = " " * (cls_indent + 4)
    if method_source.startswith("    ") and cls_indent != 0:
        dedented = "\n".join(
            body_indent + line.lstrip() if line.strip() else line
            for line in method_source.splitlines()
        )
        method_source = dedented
    before = "".join(source_lines[:end])
    after = "".join(source_lines[end:])
    return before + "\n" + method_source + "\n" + after


def _find_class(tree: ast.Module, class_name: str) -> ast.ClassDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    return None


def _find_method(cls: ast.ClassDef, name: str) -> ast.FunctionDef | None:
    for item in cls.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return item
    return None


def _method_end_fallback(source_lines: list[str], func: ast.FunctionDef) -> int:
    start_indent = len(source_lines[func.lineno - 1]) - len(
        source_lines[func.lineno - 1].lstrip()
    )
    for i in range(func.lineno, len(source_lines)):
        line = source_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= start_indent and i > func.lineno:
            return i
    return len(source_lines)


# ── chain-aware rendering ────────────────────────────────────────────────


def render_chain_build(
    state: dict[str, Any],
    components: list[dict[str, Any]],
    chain_level_nodes: list[dict[str, Any]],
    chain_level_edges: list[dict[str, Any]],
    component_modes_kwarg: str = "",
) -> str:
    """Render ``build()`` for a chain mode.

    *components* is ``[{"name": ..., "mode_id": ..., "knobs": {...}, "wire": {...}}]``.
    *chain_level_nodes* is ``[node.to_state()]`` for chain-level nodes.
    *chain_level_edges* is ``[{"source": ..., "target": ..., "condition": ...}]``.
    *component_modes_kwarg* is an optional dict expression for the ``compile(component_modes=...)``
    argument, used only in tests.
    """
    indent = "        "
    lines: list[str] = [
        "    def build(self) -> Graph:",
        f"{indent}chain = Chain(self)",
    ]

    for comp in components:
        parts = [repr(comp["name"]), repr(comp["mode_id"])]
        knobs = comp.get("knobs") or {}
        if knobs:
            parts.append(f"knobs={_render_value(knobs)}")
        wire = comp.get("wire") or {}
        if wire:
            parts.append(f"wire={_render_value(wire)}")
        args = ", ".join(parts)
        line = f"{indent}chain.add(Component({args}))"
        if len(line) <= 100:
            lines.append(line)
        else:
            arg_indent = indent + "    "
            lines.append(f"{indent}chain.add(Component(")
            for i, part in enumerate(parts):
                comma = "," if i < len(parts) - 1 else ","
                lines.append(f"{arg_indent}{part}{comma}")
            lines.append(f"{indent}))")

    for ns in chain_level_nodes:
        node = Node.from_state(ns)
        lines.append(_render_node_add(node, graph_var="chain", indent=indent))

    for edge_state in chain_level_edges:
        edge = Edge(edge_state["source"], edge_state["target"],
                    edge_state.get("condition"))
        lines.append(_render_connect(edge, graph_var="chain", indent=indent))

    if component_modes_kwarg:
        lines.append(f"{indent}return chain.compile(component_modes={component_modes_kwarg})")
    else:
        lines.append(f"{indent}return chain.compile()")
    return "\n".join(lines)
