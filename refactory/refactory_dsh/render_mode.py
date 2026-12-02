"""Render a mode's state as Python source: ``build()`` and ``declare()`` methods.

The renderer is deterministic: the same state always produces the same source,
and it is lossless — every field the graph schema has is preserved.  The output
is plain ``graph.add(Node(...))`` / ``graph.connect(...)`` calls that an author
would write by hand.

``replace_build`` splices the rendered method into an existing ``mode.py``,
keeping every other byte intact (imports, other methods, helpers).  The
companion ``replace_declare`` does the same for ``declare()``.

Designed to be SHARED: the outer loop's ``adopt`` and the create stack's
``graph-op`` both use the same renderer to write mode source from a state dict.
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import MISSING, fields
from typing import Any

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

    node_pos = {nid: i for i, nid in enumerate(ordered)}
    for edge in sorted(graph.edges,
                       key=lambda e: (node_pos.get(e.source, len(ordered)),
                                      e.key())):
        lines.append(_render_connect(edge))

    lines.append("        return graph")
    return "\n".join(lines)


def render_declare(state: dict[str, Any]) -> str:
    """Render the knobs portion of a state dict as a ``declare()`` class method.

    Each knob's current *value* becomes the rendered default, so the rendered
    class produces the same state when instantiated.
    """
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
        value = entry.get("value", spec.get("default"))
        lines.append(f"            {name!r}: {_render_knob(spec, value)},")
    lines.append("        }")
    return "\n".join(lines)


def replace_build(source: str, class_name: str, new_build: str) -> str:
    """Replace ``build()`` in the class *class_name* with *new_build*.

    Everything outside the method is preserved byte-for-byte.
    *class_name* is the Python class name (e.g. ``RandomWalk``), not the
    mode's ``name`` attribute.
    """
    return _replace_method(source, class_name, "build", new_build)


def replace_declare(source: str, class_name: str, new_declare: str) -> str:
    """Replace ``declare()`` in the class *class_name* with *new_declare*."""
    return _replace_method(source, class_name, "declare", new_declare)


def add_knob_to_declare(source: str, class_name: str, knob_name: str,
                        knob: Knob) -> str:
    """Add a knob entry to *class_name*'s ``declare()`` return dict.

    If ``declare()`` does not exist, it is created.  If the knob already
    exists, the source is returned unchanged.
    """
    tree = ast.parse(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise ValueError(f"class {class_name!r} not found")
    method = _find_method(cls, "declare")
    if method is None:
        new_declare = (
            "    @classmethod\n"
            "    def declare(cls) -> dict[str, Knob]:\n"
            f"        return {{{knob_name!r}: {_render_knob(knob.spec(), knob.default)}}}"
        )
        return _insert_method(source, cls, new_declare)
    # Check if knob already exists
    source_lines = source.splitlines(keepends=True)
    method_text = "".join(source_lines[method.lineno - 1:method.end_lineno or len(source_lines)])
    if repr(knob_name) in method_text or f'"{knob_name}"' in method_text:
        return source
    # Find the closing brace of the return dict and insert before it
    start_line = method.lineno - 1
    end_line = method.end_lineno or len(source_lines)
    for i in range(end_line - 1, start_line - 1, -1):
        line = source_lines[i]
        stripped = line.rstrip()
        if stripped.endswith("}"):
            leading_ws = line[: len(line) - len(line.lstrip())]
            indent = leading_ws + "    "
            entry_line = f"{indent}{knob_name!r}: {_render_knob(knob.spec(), knob.default)},\n"
            # Single-line return dict: rewrite to multi-line
            trimmed = stripped.lstrip()
            if trimmed.startswith("return") and "{" in trimmed:
                inner = trimmed[trimmed.index("{") + 1 : trimmed.rindex("}")]
                prefix = trimmed[: trimmed.index("{")]
                parts = [f"{leading_ws}{prefix}{{\n"]
                if inner.strip():
                    parts.append(f"{indent}{inner.strip()},\n")
                parts.append(entry_line)
                parts.append(f"{leading_ws}}}\n")
                source_lines[i] = "".join(parts)
                return "".join(source_lines)
            source_lines.insert(i, entry_line)
            return "".join(source_lines)
    return source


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


def _render_node_add(node: Node) -> str:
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
    single_line = f"        graph.add(Node({joined}))"
    if len(single_line) <= 100:
        return single_line

    threshold = _WRAP_WIDTH - len(_ARG_INDENT)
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
        f"        graph.add(Node(\n{_ARG_INDENT}"
        + f",\n{_ARG_INDENT}".join(wrapped)
        + ",\n        ))"
    )


def _render_connect(edge: Edge) -> str:
    if edge.condition:
        return f"        graph.connect({edge.source!r}, {edge.target!r}, condition={edge.condition!r})"
    return f"        graph.connect({edge.source!r}, {edge.target!r})"


def _render_value(value: Any) -> str:
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, bool):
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


def _render_knob(spec: dict[str, Any], value: Any) -> str:
    """Render a Knob constructor call with *value* as the default."""
    parts = [f"{_render_value(value)}"]
    kind = spec.get("kind", "float")
    parts.append(f"{kind!r}")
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
        parts.append(f"values={_render_value(str_values)}")
    if spec.get("frozen"):
        parts.append("frozen=True")
    desc = spec.get("description", "")
    if desc:
        parts.append(f"description={desc!r}")
    if spec.get("required"):
        parts.append("required=True")
    return f"Knob({', '.join(parts)})"


# ── AST-located method replacement ────────────────────────────────────────


def _replace_method(source: str, class_name: str, method_name: str,
                    new_source: str) -> str:
    tree = ast.parse(source)
    cls = _find_class(tree, class_name)
    if cls is None:
        raise ValueError(f"class {class_name!r} not found")
    method = _find_method(cls, method_name)
    if method is None:
        raise ValueError(f"{class_name}.{method_name}() not found")

    source_lines = source.splitlines(keepends=True)

    # Find decorators above the method
    start = method.lineno - 1
    for dec in method.decorator_list:
        if dec.lineno - 1 < start:
            start = dec.lineno - 1

    end = method.end_lineno
    if end is None:
        end = _method_end_fallback(source_lines, method)
    # end is 1-indexed line number of the last line of the method

    # Preserve any decorators that belong to the method
    decorators = ""
    for dec in method.decorator_list:
        dec_start = dec.lineno - 1
        dec_end = dec.end_lineno or dec.lineno
        decorators += "".join(source_lines[dec_start:dec_end])

    before = "".join(source_lines[:start])
    after = "".join(source_lines[end:])
    return before + decorators + new_source + "\n" + after


def _insert_method(source: str, cls: ast.ClassDef, method_source: str) -> str:
    """Insert a method at the end of a class body."""
    source_lines = source.splitlines(keepends=True)
    end = cls.end_lineno or len(source_lines)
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
