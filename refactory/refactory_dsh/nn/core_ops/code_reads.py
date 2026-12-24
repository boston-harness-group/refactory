"""What a code step's code takes in, read from its syntax tree: the names it gets from
``inp['files']`` and ``inp['facts']``, and the files it opens by name. A name in a comment,
a docstring, a message or the result it returns is not one it takes in."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import lru_cache

#: The two collections ``main(inp)`` is handed, by the kind of name each holds.
_COLLECTIONS = {"files": "file", "facts": "fact"}
#: The dict methods that take one name out of a collection.
_ONE_NAME = ("get", "pop", "__getitem__", "__contains__")


@dataclass(frozen=True)
class CodeReads:
    """``named``: the ``(kind, name)`` pairs the code takes from its input by name.
    ``whole``: the kinds whose collection it uses whole (iterated, passed on, read by a
    computed name), so every declared name of that kind may reach it. ``opened``: the
    string literals it passes to a call or joins into a path (``open('a.txt')``,
    ``load_workbook('a.xlsx')``, ``Path('a.txt')``)."""
    named: frozenset[tuple[str, str]] = frozenset()
    whole: frozenset[str] = frozenset()
    opened: frozenset[str] = frozenset()

    def takes(self, kind: str, name: str) -> bool:
        """Whether the code takes in the ``kind`` (``fact`` or ``file``) called ``name``."""
        return ((kind, name) in self.named or kind in self.whole
                or (kind == "file" and name in self.opened))


@dataclass
class _Found:
    named: set[tuple[str, str]] = field(default_factory=set)
    whole: set[str] = field(default_factory=set)
    opened: set[str] = field(default_factory=set)


def _text(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _inputs(tree: ast.AST) -> set[str]:
    """The names the input goes by: the first parameter of each ``main``, else ``inp``."""
    names = {fn.args.args[0].arg for fn in ast.walk(tree)
             if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == "main"
             and fn.args.args}
    return names or {"inp"}


def _collection(node: ast.AST, inputs: set[str], aliases: dict[str, str]) -> str | None:
    """The kind of the collection ``node`` is: ``inp['files']``, ``inp.files``,
    ``inp.get('files', ...)``, a name assigned one of those, or one of those ``or`` a
    default."""
    if isinstance(node, ast.Name):
        return aliases.get(node.id)
    if isinstance(node, ast.Subscript) and _is_input(node.value, inputs):
        return _COLLECTIONS.get(_text(node.slice) or "")
    if isinstance(node, ast.Attribute) and _is_input(node.value, inputs):
        return _COLLECTIONS.get(node.attr)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr == "get" and _is_input(node.func.value, inputs) and node.args:
        return _COLLECTIONS.get(_text(node.args[0]) or "")
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return _collection(node.values[0], inputs, aliases)
    return None


def _is_input(node: ast.AST, inputs: set[str]) -> bool:
    return isinstance(node, ast.Name) and node.id in inputs


@lru_cache(maxsize=256)
def code_reads(code: str) -> CodeReads | None:
    """What ``code`` takes in (`CodeReads`); None when it is not Python that parses (its
    own check refuses it, `validate.code_issues`)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    inputs = _inputs(tree)
    aliases: dict[str, str] = {}
    for _ in range(2):  # a name assigned a name assigned a collection
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name):
                kind = _collection(node.value, inputs, aliases)
                if kind:
                    aliases[node.targets[0].id] = kind
    found = _Found()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            continue
        parent = parents.get(node)
        kind = _collection(node, inputs, aliases)
        if kind:
            _use(found, kind, node, parent, parents)
        elif _is_input(node, inputs) and _collection(parent, inputs, aliases) is None \
                and not _one_key(node, parent, parents):
            found.whole.update(_COLLECTIONS.values())  # the whole input, passed on or dumped
        if isinstance(node, ast.Call):
            for arg in (*node.args, *(k.value for k in node.keywords)):
                if _text(arg) is not None:
                    found.opened.add(arg.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            found.opened.update(t for t in (_text(node.left), _text(node.right)) if t is not None)
    return CodeReads(frozenset(found.named), frozenset(found.whole), frozenset(found.opened))


def _one_key(node: ast.AST, parent: ast.AST | None, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether ``node`` (the input) is only asked for one key: ``inp['x']``, ``inp.x``,
    ``inp.get('x')``."""
    if isinstance(parent, ast.Subscript) and parent.value is node:
        return _text(parent.slice) is not None
    if isinstance(parent, ast.Attribute) and parent.value is node:
        call = parents.get(parent)
        if parent.attr == "get":
            return isinstance(call, ast.Call) and call.func is parent and bool(call.args) \
                and _text(call.args[0]) is not None
        return not (isinstance(call, ast.Call) and call.func is parent)
    return False


def _use(found: _Found, kind: str, node: ast.AST, parent: ast.AST | None,
         parents: dict[ast.AST, ast.AST]) -> None:
    """Record how a collection of ``kind`` is used where ``node`` stands: one name taken
    out of it, or the whole of it."""
    if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.Or) \
            and parent.values[0] is node:
        return  # ``inp.get('files') or {}``: judged where the whole expression stands
    if isinstance(parent, ast.Assign) and parent.value is node and len(parent.targets) == 1 \
            and isinstance(parent.targets[0], ast.Name):
        return  # a name for it: judged where the name is used
    if isinstance(parent, ast.Subscript) and parent.value is node:
        name = _text(parent.slice)
        if name is not None:
            if isinstance(parent.ctx, ast.Load):
                found.named.add((kind, name))
            return
    if isinstance(parent, ast.Attribute) and parent.value is node and parent.attr in _ONE_NAME:
        call = parents.get(parent)
        if isinstance(call, ast.Call) and call.func is parent and call.args:
            name = _text(call.args[0])
            if name is not None:
                found.named.add((kind, name))
                return
    if isinstance(parent, ast.Compare) and node in parent.comparators \
            and all(isinstance(op, (ast.In, ast.NotIn)) for op in parent.ops):
        name = _text(parent.left)
        if name is not None:
            found.named.add((kind, name))
            return
    found.whole.add(kind)
