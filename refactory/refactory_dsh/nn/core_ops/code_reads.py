"""What a code step's code takes in, read from its syntax tree: the names it gets from
``inp['files']`` and ``inp['facts']``, and the files it opens by name. A name in a comment,
a docstring, a message, a call that does not open it or the result it returns is not one
it takes in."""
from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any, Callable, Collection, Mapping

#: The two collections ``main(inp)`` is handed, by the kind of name each holds.
_COLLECTIONS = {"files": "file", "facts": "fact"}
#: The dict methods that take one name out of a collection.
_ONE_NAME = ("get", "pop", "__getitem__", "__contains__")
#: The dict methods that take everything out of a collection.
_EVERY_NAME = ("values", "items")
#: A call opens the file its first argument names when one of the words of its name
#: (split on ``_`` and ``.``) is one of these: ``open``, ``tarfile.open``,
#: ``openpyxl.load_workbook``, ``json.load``, ``yaml.safe_load``, ``pd.read_csv``,
#: ``Path.read_text``. A name that only contains one (``download``, ``Thread``,
#: ``json.loads``) does not.
_OPENERS = ("open", "load", "read")
#: Calls that open the file their first argument names though no word of theirs says so.
_OPENER_NAMES = ("ZipFile", "TarFile", "loadtxt")
#: A path built from a string (``Path('a.txt')``) is opened when one of these is called on it.
_PATH_TYPES = ("Path", "PurePath", "PosixPath")


@dataclass(frozen=True)
class CodeReads:
    """``named``: the ``(kind, name)`` pairs the code takes from its input by name.
    ``whole``: the kinds whose collection it reads whole (iterated, its values or items
    taken, handed to a call), so every declared name of that kind reaches it.
    ``opened``: the string literals it opens or loads (``open('a.txt')``,
    ``load_workbook('a.xlsx')``, ``Path('a.txt').read_text()``). ``dynamic``: the kinds it
    takes by a name computed at run time: which names those are cannot be told, so none
    is counted."""
    named: frozenset[tuple[str, str]] = frozenset()
    whole: frozenset[str] = frozenset()
    opened: frozenset[str] = frozenset()
    dynamic: frozenset[str] = frozenset()

    def takes(self, kind: str, name: str) -> bool:
        """Whether the code takes in the ``kind`` (``fact`` or ``file``) called ``name``."""
        return ((kind, name) in self.named or kind in self.whole
                or (kind == "file" and name in self.opened))


@dataclass
class _Found:
    named: set[tuple[str, str]] = field(default_factory=set)
    whole: set[str] = field(default_factory=set)
    opened: set[str] = field(default_factory=set)
    dynamic: set[str] = field(default_factory=set)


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


def _called(node: ast.Call) -> str:
    func = node.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(
        func, ast.Attribute) else ""


def _opens(name: str) -> bool:
    return name in _OPENER_NAMES or any(
        word in _OPENERS for word in name.lower().replace(".", "_").split("_"))


def _constants(tree: ast.AST) -> dict[str, str]:
    """The names this code assigns one string literal, and nothing else: ``p = 'a.txt'``."""
    found: dict[str, set[str | None]] = {}
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
            node, (ast.AugAssign, ast.AnnAssign, ast.For)) else []
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name):
                    found.setdefault(name.id, set()).add(
                        _text(node.value) if isinstance(node, ast.Assign) and target is name
                        else None)
    return {name: next(iter(values)) for name, values in found.items()
            if len(values) == 1 and None not in values}


def _input_names(tree: ast.AST) -> set[str]:
    """`_inputs`, with every name the input is given on the way: a name assigned it
    (``data = inp``) and the parameter of a function of this code it is passed to."""
    names = _inputs(tree)
    functions = {fn.name: fn for fn in ast.walk(tree)
                 if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for _ in range(4):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name) and _is_input(node.value, names):
                names.add(node.targets[0].id)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id in functions:
                params = functions[node.func.id].args.args
                for index, arg in enumerate(node.args):
                    if _is_input(arg, names) and index < len(params):
                        names.add(params[index].arg)
    return names


@lru_cache(maxsize=256)
def code_reads(code: str) -> CodeReads | None:
    """What ``code`` takes in (`CodeReads`); None when it is not Python that parses (its
    own check refuses it, `validate.code_issues`)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    inputs = _input_names(tree)
    functions = {fn.name for fn in ast.walk(tree)
                 if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))}
    aliases: dict[str, str] = {}
    for _ in range(2):  # a name assigned a name assigned a collection
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name):
                kind = _collection(node.value, inputs, aliases)
                if kind:
                    aliases[node.targets[0].id] = kind
    found = _Found()
    constants = _constants(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            continue
        parent = parents.get(node)
        kind = _collection(node, inputs, aliases)
        if kind:
            _use(found, kind, node, parent, parents)
        elif _is_input(node, inputs) and _collection(parent, inputs, aliases) is None \
                and not _one_key(node, parent, parents) \
                and not _handed_on(node, parent, functions):
            if isinstance(parent, ast.Call) and node in (
                    *parent.args, *(k.value for k in parent.keywords)):
                # Handed whole to a call (``json.dumps(inp)``): all of it is read.
                found.whole.update(_COLLECTIONS.values())
            else:
                found.dynamic.update(_COLLECTIONS.values())  # by a key computed at run time
        if isinstance(node, ast.Call):
            _opened(found, node, constants)
    return CodeReads(frozenset(found.named), frozenset(found.whole), frozenset(found.opened),
                     frozenset(found.dynamic))


def _handed_on(node: ast.AST, parent: ast.AST | None, functions: set[str]) -> bool:
    """Whether ``node`` (the input) is only given another name here: assigned to a name,
    or passed to a function of this code (`_input_names` follows both)."""
    if isinstance(parent, ast.Assign) and parent.value is node and len(parent.targets) == 1 \
            and isinstance(parent.targets[0], ast.Name):
        return True
    return isinstance(parent, ast.Call) and node in parent.args \
        and isinstance(parent.func, ast.Name) and parent.func.id in functions


def _opened(found: _Found, call: ast.Call, constants: Mapping[str, str]) -> None:
    """Record the file ``call`` opens: the first argument of an opening call (`_opens`),
    a string literal or a name assigned one (``p = 'a.txt'; open(p)``), and the string a
    path is built from when an opening method is called on it
    (``Path('a.txt').read_text()``, ``Path('a.txt').open()``)."""
    def named(arg: ast.AST | None) -> str | None:
        return constants.get(arg.id) if isinstance(arg, ast.Name) else _text(arg)

    if not _opens(_called(call)):
        return
    first = named(call.args[0]) if call.args else None
    if first is not None:
        found.opened.add(first)
    target = call.func.value if isinstance(call.func, ast.Attribute) else None
    if isinstance(target, ast.Call) and _called(target) in _PATH_TYPES and target.args:
        built = named(target.args[0])
        if built is not None:
            found.opened.add(built)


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
    out of it, the whole of it, or a name computed at run time."""
    if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.Or) \
            and parent.values[0] is node:
        return  # ``inp.get('files') or {}``: judged where the whole expression stands
    if isinstance(parent, ast.Assign) and parent.value is node and len(parent.targets) == 1 \
            and isinstance(parent.targets[0], ast.Name):
        return  # a name for it: judged where the name is used
    if isinstance(parent, ast.Subscript) and parent.value is node:
        name = _text(parent.slice)
        if name is not None and isinstance(parent.ctx, ast.Load):
            found.named.add((kind, name))
        elif name is None:
            found.dynamic.add(kind)
        return
    if isinstance(parent, ast.Attribute) and parent.value is node:
        call = parents.get(parent)
        called = isinstance(call, ast.Call) and call.func is parent
        if called and parent.attr in _EVERY_NAME:
            found.whole.add(kind)
        elif called and parent.attr in _ONE_NAME and call.args:
            name = _text(call.args[0])
            if name is not None:
                found.named.add((kind, name))
            else:
                found.dynamic.add(kind)
        return  # another method (``keys``, ``update``) reads no value
    if isinstance(parent, ast.Compare) and node in parent.comparators \
            and all(isinstance(op, (ast.In, ast.NotIn)) for op in parent.ops):
        name = _text(parent.left)
        if name is not None:
            found.named.add((kind, name))
        else:
            found.dynamic.add(kind)
        return
    if isinstance(parent, (ast.For, ast.comprehension)) and parent.iter is node:
        found.whole.add(kind)  # every name of it, one after another
        return
    if isinstance(parent, ast.Call) and node in (*parent.args, *(k.value for k in parent.keywords)):
        found.whole.add(kind)  # handed whole to a call (``json.dumps``, ``dict``, ``str``)
        return
    found.dynamic.add(kind)


#: What a callable gets from its context (`executor.OpContext`) that opens no file.
_NO_FILE = ("facts", "knobs", "knob", "verdicts", "iteration", "attempt", "node_id", "set_fact",
            "write_text", "append_text", "write_json")
#: The context's methods that take in the one file their first argument names.
_ONE_FILE = ("read_text", "read_json", "exists")
#: Calls that look into the working directory, or start a program there, whatever their
#: first argument names.
_IN_FOLDER = ("glob", "iglob", "rglob", "iterdir", "listdir", "scandir", "walk", "cwd", "getcwd",
              "run", "Popen", "call", "check_call", "check_output", "system")


def callable_may_read(fn: Callable[..., Any], files: Collection[str]) -> bool | None:
    """Whether an op's or gate's callable takes in one of ``files`` once its node declares
    it: True when its code names one, False when its source shows it cannot (it opens no
    file, or names another one), None when that cannot be told: ``ctx.declared_reads``,
    ``ctx.workdir``, the context handed to a function, a computed name, a look into the
    working directory (`_IN_FOLDER`), a call of another plain function of its module, or a
    source that cannot be read."""
    try:
        (body,) = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
    except (OSError, TypeError, ValueError, SyntaxError):
        return None
    if not isinstance(body, ast.FunctionDef) or hasattr(fn, "__wrapped__") \
            or len(body.args.args) != 1:
        return None
    ctx, nodes = body.args.args[0].arg, list(ast.walk(body))
    if any(_text(node) in files for node in nodes):
        return True
    parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
    stored = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def opens_another(call: ast.AST | None) -> bool:
        arg = call.args[0] if isinstance(call, ast.Call) and call.args else None
        name = _text(arg)
        if isinstance(arg, ast.Name) and arg.id not in stored:
            name = fn.__globals__.get(arg.id)  # a constant of its module
        return isinstance(name, str) and not any(
            PurePosixPath(file).is_relative_to(PurePosixPath(name)) for file in files)

    for node in nodes:
        if isinstance(node, ast.Name) and node.id == ctx:
            use = parents[node]
            attr = use.attr if isinstance(use, ast.Attribute) else ""
            if attr not in _NO_FILE and not (attr in _ONE_FILE and opens_another(parents[use])):
                return None
        if isinstance(node, ast.Call):
            called = _called(node)
            if called in _IN_FOLDER or isinstance(node.func, ast.Name) \
                    and inspect.isfunction(fn.__globals__.get(called)):
                return None
            # ``read`` is of a file already opened.
            if called != "read" and _opens(called) and not opens_another(node):
                return None
    return False
