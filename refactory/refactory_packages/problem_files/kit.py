"""Helpers for writing problem files: banned-import checks, a determinism prelude, cached
downloads, and running a candidate inside a harness script, sealed.

    from refactory_packages.problem_files.kit import strict_use, run_harness

Ported from Swarm Refactory's ``swarm.problems.kit``, whose names and behaviour a problem
file relies on (its benchmarks import ``strict_use``, ``run_harness``,
``DETERMINISM_PRELUDE`` and ``STRICT_RULES``). One thing differs: where the candidate runs.
Swarm starts it with its own interpreter, isolated by Linux namespaces where they exist;
here ``run_harness`` runs it under refactory's seal (`refactory_dsh.seal`: its workspace
only, no network, no home directory, no run; Seatbelt on macOS, namespaces on Linux) with
the pinned interpreter discovery-math's programs run under (Python 3.12 with numpy and
scipy, `refactory_packages.discovery_math.interpreter`), so model-written code never runs
unconfined. Where the seal cannot run, ``run_harness`` says why and runs nothing.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

#: Where ``cached_download`` keeps what it fetched.
CACHE = Path(os.environ.get("REFACTORY_PROBLEM_FILES_CACHE")
             or Path.home() / ".cache" / "refactory-problem-files")

# Modules and names a pure-computation candidate never needs: file, process and network access,
# and ways around an import check.
IO_MODULES = {"os", "sys", "io", "pathlib", "subprocess", "socket", "shutil", "importlib",
              "builtins", "ctypes", "pickle", "marshal", "glob", "tempfile", "http", "ftplib",
              "multiprocessing", "urllib.request", "asyncio", "signal", "resource", "gc",
              "inspect", "code", "codeop", "runpy", "zipimport", "pty", "fcntl", "mmap",
              "__main__", "cffi"}
IO_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
            "breakpoint", "input", "__builtins__", "__loader__", "__spec__"}


# Clocks, threads and entropy sources. Ban these (with IO_MODULES) when a search task must give
# the same answer however busy the machine is: programs then budget by iteration count, not time.
CLOCK_MODULES = {"time", "datetime", "timeit", "sched", "threading", "_thread", "concurrent",
                 "selectors", "select", "secrets", "uuid", "queue"}
CLOCK_NAMES = {"SystemRandom", "urandom", "perf_counter", "process_time", "monotonic",
               "time_ns", "getrandom"}
# Attribute names that reach a clock or entropy through an allowed module (random.SystemRandom,
# random._os, np.datetime64("now")): pass as banned_use(..., attrs=CLOCK_ATTRS).
CLOCK_ATTRS = CLOCK_NAMES | {"datetime64", "_os", "_time", "_sys", "_urandom", "_inst"}

# Modules a candidate may import under `strict_use`: computation only. Everything else (file,
# process and network access, clocks, threads, introspection, compressors) is refused.
SAFE_MODULES = frozenset({
    "math", "cmath", "random", "itertools", "functools", "collections", "heapq", "bisect",
    "array", "copy", "typing", "dataclasses", "statistics", "enum", "fractions", "decimal",
    "numbers", "string", "re", "struct", "operator", "abc", "__future__", "numpy", "scipy"})
# Submodules of allowed packages that read or write files or reach compiled code.
DENIED_SUBMODULES = frozenset({
    "numpy.ctypeslib", "numpy.f2py", "numpy.distutils", "numpy.testing", "numpy.lib.npyio",
    "numpy.lib.format", "numpy.lib.recfunctions", "scipy.io", "scipy.datasets", "scipy.misc"})
# Attribute names refused under `strict_use`, also as `from x import name`: modules that
# allowed modules re-export (dataclasses.sys, typing.warnings, enum.bltns), frame and globals
# access, file I/O, string-driven code execution, and entropy-seeded generators.
STRICT_ATTRS = CLOCK_ATTRS | {
    "sys", "os", "io", "time", "warnings", "inspect", "builtins", "bltns", "contextlib",
    "copyreg", "types", "threading", "subprocess", "shutil", "pathlib", "tempfile", "pickle",
    "socket", "platform", "ctypes", "gc", "atexit", "weakref", "importlib", "runpy", "site",
    "gi_frame", "gi_code", "cr_frame", "ag_frame", "f_back", "f_globals", "f_locals",
    "f_builtins", "f_code", "tb_frame", "tb_next", "attrgetter", "methodcaller", "modules",
    "get_type_hints", "ForwardRef", "ctypeslib", "f2py", "distutils", "testing", "npyio",
    "DataSource", "load", "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap",
    "open_memmap", "read_array", "write_array", "save", "savez", "savez_compressed", "savetxt",
    "dump", "fromregex", "load_npz", "save_npz", "datasets", "open", "system", "popen",
    "SeedSequence", "PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64", "BitGenerator",
    "format_map", "vformat", "get_field", "Formatter", "as_strided", "byte_bounds",
    # string evaluation and attribute copying (singledispatch evaluates string annotations;
    # update_wrapper copies any dunder), and routes to the unseeded generator classes
    "update_wrapper", "wraps", "singledispatch", "singledispatchmethod", "get_type_hints",
    "mro", "mtrand", "bit_generator"}
# numpy's raw-pointer protocols (a class whose __array_interface__ names an address gives a
# writable view of any memory in the process), and per-instance attribute hooks that could
# return one. Refused as names, definitions, attributes and inside strings.
RAW_MEMORY = re.compile(r"__array_(interface|struct)__|__dlpack|__getattr(ibute)?__")
STRICT_NAMES = IO_NAMES | CLOCK_NAMES | {"getattr", "setattr", "delattr", "help", "exit", "quit",
                                         "type", "__file__", "__doc__"}
# Special names a program may define or name (methods, `if __name__ == ...`, __slots__). Others,
# such as __setattr__, __init_subclass__, __set_name__, __del__, __new__, __annotations__ and
# __class_getitem__, run code at moments the harness does not control or reach introspection.
DUNDER_DEFS_OK = frozenset({
    "__init__", "__post_init__", "__call__", "__len__", "__iter__", "__next__", "__getitem__",
    "__setitem__", "__delitem__", "__contains__", "__missing__", "__repr__", "__str__",
    "__format__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__hash__",
    "__bool__", "__add__", "__radd__", "__iadd__", "__sub__", "__rsub__", "__isub__", "__mul__",
    "__rmul__", "__imul__", "__truediv__", "__rtruediv__", "__floordiv__", "__mod__",
    "__matmul__", "__pow__", "__neg__", "__pos__", "__abs__", "__and__", "__or__", "__xor__",
    "__invert__", "__lshift__", "__rshift__", "__int__", "__float__", "__index__", "__enter__",
    "__exit__", "__copy__", "__deepcopy__", "__name__", "__slots__"})
# String constants and keyword arguments that read a clock ("now" in numpy datetimes, solver
# time limits).
TIME_WORDS = frozenset({"now", "today", "time_limit", "timelimit", "timeout", "maxtime",
                        "max_time", "time_budget"})
_DUNDERS_OK = frozenset({"__init__", "__class__", "__len__", "__iter__", "__next__", "__eq__",
                         "__lt__", "__le__", "__gt__", "__ge__", "__ne__", "__hash__", "__repr__",
                         "__str__", "__getitem__", "__setitem__", "__contains__", "__call__",
                         "__add__", "__mul__", "__sub__", "__bool__", "__name__"})
_UNDERSCORE_OK = frozenset({"_replace", "_asdict", "_fields", "_make", "_field_defaults"})

# Rules text for a BRIEF, matching `strict_use` with no extra modules.
STRICT_RULES = (
    "Your program may import only: " + ", ".join(sorted(SAFE_MODULES - {"__future__"})) +
    " (not numpy.testing, numpy.f2py, numpy.ctypeslib, numpy.lib.npyio/format/recfunctions, "
    "scipy.io, scipy.datasets, scipy.misc). It must not read or write files, read a clock, use "
    "threads, or introspect: these are refused before it runs: open/exec/eval/compile/getattr/"
    "setattr/globals/vars/__import__/help; attributes named sys, os, io, time, warnings, "
    "inspect, types, load, save, dump, tofile, fromfile, memmap, open, SeedSequence, PCG64, "
    "MT19937, datetime64, SystemRandom; dunder attributes other than common methods "
    "(__init__, __class__, __len__, __iter__, __getitem__, __eq__, __lt__, __hash__, ...; no "
    "__dict__ or __doc__; no __array_interface__, __dlpack__ or __getattr__ hooks, no "
    "as_strided); private attributes (a leading underscore) except on self/cls and "
    "namedtuple's _replace/_asdict/_fields/_make; the strings 'now'/'today' and time-limit "
    "options (time_limit, timeout, maxtime); type(), metaclasses and class keywords, string "
    "annotations, functools.wraps/update_wrapper/singledispatch, .mro, numpy.random.mtrand and "
    ".bit_generator; defining special methods other than ordinary operators, containers, "
    "__init__/__post_init__/__call__/__repr__/__hash__/__enter__/__exit__ (no __setattr__, "
    "__new__, __del__, __init_subclass__, __set_name__). Unseeded randomness is seeded with 0 "
    "(random, random.Random(), random.seed(), numpy's global state, RandomState(), "
    "default_rng()), so the same program always gives the same result: budget search by "
    "iteration counts, not time.")


def strict_use(program: str, allow: set[str] | frozenset[str] = frozenset(),
               deny: set[str] | frozenset[str] = frozenset(),
               names: set[str] | frozenset[str] = frozenset(),
               attrs: set[str] | frozenset[str] = frozenset()) -> str | None:
    """Return why `program` is rejected under the allowlist rules (STRICT_RULES), or None.
    `allow` adds importable modules, `deny` refuses modules (or submodules) even if allowed,
    `names`/`attrs` add refused names and attribute names. Defence in depth: graded programs
    also run sealed (`run_harness`) and their output is validated by the grader."""
    try:
        tree = ast.parse(program)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    allowed = (SAFE_MODULES | set(allow)) - set(deny)
    denied = DENIED_SUBMODULES | set(deny)
    bad_names, bad_attrs = STRICT_NAMES | set(names), STRICT_ATTRS | set(attrs)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign, ast.arg)):
            anns = [node.returns] if not isinstance(node, (ast.AnnAssign, ast.arg)) else [
                node.annotation]
            for ann in anns:
                if ann is not None and any(isinstance(n, ast.Constant) and isinstance(
                        n.value, str) for n in ast.walk(ann)):
                    return "string annotations are not allowed"
        if isinstance(node, ast.ClassDef) and node.keywords:
            return "class keywords such as metaclass= are not allowed"
        special = (node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                  ast.ClassDef)) else
                   node.id if isinstance(node, ast.Name) else
                   node.arg if isinstance(node, ast.arg) else None)
        if special and special.startswith("__") and special.endswith("__") and (
                special not in DUNDER_DEFS_OK):
            return f"the special name {special} is not allowed"
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return "relative imports are not allowed"
            mods = [node.module or ""]
            for a in node.names:
                if a.name in bad_attrs or a.name.startswith("_") or a.name == "*":
                    return f"from {node.module} import {a.name} is not allowed"
                mods.append(f"{node.module}.{a.name}")
        for mod in mods:
            parts = mod.split(".")
            if parts[0] not in allowed:
                return f"import of {mod} is not allowed (allowed: {', '.join(sorted(allowed))})"
            if any(".".join(parts[:i]) in denied for i in range(1, len(parts) + 1)):
                return f"import of {mod} is not allowed"
            if any(p.startswith("_") for p in parts[1:]) and parts[0] != "__future__":
                return f"import of {mod} is not allowed"
        if isinstance(node, ast.Name) and node.id in bad_names:
            return f"use of {node.id} is not allowed"
        label = (node.id if isinstance(node, ast.Name) else node.name if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else node.arg if isinstance(
            node, (ast.keyword, ast.arg)) and node.arg else node.value if isinstance(
            node, ast.Constant) and isinstance(node.value, str) else node.attr if isinstance(
            node, ast.Attribute) else None)
        if label and RAW_MEMORY.search(label):
            return "numpy raw-memory protocols and __getattr__ hooks are not allowed"
        if isinstance(node, ast.Attribute):
            a = node.attr
            if a in bad_attrs:
                return f"use of .{a} is not allowed"
            if a.startswith("__") and a.endswith("__"):
                if a not in _DUNDERS_OK:
                    return f"use of .{a} is not allowed"
            elif a.startswith("_") and a not in _UNDERSCORE_OK and not (
                    isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")):
                return f"use of .{a} is not allowed (private attributes only on self or cls)"
        if isinstance(node, ast.keyword) and node.arg and node.arg.lower() in TIME_WORDS:
            return f"keyword argument {node.arg}= is not allowed (no time limits)"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value.strip().lower()
            if v in TIME_WORDS:
                return f"the string {node.value!r} is not allowed (no clocks or time limits)"
            if _FORMAT_ATTR.search(node.value):
                return "attribute access inside a format string is not allowed"
    return None


_FORMAT_ATTR = re.compile(r"\{[^{}:!]*\.[A-Za-z_]")

# Run first in a harness (before importing program.py) so unseeded randomness is reproducible:
# random's global state, random.Random() and random.seed() default to seed 0, and so do numpy's
# legacy global state, np.random.seed(), RandomState() and default_rng(). The replacement classes
# still pass isinstance checks against the originals (scipy relies on this). Together with
# PYTHONHASHSEED=0 (set by run_harness) a program that reads no clock gives the same output on
# every run.
DETERMINISM_PRELUDE = """
import random as _random
class _SeededMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, cls.__mro__[1])
    def __subclasscheck__(cls, sub):
        return issubclass(sub, cls.__mro__[1])
class _SeededRandom(_random.Random, metaclass=_SeededMeta):
    def seed(self, a=None, version=2):
        super().seed(0 if a is None else a, version)
_random._inst.seed(0)
_random.Random = _SeededRandom
def _seed(a=None, version=2):
    _random._inst.seed(0 if a is None else a, version)
_random.seed = _seed
try:
    import numpy as _np
    _np.random.seed(0)
    _np_seed = _np.random.seed
    def _seeded_np_seed(seed=None):
        _np_seed(0 if seed is None else seed)
    _np.random.seed = _seeded_np_seed
    _default_rng = _np.random.default_rng
    def _seeded_rng(seed=None, *a, **k):
        return _default_rng(0 if seed is None else seed, *a, **k)
    _np.random.default_rng = _seeded_rng
    class _SeededRandomState(_np.random.RandomState, metaclass=_SeededMeta):
        def __init__(self, seed=None):
            super().__init__(0 if seed is None else seed)
        def seed(self, seed=None):
            super().seed(0 if seed is None else seed)
    _np.random.RandomState = _SeededRandomState
except ImportError:
    pass
"""


def cached_download(url: str, sha256: str, name: str) -> Path:
    """Download `url` once into the cache (``REFACTORY_PROBLEM_FILES_CACHE``, default
    ~/.cache/refactory-problem-files) and verify its SHA-256. The file is only ever read as
    data."""
    path = CACHE / name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"refactory: downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"{url}: sha256 {digest} does not match the pinned {sha256}")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def banned_use(program: str, modules: set[str] = IO_MODULES, names: set[str] = IO_NAMES,
               attrs: set[str] = frozenset()) -> str | None:
    """Return why `program` is rejected (a banned import, name, or attribute in `attrs`), or None.
    Not a sandbox: it stops honest mistakes and casual shortcuts, not a determined adversary."""
    try:
        tree = ast.parse(program)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    for node in ast.walk(tree):
        found: list[str] = []
        if isinstance(node, ast.Import):
            found = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            found = [base] + [f"{base}.{a.name}" for a in node.names]
        for mod in found:
            parts = mod.split(".")
            if any(".".join(parts[:i]) in modules for i in range(1, len(parts) + 1)):
                return f"import of {mod} is not allowed"
        if isinstance(node, ast.Name) and node.id in names:
            return f"use of {node.id} is not allowed"
        if isinstance(node, ast.Attribute) and node.attr in attrs:
            return f"use of .{node.attr} is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in (
                "__init__", "__name__", "__class__", "__dict__", "__len__", "__iter__", "__next__",
                "__eq__", "__lt__", "__hash__", "__repr__", "__str__", "__getitem__", "__contains__"):
            return f"use of {node.attr} is not allowed"
    return None


# Runs the harness and, only if it finishes normally, renames its output to a name the
# candidate cannot know (read from stdin before the candidate is imported), then exits at once:
# no atexit handlers or finalisers run afterwards, so a candidate that forges the output file
# and then raises SystemExit, or rewrites it at shutdown, is caught.
_WRAPPER = """
import os as _os, sys as _sys, traceback as _tb
_key = _sys.stdin.readline().strip()
_sys.stdin = open(_os.devnull)
try:
    exec(compile({code!r}, "harness", "exec"), {{"__name__": "__main__"}})
    _os.replace({read!r}, _key)
    _rc = 0
except BaseException:
    _tb.print_exc()
    _rc = 1
_sys.stdout.flush()
_sys.stderr.flush()
_os._exit(_rc)
"""
#: The file in the workspace holding the wrapper (and in it the harness): run by a short
#: ``-c`` that reads it, so no argument carries the harness (a ``$`` in it is safe from the
#: Linux seal's systemd-run) and the workspace is not on the import path (program.py cannot
#: import the files beside it).
WRAPPER_FILE = ".refactory-harness.py"
_START = f"exec(compile(open({WRAPPER_FILE!r}).read(), 'wrapper', 'exec'))"
MAX_OUTPUT_BYTES = 64 << 20
#: The environment a harness runs with, beside the seal's own (its PATH, its workspace as
#: HOME and TMPDIR, the locale): hash seeds and the BLAS thread counts fixed, no bytecode.
HARNESS_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1"}


class _UsagePopen(subprocess.Popen):
    """Popen that keeps the child's resource usage (it includes the CPU time of every
    descendant the child waited for, measured by the kernel, out of the candidate's reach)."""

    rusage = None

    def _try_wait(self, wait_flags):
        try:
            pid, sts, ru = os.wait4(self.pid, wait_flags)
        except ChildProcessError:
            return (self.pid, 0)
        if pid == self.pid:
            self.rusage = ru
        return (pid, sts)


def harness_python() -> str:
    """The interpreter a harness runs under: discovery-math's pinned one (built once with
    ``uv`` where it is missing; ``DM_PYTHON`` names another, checked against the pins).
    Raises `refactory_packages.discovery_math.interpreter.InterpreterError` when there is
    none."""
    from refactory_packages.discovery_math import interpreter

    return interpreter.interpreter()


def run_harness(program: str, harness: str, files: dict[str, str | bytes] | None = None,
                timeout_s: float = 60, read: str = "out.json",
                usage: dict | None = None) -> tuple[Any, str | None]:
    """Write program.py and `files` into a fresh temporary workspace, run `harness` (Python
    source that imports program.py and writes `read`) there in a separate interpreter, sealed,
    and return (parsed JSON output, None) or (None, error).

    The process runs under refactory's seal (`refactory_dsh.seal`): it sees its workspace and
    the interpreter's own folders, read only, and nothing else -- no network, no home
    directory, no run -- with the seal's limits; it is killed with every process it started
    at `timeout_s` (wall clock). The output counts only if the harness itself finished. If
    `usage` is a dict, usage["cpu_s"] is set to the CPU seconds (user + system) of the whole
    process tree, measured by the kernel: use it to enforce CPU limits rather than a number
    the candidate's process reports."""
    import secrets
    import signal

    from refactory_dsh import seal, seal_reaper
    from refactory_dsh.workspace import release_cgroup

    ok, why = seal.available()
    if not ok:
        return None, f"the program cannot run sealed here: {why}"
    try:
        python = harness_python()
    except (RuntimeError, OSError) as exc:
        return None, f"the program has no interpreter to run under: {exc}"
    with tempfile.TemporaryDirectory(prefix="refactory-harness-") as tmp:
        root = Path(tmp).resolve()
        ws = root / "work"
        ws.mkdir()
        (ws / "program.py").write_text(program, encoding="utf-8")
        for name, data in (files or {}).items():
            (ws / name).write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        (ws / WRAPPER_FILE).write_text(_WRAPPER.format(code=harness, read=read),
                                       encoding="utf-8")
        try:
            tools = seal.tool_path(python, root / "bin", workspace=ws)
            cap = seal.step_cap(ws)
            runner = seal.runner_command(ws, cap=cap, tools=tools)
        except seal.SealError as exc:
            return None, f"the program cannot run sealed here: {exc}"
        key = "." + secrets.token_hex(16)
        # -s -P instead of -I: the same isolation from user site-packages and the current
        # directory, but the (minimal, fixed) environment is honoured, so PYTHONHASHSEED and
        # the BLAS thread limits take effect.
        argv = [*runner, "--", "/usr/bin/env", *(f"{k}={v}" for k, v in HARNESS_ENV.items()),
                "python3", "-s", "-P", "-c", _START]
        try:
            proc = _UsagePopen(argv, cwd=ws, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                _, stderr = proc.communicate(key + "\n", timeout=timeout_s)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            # macOS has no PID namespace: whatever the program left in its seal is ended here.
            seal_reaper.reap(str(ws))
            if timed_out:
                _, stderr = proc.communicate()
        finally:
            release_cgroup(ws, cap.cgroup)
        if usage is not None and proc.rusage is not None:
            usage["cpu_s"] = proc.rusage.ru_utime + proc.rusage.ru_stime
        if timed_out:
            return None, f"timed out after {timeout_s:g}s"
        if proc.returncode != 0:
            return None, (stderr.strip()[-1200:] or f"exit {proc.returncode}")
        out = ws / key
        try:
            if out.stat().st_size > MAX_OUTPUT_BYTES:
                return None, f"harness output over {MAX_OUTPUT_BYTES >> 20} MB"
            return json.loads(out.read_text()), None
        except (OSError, ValueError) as exc:
            return None, f"harness wrote no readable {read}: {exc}"


def gap_closure(score: float, seed: float, best: float, scale: str = "linear") -> float:
    """Progress from the seed (0) to BEST (1). On a log scale (multiplicative scores such as
    speedups), scores at or below the seed's count as 0, including failures that score 0."""
    import math

    if scale == "log":
        if seed <= 0 or best <= seed:
            raise ValueError("log-scale gap closure needs 0 < seed < BEST")
        return math.log(max(score, seed) / seed) / math.log(best / seed)
    return (score - seed) / (best - seed)
