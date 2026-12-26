"""Code nodes: an op or a gate whose Python an optimizer writes, run sandboxed.

A node of the graph runs a ``module:function`` an author wrote, and until now an
optimizer could only reuse one an existing node already named (rule V8). A code node
is one generic callable whose body is data -- the node's ``code`` field, normally
bound to the node's own ``<id>__code`` knob -- so an edit can add a step that
computes something and a later edit can rewrite it, like a prompt.

Three callables, each an ordinary node callable both runtimes invoke the same way
(the spine through ``python -m refactory_dsh.run``, the walker in its forkserver
child), so the two cannot disagree about what a code node does:

- :data:`RUN` (``op``): ``main(inp)`` returns ``{"facts": {...}, "files": {...}}``;
- :data:`GATE` (``gate``): ``main(inp)`` returns ``{"verdict": label, "reason": text}``,
  the label one of the gate's out-edge conditions;
- :data:`VERDICT` (``gate``, no code): the verdict is read from a declared upstream
  output -- the gate's first ``required_reads`` file, else its first ``inputs`` fact --
  written by an agent or a code node: its first word, or else its last line when that
  is the word alone or the word then a separator (``:``, ``—``, ``–``, ``-``, ``.``) and
  more; the rest is the reason. A list item is never a verdict, and a first word and a
  last line that name different verdicts fail the gate (:func:`parse_verdict`).

``inp`` is ``{"files": {read name: text}, "facts": {input name: value}}``: the
node's declared reads that exist, and its declared ``inputs`` facts that are set.
The snippet never sees the context, the run directory, any other fact, the knobs or
the environment. A trusted wrapper (this module) writes its outputs through the
context, so the declared writes and facts are still enforced.

The snippet runs in :func:`execute`, and the sandbox is the security boundary: user,
network, mount and PID namespaces (``unshare -Urnmp --fork --kill-child
--mount-proc``) under ``no_new_privs``; a fresh ``/proc`` showing only the sandbox's
own processes, with ``/proc/sys`` hidden; empty tmpfs over every place a run, a
person or a service keeps files or sockets (``/home``, ``/tmp``, ``/run``,
``/var/lib`` ...); the system Python in isolated mode with no site packages; JSON on
stdin and stdout; CPU, memory, file-size and process-count limits that fail closed;
a wall clock, after which the whole process group is killed (and the PID namespace
with it). Nothing falls back to running unsandboxed: where the sandbox is not
available (:func:`available`) a code node fails, and the request does not offer code
nodes.

On macOS, which has no namespaces, the sandbox is Seatbelt (`sandbox-exec`) with a
deny-by-default profile (:func:`_seatbelt_profile`): no network, no other process
started or forked, reads of the system libraries, the interpreter's own install and a
fresh scratch directory only, writes to that scratch directory only (deleted after the
step); the same CPU and file-size caps, the memory cap kept by a watchdog on the
process's footprint (macOS does not enforce ``RLIMIT_AS``), the same wall clock and
environment. It too fails closed: where `sandbox-exec` or the profile cannot run, a code
node fails and the request does not offer code nodes.

The static check (rule V18, :func:`static_issues`) is defence in depth: it never
executes the code, and it refuses what pure computation on ``inp`` never needs.

**Model-written code (C12).** Code that a model writes as part of a mode
(verification checks, computed evaluators, generated test harnesses) must run
through this module's confined execution, never through
:func:`sandbox.run_sandboxed <refactory_dsh.sandbox.run_sandboxed>` (resource
limits only, no filesystem confinement). Use :func:`check_claim` for
standard-library-only checks, :func:`check_claim_sealed` when the code needs
libraries the Task provides, and :func:`execute` / :func:`sealed_execute` for
general execution.
"""

from __future__ import annotations

import ast
import functools
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

#: The code op, the code gate and the verdict gate, as ``call``/``evaluator`` names them.
RUN = "refactory_dsh.snippet:run"
GATE = "refactory_dsh.snippet:gate"
VERDICT = "refactory_dsh.snippet:verdict"
#: The callables that run a node's ``code``.
CODE_CALLS = (RUN, GATE)

#: The most bytes a node's code may hold (it travels in the declarations and the knobs).
MAX_CODE_BYTES = 4096
#: The modules a snippet may import: pure, standard-library text and number tools.
ALLOWED_IMPORTS = ("re", "json", "math", "collections", "itertools", "statistics",
                   "fractions", "unicodedata", "string")
#: Attribute names a snippet may never use even where they exist: string formatting
#: reaches attributes by name (``"{0.__class__}".format(x)``), which the dunder ban
#: cannot see.
DENIED_ATTRIBUTES = ("format", "format_map", "Formatter", "Template", "vformat",
                     "get_field", "convert_field")
#: The allowlist as every text that states it writes it (the rules, the request).
ALLOWED_IMPORTS_TEXT = ", ".join(ALLOWED_IMPORTS)
#: Names a snippet may not use at all: every way out of pure computation on ``inp``.
FORBIDDEN_NAMES = ("open", "__import__", "exec", "eval", "compile", "getattr", "setattr",
                   "delattr", "globals", "locals", "vars", "input", "breakpoint", "help",
                   "exit", "quit", "memoryview", "__builtins__", "__loader__", "__spec__")

#: Names that mean dynamic code execution on arbitrary text: ``exec``, ``eval`` and
#: ``compile`` as top-level calls.  Shared by :func:`static_issues` (the code-node
#: check, V18) and :func:`has_dangerous_calls` (the package-level scan, C12).
DANGEROUS_CALLS = frozenset({"exec", "eval", "compile"})

#: The wall clock of one snippet, in seconds (well under any node's command timeout),
#: counted from when the sandbox has started and the code is handed in.
WALL_S = 10
#: How long the sandbox itself may take to start (new namespaces, hidden directories,
#: the interpreter), in seconds: its own allowance, never the code's. On a loaded
#: machine start-up alone can take longer than WALL_S; running over it is the sandbox
#: being unavailable (:class:`SandboxUnavailable`), not the code running over.
STARTUP_S = 60
#: How long an answer of the start-up check (`available`) is kept, in seconds, in this
#: process and in a file every process of this user reads (:func:`_probe_cache_path`),
#: so a busy machine does not pay a check per op. A failed or timed-out check is kept
#: too, for the same bounded time, and checked again after it.
PROBE_CACHE_S = 300
#: Its CPU seconds, heap/address space, largest file and most processes.
CPU_S = 10
MEMORY_MB = 512
FILE_MB = 1
NPROC = 32
#: The most output a snippet may return, in bytes of JSON.
MAX_OUTPUT_BYTES = 1_000_000

#: The interpreter a snippet runs under: the system one, which lives outside every
#: directory the sandbox hides (a project's virtualenv does not).
PYTHON = "/usr/bin/python3"
#: The shell that sets the sandbox up inside the namespaces.
BASH = "/bin/bash"

#: Directories hidden behind an empty tmpfs: where people, runs and temporary files
#: live. The run directory and the project are added when they are elsewhere.
HIDDEN_ROOTS = ("/home", "/root", "/tmp", "/var/tmp", "/dev/shm", "/run", "/var/run",
                "/var/lib", "/mnt", "/media", "/srv", "/opt", "/workspace", "/new_data",
                "/data", "/proc/sys")

#: The exit codes the sandbox's shell uses when it could not hide a directory, and
#: when it could not cap the process count.
_MOUNT_FAILED = 97
_NPROC_FAILED = 96

#: The shell that sets the sandbox up, inside the new namespaces (where it is PID 1,
#: under a fresh /proc): cap the process count (here, where it counts this namespace's
#: processes, not the user's on the host), hide each directory, then run the driver
#: from the (empty) /tmp. Paths arrive as arguments, never in text.
_SHELL = (
    'py="$1"; drv="$2"; n="$3"; shift 3; '
    'ulimit -u "$n" || exit 96; '
    'for d in "$@"; do mount -n -t tmpfs -o size=8m,mode=0755 tmpfs "$d" || exit 97; done; '
    'cd /tmp || exit 97; '
    'exec "$py" -I -S -c "$drv"'
)

#: The driver that runs inside: read code and input, call ``main``, write the result.
#: What the snippet prints goes to stderr, so it cannot forge the result.
_DRIVER = """\
import os, sys, json
# What the launch adds on the way in (Linux's shell sets PWD, SHLVL and _) goes, so the
# code sees exactly the fixed environment (`_environment`) on both platforms.
kept = ("HOME", "LANG", "LC_ALL", "PATH", "TMPDIR")
for name in [name for name in os.environ if name not in kept]:
    del os.environ[name]
out = sys.stdout
out.write("STARTED\\n")
out.flush()
sys.stdout = sys.stderr
data = None
try:
    data = json.loads(sys.stdin.read())
    space = {"__name__": "snippet"}
    exec(compile(data["code"], "<snippet>", "exec"), space)
    text = json.dumps({"ok": True, "result": space["main"](data["inp"])})
except BaseException as exc:
    where = ""
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == "<snippet>":
            lines = data["code"].splitlines() if isinstance(data, dict) else []
            no = tb.tb_lineno
            where = " (at line %d: %s)" % (no, lines[no - 1].strip()[:200] if 0 < no <= len(lines) else "")
        tb = tb.tb_next
    text = json.dumps({"ok": False, "error": (type(exc).__name__ + ": " + str(exc))[:2000] + where})
out.write(text)
out.flush()
"""


from refactory_dsh.incidents import HarnessIncident  # noqa: E402


class SnippetError(RuntimeError):
    """A code node could not run, or returned something its node cannot use."""


class SnippetTimeout(SnippetError):
    """A sandboxed run went over its wall-clock limit."""


class SandboxUnavailable(SnippetError, HarnessIncident):
    """The sandbox did not start within :data:`STARTUP_S`: the machine, not the code, so a
    harness incident (`model.HarnessIncident`: rerun, then left out of the score), known by
    its class's name when its error crosses a process (`model.HARNESS_INCIDENT_CLASSES`)."""


class NoSandbox(SandboxUnavailable):
    """Code nodes cannot run on this machine at all (`available` says why): the harness,
    not the code, so a code step's fallback never answers it; a dry run refuses on it."""


#: The line the driver writes first, once the sandbox has started (`_DRIVER`).
_STARTED = "STARTED"


# ── the static check (V18) ────────────────────────────────────────────────


def static_issues(code: Any) -> list[str]:
    """Everything wrong with ``code`` that can be seen without running it (rule V18).

    It parses; it defines a module-level ``main``; it is at most
    :data:`MAX_CODE_BYTES`; it imports only :data:`ALLOWED_IMPORTS`; it uses none of
    :data:`FORBIDDEN_NAMES` and no dunder name or attribute (``x.__class__``).
    """
    if not isinstance(code, str) or not code.strip():
        return ["has no code: a code node's code defines main(inp)"]
    size = len(code.encode())
    if size > MAX_CODE_BYTES:
        return [f"code is {size} bytes; the most a code node holds is {MAX_CODE_BYTES}"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"code does not parse: line {exc.lineno}: {exc.msg}"]
    problems: list[str] = []
    if not any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body):
        problems.append("code defines no module-level main(inp)")
    for issue in has_dangerous_calls(tree):
        problems.append(issue)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"imports {alias.name!r}; allowed: {', '.join(ALLOWED_IMPORTS)}")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"imports from {node.module!r}; allowed: {', '.join(ALLOWED_IMPORTS)}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id.endswith("__")):
                problems.append(f"uses {node.id!r}, which a code node may not")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"reads the attribute {node.attr!r}; a code node uses no dunder attributes")
        elif isinstance(node, ast.Attribute) and node.attr not in allowed_attributes():
            problems.append(f"uses the attribute {node.attr!r}, which is not among the methods "
                            "of str, bytes, list, dict, set, tuple, int, float and the allowed "
                            "modules' public names (string formatting is refused)")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append("declares global or nonlocal names")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            problems.append("uses async code")
    return sorted(set(problems))


def has_dangerous_calls(tree: ast.Module) -> list[str]:
    """Every ``exec`` / ``eval`` / ``compile`` call in *tree* as a human-readable location.

    Matches only bare calls (``eval(...)``) and ``builtins.eval(...)`` — never
    attribute calls on other modules (``re.compile`` is not ``builtins.compile``).

    Shared by :func:`static_issues` (the per-code-node check, V18) and by
    :func:`sandbox.ast_check <refactory_dsh.sandbox.ast_check>` (the per-package
    scan, C12) so the same walk is not duplicated.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in DANGEROUS_CALLS:
                found.append(f"calls {func.id}() at line {getattr(node, 'lineno', '?')}")
            elif (isinstance(func, ast.Attribute) and func.attr in DANGEROUS_CALLS
                  and isinstance(func.value, ast.Name) and func.value.id == "builtins"):
                found.append(f"calls builtins.{func.attr}() at line {getattr(node, 'lineno', '?')}")
    return found


@functools.lru_cache(maxsize=1)
def allowed_attributes() -> frozenset:
    """The attribute names a snippet may use: the public methods of the builtin value
    types and of what the allowed modules hand out (match objects, patterns, counters,
    fractions ...), and the allowed modules' public names, less
    :data:`DENIED_ATTRIBUTES`. An allowlist, so a name nobody thought of is refused."""
    import collections
    import fractions
    import importlib
    import re as re_module
    import types

    sources: list[Any] = [str, bytes, list, dict, set, frozenset, tuple, int, float, complex,
                          bool, collections.Counter, collections.deque,
                          collections.defaultdict, collections.OrderedDict,
                          fractions.Fraction, type(re_module.compile("")),
                          type(re_module.match("", ""))]
    sources += [importlib.import_module(name) for name in ALLOWED_IMPORTS]
    # A module an allowed module happens to import (`re.enum`, `json.decoder`,
    # `collections.abc`, `statistics.random` ...) is a way to reach modules the import
    # allowlist refuses, so a name whose value is a module is never allowed.
    names = {name for source in sources for name in dir(source) if not name.startswith("_")}
    modules = {name for source in sources for name in dir(source)
               if isinstance(getattr(source, name, None), types.ModuleType)}
    return frozenset(names - modules - set(DENIED_ATTRIBUTES))


# ── the sandbox ───────────────────────────────────────────────────────────


#: The language settings every code step runs with, on both platforms: fixed, never the
#: parent's, so the interpreter decodes its JSON input the same way everywhere.
LOCALE = "C.UTF-8"


def _environment() -> dict[str, str]:
    """What the snippet's process sees, all fixed and nothing from the parent: the language
    settings (:data:`LOCALE`), a PATH, and a HOME and TMPDIR inside the empty /tmp (macOS
    puts them in its scratch directory). Never a knob, a node manifest or a credential."""
    _threads = str(min(4, os.cpu_count() or 4))
    return {"LANG": LOCALE, "LC_ALL": LOCALE, "PATH": "/usr/bin:/bin", "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "OPENBLAS_NUM_THREADS": _threads, "OMP_NUM_THREADS": _threads,
            "MKL_NUM_THREADS": _threads}


def _hidden(extra: tuple[str, ...] = ()) -> list[str]:
    """The directories to hide: :data:`HIDDEN_ROOTS` that exist (a link, such as
    ``/var/run``, by what it points to), and each extra path (the run directory, the
    project, the current directory) that is not inside one."""
    roots = [os.path.realpath(root) for root in HIDDEN_ROOTS if os.path.isdir(root)]
    for path in extra:
        if not path:
            continue
        resolved = os.path.realpath(path)
        if not os.path.isdir(resolved) or resolved == "/":
            continue
        if not any(resolved == root or resolved.startswith(root.rstrip("/") + "/") for root in roots):
            roots.append(resolved)
    # A directory inside another one is hidden with it; mounting it too would fail
    # once its parent is covered.
    roots = sorted(set(roots))
    return [root for root in roots
            if not any(root != other and root.startswith(other.rstrip("/") + "/") for other in roots)]


def _command(extra: tuple[str, ...]) -> list[str]:
    # /proc/sys is hidden after the fresh /proc is mounted, so it goes last.
    hidden = [path for path in _hidden(extra) if path != "/proc/sys"] + ["/proc/sys"]
    # bash, not sh: `ulimit -u` is bash's (dash spells the process cap differently).
    return [shutil.which("unshare") or "unshare", "-Urnmp", "--fork", "--kill-child",
            "--mount-proc", "--", BASH, "-c", _SHELL, "bash", PYTHON, _DRIVER, str(NPROC),
            *hidden]


def _confine() -> None:  # pragma: no cover - runs in the forked child
    """The child's preexec: its own session (so a timeout kills the whole group),
    ``no_new_privs``, and the CPU, memory and file-size caps. Unlike `sandbox._limits`
    it raises when a cap cannot be set: this sandbox fails closed."""
    import ctypes
    import resource

    os.setsid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    for which, value in ((resource.RLIMIT_CPU, CPU_S), (resource.RLIMIT_FSIZE, FILE_MB << 20),
                         (resource.RLIMIT_AS, MEMORY_MB << 20),
                         (resource.RLIMIT_DATA, MEMORY_MB << 20)):
        resource.setrlimit(which, (value, value))


def _kill_group(proc: subprocess.Popen) -> None:
    import signal

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# ── macOS: Seatbelt ───────────────────────────────────────────────────────

#: The Seatbelt runner: the system's own, never one found on PATH.
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
#: How often the watchdog reads the code's memory footprint, in seconds.
MEMORY_POLL_S = 0.02
#: The most the macOS scratch directory may hold, in bytes and in entries: Linux's hidden
#: directories are 8 MB tmpfs mounts, and the scratch directory is on disk, so the watchdog
#: holds it to the same size (and to a count, against a flood of empty files).
SCRATCH_BYTES = 8 << 20
SCRATCH_ENTRIES = 1024
#: The scratch directory is measured every this many memory polls.
SCRATCH_EVERY = 5
#: Read-only system locations every macOS process needs to start (the dynamic loader,
#: libSystem, the system frameworks); none holds a person's or a run's files.
_MAC_SYSTEM_READS = ("/usr/lib", "/System/Library")


@functools.lru_cache(maxsize=None)
def _mac_interpreter() -> tuple[str, str]:
    """``(interpreter, its standard library)`` the macOS sandbox runs and may read, both
    resolved: the base interpreter of the Python running refactory (macOS has no system
    Python to rely on) and the directory its ``os`` module comes from, never the rest of
    its install (:func:`_mac_libraries` adds its shared library). Refused when that
    directory is ``/``, the home directory or a directory holding it, since the profile
    lets the code read all of it."""
    import os as os_module

    python = os.path.realpath(sys.executable)
    # A framework build's bin/pythonX.Y only starts its Python.app's interpreter, in a
    # process of its own, which the profile refuses: that interpreter is the one run.
    app = os.path.join(os.path.realpath(sys.base_prefix), "Resources", "Python.app", "Contents",
                       "MacOS", "Python")
    if os.path.isfile(app) and os.access(app, os.X_OK):
        python = os.path.realpath(app)
    stdlib = os.path.realpath(os.path.dirname(os_module.__file__))
    home = os.path.realpath(os.path.expanduser("~"))
    if stdlib == "/" or home == stdlib or home.startswith(stdlib.rstrip("/") + "/"):
        raise SnippetError(f"the interpreter's standard library {stdlib} holds the home "
                           "directory, so the sandbox cannot let code read it")
    return python, stdlib


@functools.lru_cache(maxsize=None)
def _mac_libraries() -> tuple[str, ...]:
    """The interpreter's own shared library, resolved, as its build names it (`libpythonX.Y`
    in ``LIBDIR``, or a framework build's ``Python``): the one file of its install beyond
    the standard library that it loads."""
    import sysconfig

    name = sysconfig.get_config_var("LDLIBRARY") or ""
    places = [sysconfig.get_config_var("LIBDIR") or "",
              sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX") or ""]
    found = {os.path.realpath(os.path.join(place, name)) for place in places if place and name}
    return tuple(sorted(path for path in found if os.path.isfile(path)))


def _sbpl(path: str) -> str:
    """``path`` as a Seatbelt string literal; a path a literal cannot hold plainly is refused."""
    if any(ch in path for ch in ('"', "\\")) or not path.isprintable() or not path.startswith("/"):
        raise SnippetError(f"the sandbox cannot name the path {path!r}")
    return f'"{path}"'


def _ancestors(path: str) -> list[str]:
    """Every directory above ``path``, ``/`` excluded."""
    found = []
    parent = os.path.dirname(path)
    while parent not in ("/", ""):
        found.append(parent)
        parent = os.path.dirname(parent)
    return found


def _seatbelt_profile(python: str, stdlib: str, scratch: str) -> str:
    """The deny-by-default profile a macOS code step runs under. Allowed: starting the one
    interpreter, reading the root directory itself (the loader opens it), the system
    libraries, the interpreter (and its bin directory), its shared library and its
    standard library, ``/dev/null`` and the scratch directory; the metadata (not the
    contents) of the directories above them; writing the scratch directory and
    ``/dev/null``. Everything else is denied: the
    network, other processes (exec, fork, signals, their information), Mach and IPC
    services, and every other file -- homes, keychains, runs, projects, temporary files."""
    reads = " ".join([f"(subpath {_sbpl(path)})" for path in (*_MAC_SYSTEM_READS, stdlib, scratch)]
                     + [f"(literal {_sbpl(path)})" for path in (python, *_mac_libraries())]
                     # A framework build resolves its own bin directory as it starts.
                     + [f"(literal {_sbpl(os.path.dirname(python))})"])
    # The directories above what may be read, by their metadata only (no listing, no
    # contents): the interpreter's start-up resolves its paths through them.
    above = sorted({parent for path in (*_MAC_SYSTEM_READS, stdlib, scratch, python,
                                        *_mac_libraries())
                    for parent in _ancestors(path)})
    metadata = " ".join(f"(literal {_sbpl(path)})" for path in above)
    return ("(version 1)\n"
            "(deny default)\n"
            # Other processes are not the default's: without this, KERN_PROCARGS2 read the
            # parent's environment and proc_listallpids listed every process.
            "(deny process-info*)\n"
            "(allow process-info* (target self))\n"
            # The IOKit registry holds hardware identifiers (the serial number, for one).
            "(deny iokit-get-properties)\n"
            f"(allow process-exec (literal {_sbpl(python)}))\n"
            f'(allow file-read* (literal "/") (literal "/dev/null") {reads})\n'
            f"(allow file-read-metadata {metadata})\n"
            f'(allow file-write* (literal "/dev/null") (subpath {_sbpl(scratch)}))\n')


def _mac_command(scratch: str, extra: tuple[str, ...]) -> list[str]:
    """`sandbox-exec` running the driver under :func:`_seatbelt_profile`: one process, the
    interpreter exec'd in place. A directory to hide (``extra``) that the profile would let
    the code read is refused rather than exposed."""
    python, stdlib = _mac_interpreter()
    for path in extra:
        resolved = os.path.realpath(path) if path else ""
        if resolved and any(resolved == allowed or resolved.startswith(allowed.rstrip("/") + "/")
                            for allowed in (*_MAC_SYSTEM_READS, stdlib, python, *_mac_libraries())):
            raise SnippetError(f"{resolved} is inside what the sandbox may read, so it cannot "
                               "be hidden")
    return [SANDBOX_EXEC, "-p", _seatbelt_profile(python, stdlib, scratch),
            python, "-I", "-S", "-c", _DRIVER]


def _confine_mac() -> None:  # pragma: no cover - runs in the forked child
    """The macOS child's preexec: its own session (a timeout kills the whole group) and the
    CPU and file-size caps, failing closed. No process cap is set: the profile denies
    every fork and exec but the interpreter's own. Memory is kept by the watchdog."""
    import resource

    os.setsid()
    for which, value in ((resource.RLIMIT_CPU, CPU_S), (resource.RLIMIT_FSIZE, FILE_MB << 20)):
        resource.setrlimit(which, (value, value))


def _footprint(pid: int) -> int | None:
    """The physical footprint of process ``pid`` in bytes (`proc_pid_rusage`), or None when
    it cannot be read (the process is gone)."""
    import ctypes

    class _RusageInfoV0(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
            "wired_size", "resident_size", "phys_footprint", "proc_start_abstime",
            "proc_exit_abstime")]

    libproc = _libproc()
    info = _RusageInfoV0()
    if libproc.proc_pid_rusage(pid, 0, ctypes.byref(info)) != 0:
        return None
    return int(info.phys_footprint)


@functools.lru_cache(maxsize=None)
def _libproc() -> Any:
    import ctypes
    import ctypes.util

    return ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib", use_errno=True)


def _scratch_use(scratch: str) -> tuple[int, int]:
    """``(bytes, entries)`` the scratch directory holds, links not followed."""
    size = entries = 0
    for directory, names, files in os.walk(scratch):
        entries += len(names) + len(files)
        for name in files:
            try:
                size += os.lstat(os.path.join(directory, name)).st_size
            except OSError:
                pass
        if entries > SCRATCH_ENTRIES:
            break
    return size, entries


def _watch(proc: subprocess.Popen, limit: int, scratch: str, stop: Any, over: list[str]) -> None:
    """Kill ``proc``'s group the moment its footprint passes ``limit`` bytes, or its scratch
    directory passes :data:`SCRATCH_BYTES` or :data:`SCRATCH_ENTRIES`, saying which in
    ``over``; polled every :data:`MEMORY_POLL_S` until ``stop`` is set."""
    polls = 0
    while not stop.is_set() and proc.poll() is None:
        used = _footprint(proc.pid)
        if used is not None and used > limit:
            over.append(f"went over its {limit >> 20} MB memory limit (reached {used >> 20} MB)")
        polls += 1
        if not over and polls % SCRATCH_EVERY == 0:
            size, entries = _scratch_use(scratch)
            if size > SCRATCH_BYTES or entries > SCRATCH_ENTRIES:
                over.append(f"filled its scratch directory past {SCRATCH_BYTES >> 20} MB or "
                            f"{SCRATCH_ENTRIES} entries")
        if over:
            _kill_group(proc)
            return
        stop.wait(MEMORY_POLL_S)


def _sandboxed(code: str, inp: Any, *, timeout_s: float, extra: tuple[str, ...],
               startup_s: float | None = None) -> Any:
    """``main(inp)`` of ``code`` in the sandbox. Two clocks: the sandbox has
    ``startup_s`` (default :data:`STARTUP_S`) to start -- its driver says so with its
    first line -- and only then does the code's ``timeout_s`` begin. Missing the first is
    :class:`SandboxUnavailable`; the second, :class:`SnippetTimeout`."""
    startup_s = STARTUP_S if startup_s is None else startup_s
    try:
        payload = json.dumps({"code": code, "inp": inp})
    except (TypeError, ValueError) as exc:
        raise SnippetError(f"the code node's input is not JSON: {exc}") from exc
    if sys.platform == "darwin":
        import tempfile

        scratch = os.path.realpath(tempfile.mkdtemp(prefix="refactory-code-"))
        try:
            return _run_sandboxed(_mac_command(scratch, extra),
                                  {**_environment(), "HOME": scratch, "TMPDIR": scratch},
                                  scratch, _confine_mac, payload, timeout_s=timeout_s,
                                  startup_s=startup_s, watch=scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    return _run_sandboxed(_command(extra), _environment(), "/", _confine, payload,
                          timeout_s=timeout_s, startup_s=startup_s, watch=None)


def _run_sandboxed(command: list[str], env: dict[str, str], cwd: str, preexec: Any,
                   payload: str, *, timeout_s: float, startup_s: float,
                   watch: str | None) -> Any:
    """Run the driver as ``command`` and read its reply (see :func:`_sandboxed`). With
    ``watch`` (the macOS scratch directory), the watchdog (:func:`_watch`) keeps the
    memory and scratch caps."""
    import threading
    import time

    try:
        proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, cwd=cwd, preexec_fn=preexec,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SnippetError(f"the sandbox could not start: {exc}") from exc
    chunks: dict[str, list[bytes]] = {"out": [], "err": []}
    started = threading.Event()

    def feed() -> None:
        try:
            proc.stdin.write(payload.encode())  # type: ignore[union-attr]
            proc.stdin.close()  # type: ignore[union-attr]
        except (OSError, ValueError):
            pass  # the sandbox ended first; its exit says why

    def drain(stream: Any, key: str) -> None:
        for block in iter(lambda: stream.read1(65536), b""):
            chunks[key].append(block)
            if key == "out" and b"\n" in b"".join(chunks["out"]):
                started.set()
        started.set() if key == "out" else None

    readers = [threading.Thread(target=feed, daemon=True),
               threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
               threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True)]
    stop, over = threading.Event(), []
    if watch is not None:
        readers.append(threading.Thread(target=_watch, daemon=True,
                                        args=(proc, MEMORY_MB << 20, watch, stop, over)))
    for reader in readers:
        reader.start()
    try:
        if not started.wait(startup_s):
            raise SandboxUnavailable(f"the sandbox did not start within {startup_s:g} s")
        begun = time.monotonic()
        try:
            proc.wait(timeout=max(0.0, timeout_s - (time.monotonic() - begun)))
        except subprocess.TimeoutExpired as exc:
            raise SnippetTimeout(f"the code ran over its {timeout_s:g} s limit") from exc
    finally:
        # Whatever the snippet left running in its group goes with it.
        stop.set()
        _kill_group(proc)
        proc.wait()
        for reader in readers[1:]:
            reader.join(5)
    if over:
        raise SnippetError(f"the code {over[0]}")
    out = b"".join(chunks["out"]).decode(errors="replace")
    first, _, stdout = out.partition("\n")
    stderr = b"".join(chunks["err"]).decode(errors="replace")
    if first != _STARTED and proc.returncode not in (_MOUNT_FAILED, _NPROC_FAILED):
        stdout = out
    proc = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    if proc.returncode in (_MOUNT_FAILED, _NPROC_FAILED):
        what = "hide the file system" if proc.returncode == _MOUNT_FAILED else "cap its processes"
        raise SnippetError(f"the sandbox could not {what}: "
                           + (proc.stderr.strip().splitlines() or ["failed"])[-1])
    if len(proc.stdout) > MAX_OUTPUT_BYTES:
        raise SnippetError(f"the code returned more than {MAX_OUTPUT_BYTES} bytes")
    try:
        reply = json.loads(proc.stdout)
    except ValueError:
        tail = (proc.stderr.strip().splitlines() or [f"exit {proc.returncode}"])[-1]
        raise SnippetError(f"the code did not finish (exit {proc.returncode}): {tail[:500]}") from None
    if not isinstance(reply, dict) or not reply.get("ok"):
        raise SnippetError(f"the code raised {str((reply or {}).get('error', 'an error'))[:2000]}")
    return reply.get("result")


#: The start-up check's answer in this process and when it was taken (`_probe`).
_PROBED: tuple[tuple[bool, str], float] | None = None


def _probe_cache_path() -> Path:
    """Where every process of this user finds the last start-up check's answer: in
    refactory's own directory (`paths.refactory_home`), keyed by the interpreter and
    shell the sandbox uses."""
    import hashlib

    from refactory_dsh.paths import refactory_home

    if sys.platform == "darwin":
        source = f"{SANDBOX_EXEC}\0{sys.executable}\0{sys.base_prefix}"
    else:
        source = f"{PYTHON}\0{BASH}\0{shutil.which('unshare')}"
    key = hashlib.sha256(source.encode()).hexdigest()[:16]
    return refactory_home() / "cache" / f"sandbox-check-{key}.json"


def _probe() -> tuple[bool, str]:
    """The sandbox start-up check's answer, taken at most once per :data:`PROBE_CACHE_S`
    for every process of this user: from this process's memory, else the shared file,
    else a fresh check, which is written back. A failed or timed-out check is kept as
    long as a passing one, so a busy machine does not pay a check per op; it is taken
    again once it is older. Fail-safe either way: an answer only says whether to try,
    and code runs only inside the sandbox (`execute`), which refuses when it cannot be
    set up."""
    import time

    global _PROBED
    now = time.time()
    if _PROBED is not None and now - _PROBED[1] < PROBE_CACHE_S:
        return _PROBED[0]
    path = _probe_cache_path()
    try:
        saved = json.loads(path.read_text())
        if 0 <= now - float(saved["at"]) < PROBE_CACHE_S:
            _PROBED = ((bool(saved["ok"]), str(saved["why"])), float(saved["at"]))
            return _PROBED[0]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    result = _check_sandbox()
    _PROBED = (result, now)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(f".{os.getpid()}.tmp")
        pending.write_text(json.dumps({"ok": result[0], "why": result[1], "at": now}))
        os.replace(pending, path)
    except OSError:
        pass  # this process still keeps it
    return result


def _check_sandbox() -> tuple[bool, str]:
    """``(ok, why)``: whether a tiny snippet runs in the real sandbox (its own start-up
    allowance, :data:`STARTUP_S`, then the code's :data:`WALL_S`)."""
    if sys.platform == "darwin":
        if not os.access(SANDBOX_EXEC, os.X_OK):
            return False, f"{SANDBOX_EXEC} is not there to run the Seatbelt sandbox"
        try:
            _mac_interpreter()
        except SnippetError as exc:
            return False, str(exc)
    elif not sys.platform.startswith("linux"):
        return False, f"code nodes need Linux namespaces or macOS's Seatbelt; this is {sys.platform}"
    elif shutil.which("unshare") is None:
        return False, "the unshare command is not installed"
    else:
        for needed in (PYTHON, BASH):
            if not os.path.exists(needed):
                return False, f"{needed} does not exist"
    try:
        result = _sandboxed("def main(inp):\n    return inp['facts']['x'] + 1\n",
                            {"files": {}, "facts": {"x": 1}}, timeout_s=WALL_S, extra=())
    except SnippetError as exc:
        return False, f"the sandbox was unavailable: {exc}"
    if result != 2:
        return False, f"the sandbox probe returned {result!r}, not 2"
    return True, ""


def available() -> tuple[bool, str]:
    """Whether code nodes can run here, and why not: a check that runs a tiny snippet in
    the real sandbox, its answer kept for :data:`PROBE_CACHE_S` across processes."""
    return _probe()


def execute(code: str, inp: Any, *, timeout_s: float = WALL_S,
            hide: tuple[str, ...] = ()) -> Any:
    """``main(inp)`` of ``code``, confined in the sandbox (C12: not ``run_sandboxed``).

    Raises :class:`SnippetError` when the code cannot run, fails, or exceeds its
    limits. ``hide`` names directories to hide besides :data:`HIDDEN_ROOTS`."""
    ok, why = available()
    if not ok:
        raise NoSandbox(f"code nodes cannot run here: {why}")
    issues = static_issues(code)
    if issues:
        raise SnippetError("the code is refused (rule V18): " + "; ".join(issues))
    try:
        return _sandboxed(code, inp, timeout_s=timeout_s, extra=hide)
    except SandboxUnavailable as exc:
        # The machine was too busy to start the sandbox: not the code's doing.
        raise SandboxUnavailable(f"code nodes cannot run here: the sandbox was unavailable: "
                                 f"{exc}") from exc


# ── claim verification (C12) ─────────────────────────────────────────────


def check_claim(code: str, inp: Any, *, timeout_s: float = WALL_S,
                hide: tuple[str, ...] = ()) -> str:
    """Confined claim check: run ``main(inp)`` and return ``"verified"``/``"false"``/``"error"``.

    * ``"verified"`` — the code returned exactly ``True``.
    * ``"false"`` — the code returned exactly ``False``.
    * ``"error"`` — the code crashed, timed out, was refused by the static check,
      or returned a non-boolean value (``None``, ``42``, ``'True'``, ``1``).

    A broken check must never read as a counterexample: anything that is not a
    clear boolean verdict is ``"error"``. This is the C12 fix for the H2 defect
    where any evaluable expression (including one that crashed) counted as "holds".
    """
    try:
        result = execute(code, inp, timeout_s=timeout_s, hide=hide)
    except (SnippetError, SandboxUnavailable):
        return "error"
    if result is True:
        return "verified"
    if result is False:
        return "false"
    return "error"


#: The driver a sealed script step runs: reads its payload from a known file in the
#: working directory (the seal runs with cwd = workspace), calls ``main(inp)``, writes
#: JSON to stdout.
_SEALED_DRIVER = """\
import sys, json
out = sys.stdout
sys.stdout = sys.stderr
data = None
try:
    with open(".refactory-sealed-payload.json") as f:
        data = json.loads(f.read())
    space = {"__name__": "snippet"}
    exec(compile(data["code"], "<snippet>", "exec"), space)
    text = json.dumps({"ok": True, "result": space["main"](data["inp"])})
except BaseException as exc:
    where = ""
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == "<snippet>":
            lines = data["code"].splitlines() if isinstance(data, dict) else []
            no = tb.tb_lineno
            where = " (at line %d: %s)" % (no, lines[no - 1].strip()[:200] if 0 < no <= len(lines) else "")
        tb = tb.tb_next
    text = json.dumps({"ok": False, "error": (type(exc).__name__ + ": " + str(exc))[:2000] + where})
out.write(text)
out.flush()
"""

#: The file inside the workspace that holds the sealed script's payload (code + input).
SEALED_PAYLOAD = ".refactory-sealed-payload.json"
#: The wall clock of one sealed script step, in seconds (same as sealed tool steps).
SEALED_WALL_S = 300
#: Its memory cap, in megabytes.
SEALED_MEMORY_MB = 2048
#: The most bytes a single output file (or directory) a sealed code step writes may hold.
SEALED_OUTPUT_MAX_BYTES = 50 << 20


def _collect_sealed_writes(ws: Path, workdir: Path, writes: Sequence[str],
                           node_id: str,
                           write_renames: Mapping[str, str] | None = None) -> list[str]:
    """Copy declared output files from a sealed workspace back to the run directory.

    Only declared ``writes`` are copied. Symlinks are refused at every level
    (opened with O_NOFOLLOW through each path component, same as
    ``workspace.collect``). Paths that escape the workspace, the payload file
    and files over :data:`SEALED_OUTPUT_MAX_BYTES` are refused. A declared
    write that the code did not produce is an error.

    Returns the names that were copied."""
    from refactory_dsh.items import detach_read_through
    from refactory_dsh.workspace import _open_beneath, _copy_dir_beneath, _copy_file, _Linked

    def _validate_relative(path_str: str, label: str) -> None:
        rel = Path(path_str)
        if rel.is_absolute() or ".." in rel.parts:
            raise SnippetError(f"sealed script {node_id!r}: {label} {path_str!r} is not a "
                               "relative path inside the workspace")

    copied: list[str] = []
    _built_as: dict[str, str] = {}
    if write_renames:
        for built, declared in write_renames.items():
            if declared is not None:
                _validate_relative(built, "renamed output")
                _built_as[declared] = built
    root = os.open(str(ws), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in writes:
            if name == SEALED_PAYLOAD:
                continue
            _validate_relative(name, "output")
            try:
                source = _open_beneath(root, Path(name).parts)
            except _Linked:
                raise SnippetError(
                    f"sealed script {node_id!r}: output {name!r} is a symlink, or under "
                    "one; an output is a file or a directory of files") from None
            if source is None and name in _built_as:
                try:
                    source = _open_beneath(root, Path(_built_as[name]).parts)
                except _Linked:
                    raise SnippetError(
                        f"sealed script {node_id!r}: output {_built_as[name]!r} (collected "
                        f"as {name!r}) is a symlink") from None
            if source is None:
                continue
            try:
                st = os.fstat(source)
                if stat.S_ISREG(st.st_mode):
                    if st.st_size > SEALED_OUTPUT_MAX_BYTES:
                        raise SnippetError(
                            f"sealed script {node_id!r}: output {name!r} is {st.st_size} "
                            f"bytes, over the {SEALED_OUTPUT_MAX_BYTES} byte limit for a "
                            "code step's output")
                    detach_read_through(workdir, name)
                    dst = workdir / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    _copy_file(source, dst)
                    copied.append(name)
                elif stat.S_ISDIR(st.st_mode):
                    detach_read_through(workdir, name)
                    dst = workdir / name
                    if dst.exists():
                        shutil.rmtree(dst)
                    try:
                        _copy_dir_beneath(source, dst, refuse_links=True)
                    except _Linked:
                        if dst.exists():
                            shutil.rmtree(dst)
                        raise SnippetError(
                            f"sealed script {node_id!r}: output directory {name!r} "
                            "contains a symlink; an output is a file or a directory "
                            "of files") from None
                    total = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
                    if total > SEALED_OUTPUT_MAX_BYTES:
                        shutil.rmtree(dst)
                        raise SnippetError(
                            f"sealed script {node_id!r}: output directory {name!r} holds "
                            f"{total} bytes, over the {SEALED_OUTPUT_MAX_BYTES} byte limit")
                    copied.append(name)
                else:
                    raise SnippetError(
                        f"sealed script {node_id!r}: output {name!r} is neither a file "
                        "nor a directory")
            finally:
                os.close(source)
    finally:
        os.close(root)
    return copied


def sealed_execute(code: str, inp: Any, *, workdir: Path, node_id: str,
                   reads: Sequence[str] = (), writes: Sequence[str] = (),
                   read_renames: Mapping[str, str] | None = None,
                   write_renames: Mapping[str, str] | None = None,
                   timeout_s: float = SEALED_WALL_S) -> Any:
    """``main(inp)`` of ``code``, run in the Task's sealed environment: the Task's Python
    interpreter, its extra commands, the node's declared ``reads`` visible read-only, no
    network, no grader data. No import allowlist (the seal is the boundary).

    ``workdir`` is the item's run directory. A temporary workspace is created under it,
    populated with the declared reads, and the Task's tool environment (`task.
    pass_tool_environment`) provides the interpreter and commands; for a Task that declares
    none, the run's package's own libraries do, where it declares some
    (`seal.step_environment`): ``import numpy`` works when the package lists numpy.

    ``writes`` names the node's declared output files. After a successful run, each
    declared write the code left in the workspace is copied back to ``workdir``, so a
    sealed code step can produce binary files (xlsx, images) that downstream steps read.
    Only declared names are copied, symlinks are refused, and each file is bounded by
    :data:`SEALED_OUTPUT_MAX_BYTES`.

    ``read_renames`` maps a file's built (original) name to the name it is read under
    after a takeover renamed it.  When present, the file is staged under both its
    current name and its built name so the code can open either."""
    import tempfile

    from refactory_dsh import seal
    from refactory_dsh.items import run_roots
    from refactory_dsh.package_env import PackageEnvError
    from refactory_dsh.task import TaskError

    ok, why = seal.available()
    if not ok:
        raise NoSandbox(f"sealed script steps cannot run here: {why}")
    if not isinstance(code, str) or not code.strip():
        raise SnippetError("has no code: a code node's code defines main(inp)")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SnippetError(f"code does not parse: line {exc.lineno}: {exc.msg}") from exc
    if not any(isinstance(nd, ast.FunctionDef) and nd.name == "main" for nd in tree.body):
        raise SnippetError("code defines no module-level main(inp)")
    try:
        payload = json.dumps({"code": code, "inp": inp})
    except (TypeError, ValueError) as exc:
        raise SnippetError(f"the code node's input is not JSON: {exc}") from exc
    try:
        found = seal.step_environment(workdir, node_id=node_id)
    except (TaskError, ImportError, PackageEnvError) as exc:
        raise SnippetError(f"sealed script {node_id!r}: the Task's tool environment "
                           f"cannot be read: {exc}") from exc
    if found is None:
        raise SnippetError(f"sealed script {node_id!r}: the Task declares no tool environment "
                           "and the package declares no libraries; a sealed script step needs "
                           "one (its interpreter)")
    _ref, environment, own_env = found
    runs = run_roots(workdir)
    ws_parent = workdir / ".refactory" / "workspaces"
    ws_parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=ws_parent, prefix=f"{node_id}-sealed-"))
    ws = root / "workspace"
    bin_dir = root / "tool-bin"
    collected: list[str] = []
    try:
        ws.mkdir()
        for name in reads:
            src = workdir / name
            if src.exists():
                dst = ws / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_dir():
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
        if read_renames:
            for built_name, current_name in read_renames.items():
                staged = ws / current_name
                alias = ws / built_name
                if staged.exists() and not alias.exists():
                    alias.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(staged, alias)
        (ws / SEALED_PAYLOAD).write_text(payload)
        tools = seal.tool_path_from_environment(
            environment, bin_dir, workspace=ws, runs=runs,
            tmp_dir=root / "seal-tmp", workdir=workdir, own_env=own_env)
        cap = seal.step_cap(ws)
        runner = seal.runner_command(ws, cap=cap, tools=tools)
        argv = [*runner, "--", "python3", "-I", "-c", _SEALED_DRIVER]
        result = subprocess.run(argv, cwd=os.path.realpath(ws), capture_output=True,
                                text=True, timeout=timeout_s)
        if writes and result.returncode == 0:
            collected = _collect_sealed_writes(ws, workdir, writes, node_id,
                                                write_renames=write_renames)
    except subprocess.TimeoutExpired as exc:
        raise SnippetTimeout(f"the sealed script ran over its {timeout_s:g} s limit") from exc
    except seal.SealError as exc:
        raise SnippetError(f"sealed script {node_id!r}: the seal could not be set up: "
                           f"{exc}") from exc
    finally:
        shutil.rmtree(root, ignore_errors=True)
    if result.returncode != 0 and not result.stdout.strip():
        tail = (result.stderr.strip().splitlines() or [f"exit {result.returncode}"])[-1]
        raise SnippetError(f"the sealed script did not finish (exit {result.returncode}): "
                           f"{tail[:500]}")
    if len(result.stdout) > MAX_OUTPUT_BYTES:
        raise SnippetError(f"the sealed script returned more than {MAX_OUTPUT_BYTES} bytes")
    try:
        reply = json.loads(result.stdout)
    except ValueError:
        tail = (result.stderr.strip().splitlines() or [f"exit {result.returncode}"])[-1]
        raise SnippetError(f"the sealed script did not finish (exit {result.returncode}): "
                           f"{tail[:500]}") from None
    if not isinstance(reply, dict) or not reply.get("ok"):
        raise SnippetError(f"the sealed script raised "
                           f"{str((reply or {}).get('error', 'an error'))[:2000]}")
    json_result = reply.get("result")
    if collected and isinstance(json_result, dict):
        json_result.setdefault("_sealed_files", collected)
    return json_result


def check_claim_sealed(code: str, inp: Any, *, workdir: Path,
                       node_id: str = "check",
                       reads: Sequence[str] = (),
                       timeout_s: float = SEALED_WALL_S) -> str:
    """Confined claim check with library access via the sealed route (:func:`sealed_execute`).

    Returns ``"verified"`` / ``"false"`` / ``"error"`` with the same strict rules.
    """
    try:
        result = sealed_execute(code, inp, workdir=workdir, node_id=node_id,
                                reads=reads, timeout_s=timeout_s)
    except (SnippetError, SandboxUnavailable):
        return "error"
    if result is True:
        return "verified"
    if result is False:
        return "false"
    return "error"


# ── what a node declares ──────────────────────────────────────────────────


def is_code_node(node: Any) -> bool:
    """Whether a node (a ``Node`` or its state) runs a node's code."""
    get = node.get if isinstance(node, Mapping) else (lambda name, default="": getattr(node, name, default))
    if get("kind", "") == "op":
        return get("call", "") == RUN
    if get("kind", "") == "gate":
        return get("evaluator", "") == GATE
    return False


def spec(node: Any, labels: Any, knobs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What a code or verdict node's callable needs, beyond the context: its code (the
    bound knob's value when the run carries one), the knob it is bound to, its declared
    ``inputs`` and ``required_reads``, and -- for a gate -- its out-edge labels. Built
    from the graph on both runtimes: the walker hands it to its child, the lowering
    writes it into the declarations the spine's runner reads."""
    sealed = getattr(node, "sealed_script", False) or (
        node.get("sealed_script", False) if isinstance(node, Mapping) else False)
    return {
        "code": str(node.bound("code", knobs or {}) or ""),
        "code_knob": node.bound_knob("code"),
        **({"renames": {k: dict(v) for k, v in node.renames.items()}}
           if getattr(node, "renames", None) else {}),
        "inputs": list(node.inputs),
        "required_reads": list(node.required_reads),
        "labels": sorted({str(label) for label in labels if label}),
        **({"sealed_script": True} if sealed else {}),
    }


def _spec(ctx: Any) -> dict[str, Any]:
    found = getattr(ctx, "snippet", None)
    if not isinstance(found, dict):
        raise SnippetError(f"node {ctx.node_id!r} runs a code-node callable but the runtime "
                           "gave it no code-node declaration")
    return found


def _code(ctx: Any, found: dict[str, Any]) -> str:
    """The node's code: its knob's value in this run when it is bound to one, else the
    declared code."""
    knob = found.get("code_knob") or ""
    value = ctx.knobs.get(knob) if knob else None
    return str(value) if isinstance(value, str) and value else str(found.get("code") or "")


def _input(ctx: Any, found: dict[str, Any]) -> dict[str, Any]:
    files = {}
    for name in ctx.declared_reads:
        if ctx.exists(name):
            try:
                files[name] = ctx.read_text(name)
            except (UnicodeDecodeError, IsADirectoryError):
                continue
    facts = {name: ctx.facts[name] for name in found.get("inputs") or () if name in ctx.facts}
    return {"files": files, "facts": facts}


def _hide(ctx: Any) -> tuple[str, ...]:
    return (str(ctx.workdir), os.environ.get("REFACTORY_PROJECT", ""), os.getcwd())


#: The verdict that ends the run with no edge for it, as the router takes it
#: (`nn.executor.route_verdict`, the spine's ``Spine.verdict``): a code or verdict gate
#: may answer it too. (``proceed`` with no proceed edge falls through to an
#: unconditional edge, which a gate never has (V5), so it is not offered.)
HALT = "halt"


def answers(found: dict[str, Any]) -> list[str]:
    """What a code or verdict gate may answer: its out-edge conditions, and ``halt``."""
    labels = list(found.get("labels") or ())
    return labels + ([HALT] if HALT not in {label.lower() for label in labels} else [])


def _label(found: dict[str, Any], label: Any, node_id: str) -> str:
    known = answers(found)
    wanted = str(label or "").strip()
    for option in known:
        if option.lower() == wanted.lower():
            return option
    raise SnippetError(f"gate {node_id!r} answered {wanted!r}, which is not one of its "
                       f"out-edge conditions or halt {known}")


def checked_result(node_id: str, result: Any, writes: Any, facts: Any, *,
                   every_fact: bool = False,
                   written: Any = ()) -> tuple[dict[str, Any], dict[str, str]]:
    """A code op's ``main(inp)`` result as ``(facts, files)``, refused as its runtime
    refuses it: not ``{'facts': {...}, 'files': {...}}``, a file that is not text or not
    declared in ``writes``, a fact not declared in ``facts``; and with ``every_fact`` (a
    structure step's trial, for a code step its proposal added or changed,
    `items.strict_code`) a declared fact it does not return (a step after it would be
    filled with nothing) and a declared file it does not return (``written``: the
    declared files it made another way, a sealed script's own). Shared by the code op (`run`, on the walker and under the
    spine's runner) and the attempt path's dry run (`optim.checks`)."""
    from refactory_dsh.nn import ExecutionError

    if result is None:
        result = {}
    if not isinstance(result, dict) or set(result) - {"facts", "files"}:
        raise SnippetError(f"code op {node_id!r} returned {str(result)[:200]!r}; main(inp) "
                           "returns {'facts': {...}, 'files': {...}}")
    made = result.get("facts") or {}
    files = result.get("files") or {}
    if not isinstance(made, dict) or not isinstance(files, dict):
        raise SnippetError(f"code op {node_id!r}: 'facts' and 'files' are objects")
    declared_writes = set(writes or ())
    for name, text in files.items():
        if name not in declared_writes:
            raise ExecutionError(f"code op {node_id!r} returned the file {name!r}, which it "
                                 f"does not declare; declared writes: {sorted(declared_writes)}")
        if not isinstance(text, str):
            raise SnippetError(f"code op {node_id!r}: file {name!r} is not text")
    declared = set(facts or ())
    extra = sorted(set(made) - declared)
    if extra:
        raise ExecutionError(f"code op {node_id!r} returned the fact(s) {extra}, which it "
                             f"does not declare; declared facts: {sorted(declared)}")
    absent = sorted(declared - set(made)) if every_fact else []
    if absent:
        raise ExecutionError(f"code op {node_id!r} declares the fact(s) {absent} and did not "
                             f"return them; returned facts: {sorted(made)}")
    unwritten = sorted(declared_writes - set(files) - set(written or ())) if every_fact else []
    if unwritten:
        raise ExecutionError(f"code op {node_id!r} declares the file(s) {unwritten} and did not "
                             f"return them; returned files: {sorted(files)}")
    return dict(made), dict(files)


def _renamed_result(result: Any, renames: Mapping[str, Mapping[str, str | None]]) -> Any:
    """``result`` with each fact and file the node's ``renames`` names recorded under its
    declared name (dropped when None); a name it does not name, and a result that is not
    an object, as they are (`checked_result` judges them)."""
    if not renames or not isinstance(result, dict):
        return result
    out = dict(result)
    for key, table in renames.items():
        given = result.get(key)
        if key not in ("facts", "files") or not isinstance(given, dict):
            continue
        recorded: dict[str, str] = {}
        for name in given:
            under = table.get(name, name)
            if under is not None and under in recorded:
                raise SnippetError(
                    f"code op returned {key} {recorded[under]!r} and {name!r}, which the run "
                    f"records under the same name {under!r} (its outputs were renamed by an "
                    "edit); return one of them")
            if under is not None:
                recorded[under] = name
        out[key] = {table.get(name, name): value for name, value in given.items()
                    if table.get(name, name) is not None}
    return out


def _execute_code(ctx: Any, found: dict[str, Any]) -> Any:
    """Run a code node's code, sealed or unsealed as the spec says."""
    code = _code(ctx, found)
    inp = _input(ctx, found)
    if found.get("sealed_script"):
        read_rn = dict(ctx.read_renames) if getattr(ctx, "read_renames", None) else None
        file_rn = (found.get("renames") or {}).get("files")
        write_rn = dict(file_rn) if file_rn else None
        return sealed_execute(code, inp, workdir=ctx.workdir, node_id=ctx.node_id,
                              reads=list(ctx.declared_reads),
                              writes=list(ctx._declared),  # noqa: SLF001
                              read_renames=read_rn, write_renames=write_rn)
    return execute(code, inp, hide=_hide(ctx))


def run(ctx: Any) -> dict[str, Any]:
    """The code op: run the node's code on its declared inputs; write the files it
    returns (each a declared write) and return the facts it returns (each declared; on
    a structure step's trial a step its proposal added or changed returns every declared
    one, and every declared file, `items.strict_code`)."""
    found = _spec(ctx)
    result = _renamed_result(_execute_code(ctx, found), found.get("renames") or {})
    sealed_files = set()
    if isinstance(result, dict):
        sealed_files = set(result.pop("_sealed_files", ()))
    from refactory_dsh.items import strict_code

    facts, files = checked_result(ctx.node_id, result, ctx._declared,  # noqa: SLF001
                                  ctx._declared_facts,  # noqa: SLF001
                                  every_fact=strict_code(getattr(ctx, "workdir", None), ctx.node_id),
                                  # A sealed script writes its files itself (held below).
                                  written=ctx._declared if found.get("sealed_script") else ())  # noqa: SLF001
    for name, text in files.items():
        ctx.write_text(name, text)
    for name in sealed_files:
        ctx._note_write(name)
    if found.get("sealed_script"):
        produced = sealed_files | set(files)
        for name in ctx._declared:  # noqa: SLF001
            if name not in produced and not (ctx.workdir / name).exists():
                raise SnippetError(
                    f"sealed script {ctx.node_id!r}: declared write {name!r} was not "
                    "produced (not on disk and not in the return value)")
    return facts


def gate(ctx: Any) -> Any:
    """The code gate: run the node's code; its ``verdict`` (one of the gate's out-edge
    conditions) routes, its ``reason`` goes to the node a reloop sends control back to, or
    to the step a route's way chose (`nn.loops.reason_receivers`)."""
    from refactory_dsh.nn import Verdict

    found = _spec(ctx)
    result = _execute_code(ctx, found)
    label, reason = checked_verdict(ctx.node_id, result, found)
    return Verdict(label, reason=reason)


def checked_verdict(node_id: str, result: Any, found: dict[str, Any]) -> tuple[str, str]:
    """A code gate's ``main(inp)`` result as ``(verdict, reason)``, refused as its runtime
    refuses it: not a verdict, or a verdict that is not one of its out-edge conditions
    (``found["labels"]``) or ``halt``. Shared by the code gate (`gate`) and the attempt
    path's dry run (`optim.checks`)."""
    if isinstance(result, str):
        result = {"verdict": result}
    if not isinstance(result, dict) or "verdict" not in result:
        raise SnippetError(f"code gate {node_id!r} returned {str(result)[:200]!r}; main(inp) "
                           "returns {'verdict': <label>, 'reason': <text>}")
    return _label(found, result.get("verdict"), node_id), str(result.get("reason") or "")


#: What may come before a verdict's first word: markdown and quoting.
_LEAD = " \t*#>-_`'\"“”‘’:([{"
#: What ends the first word and may come after it before the reason.
_WORD = re.compile(r"[^\s:;,.!?*`'\"“”‘’)\]}]+")
#: What may close a last line's verdict word: markdown and quoting (``**proceed**``).
_CLOSE = " \t*_`'\"“”‘’)]}"
#: What may follow a last line's verdict word, alone: trailing punctuation.
_TRAIL = _CLOSE + ".,;:!?"
#: What separates a last line's verdict word from its reason (``reloop: show B``).
_SEP = ":—–-."
#: What a reason starts after, once its verdict word is read.
_REASON_LEAD = " \t:;,.!?*`'\"“”‘’)]}-—–"
#: A list item's marker: a last line that is a list item is one entry among several
#: ("- Halt: no", "1. proceed"), not a verdict.
_BULLET = re.compile(r"(?:[-*+•]|\d+[.)])\s")


def is_answer_word(label: Any) -> bool:
    """Whether a gate label can be a code or verdict gate's answer: one word, as
    :func:`parse_verdict` reads a first word or a last line's word (no space, no leading
    markdown or quotes, no trailing punctuation). V5 refuses any other label on such a
    gate's out-edges."""
    text = str(label or "")
    return bool(text) and text[0] not in _LEAD and _WORD.fullmatch(text) is not None


def _lead_word(line: str) -> tuple[str, str]:
    """``(word, rest)``: a text's first word after leading markdown or quotes, and what
    follows it; ``("", text)`` when it starts with no word."""
    body = line.strip().lstrip(_LEAD)
    match = _WORD.match(body)
    return (match.group(0), body[match.end():]) if match else ("", body)


#: A tag a verdict may follow (``VERDICT: reloop``, ``**Verdict:** proceed``): the word,
#: then a colon. Read only when the gate has no answer of that name.
_TAG = "verdict"


def _verdict_word(text: str, lower: dict[str, str]) -> tuple[str, str]:
    """`_lead_word`, past a leading ``Verdict:`` tag: ``("reloop", " -- why")`` for
    ``VERDICT: reloop -- why``. The word after the tag must itself be an answer, as a first
    word must, so ``Verdict: do not proceed`` names none."""
    word, rest = _lead_word(text)
    if word.lower() == _TAG and _TAG not in lower:
        after = rest.lstrip(_CLOSE)
        if after.startswith(":"):
            return _lead_word(after[1:])
    return word, rest


def _list_item(line: str) -> bool:
    """Whether a line is a list item (after any quoting), which is never a verdict."""
    return _BULLET.match(line.strip().lstrip(" \t>")) is not None


def _last_line_verdict(line: str, lower: dict[str, str]) -> tuple[str, str, bool] | None:
    """``(label, tail, bare)`` when a text's last line names a verdict: a label alone,
    with at most closing markdown and trailing punctuation (``bare``), or a label then a
    separator and the ``tail``. ``None`` for anything else, a list item included."""
    if _list_item(line):
        return None
    word, rest = _verdict_word(line.strip().lstrip(" \t>"), lower)
    label = lower.get(word.lower())
    if label is None:
        return None
    rest = rest.lstrip(_CLOSE)
    if not rest.strip(_TRAIL):
        return label, "", True
    if rest[0] not in _SEP:
        return None
    return label, rest.lstrip(_REASON_LEAD).strip(), False


def parse_verdict(text: str, labels: list[str]) -> tuple[str, str] | None:
    """``(label, reason)`` from a verdict text, matched against ``labels`` in any case.

    1. Its first word -- after leading markdown or quotes (``**``, ``#``, ``"``, ``:``)
       -- when that is a label; the reason is the rest of the text.
    2. Otherwise its last non-empty line, when that (after leading markdown or quotes)
       is a label alone, with at most closing markdown and trailing punctuation
       (``proceed.``, ``**proceed**``), or a label then a separator (``:``, ``—``,
       ``–``, ``-``, ``.``) and more (``> reloop — show B``): the standard "reason
       first, verdict last" review. The reason is the text before that line, then what
       follows the separator.

    A line that is a list item (``- Halt: no``, ``1. proceed``) is never a verdict, first
    or last, and neither is a code fence. Either may carry a ``Verdict:`` tag before its
    word (``VERDICT: reloop -- show B``), which is read past (`_verdict_word`).

    ``None`` otherwise -- nothing between the first word and the last line is read:
    "Do not proceed" names no verdict, rather than proceed, and neither does a last line
    "reloop the check if unsure". Raises :class:`SnippetError` when the first word is a
    label and the last line names a different one, alone or with a reason ("Halt? No.
    ...\n\nproceed — nothing to fix"): the text names two verdicts, and neither is
    picked."""
    lower = {label.lower(): label for label in labels}
    body = str(text or "").strip()
    lines = body.splitlines()
    listed = bool(lines) and _list_item(lines[0])
    word, rest = ("", body) if listed else _verdict_word(body, lower)
    label = lower.get(word.lower())
    if label is not None:
        last = _last_line_verdict(lines[-1], lower) if len(lines) > 1 else None
        if last is not None and last[0] != label:
            raise SnippetError(f"names two verdicts: {label!r} as its first word and "
                               f"{last[0]!r} on its last line")
        return label, rest.lstrip(_REASON_LEAD).strip()
    if not lines:
        return None
    last = _last_line_verdict(lines[-1], lower)
    if last is None:
        return None
    label, tail, _bare = last
    reason = "\n".join(part for part in ("\n".join(lines[:-1]).strip(), tail) if part)
    return label, reason


def verdict(ctx: Any) -> Any:
    """The verdict gate: route on a declared upstream output, run no code.

    The source is the gate's first ``required_reads`` file, else its first ``inputs``
    fact -- whatever an agent or a code node upstream wrote there. Its first word, or
    else the word alone on its last line (:func:`parse_verdict`), names the verdict (one
    of the gate's out-edge conditions, or halt); the rest is the reason, which a reloop
    hands to the step it sends control back to. A text naming two different verdicts
    fails the gate.
    """
    from refactory_dsh.nn import Verdict

    found = _spec(ctx)
    labels = answers(found)
    reads = list(found.get("required_reads") or ())
    inputs = list(found.get("inputs") or ())
    if reads:
        source = f"file {reads[0]!r}"
        text = ctx.read_text(reads[0])
    elif inputs:
        source = f"fact {inputs[0]!r}"
        if inputs[0] not in ctx.facts:
            raise SnippetError(f"verdict gate {ctx.node_id!r}: its input fact {inputs[0]!r} is not set")
        text = str(ctx.facts[inputs[0]])
    else:
        raise SnippetError(f"verdict gate {ctx.node_id!r} declares no required_reads and no "
                           "inputs, so it has nothing to read its verdict from")
    try:
        parsed = parse_verdict(text, labels)
    except SnippetError as exc:
        raise SnippetError(f"verdict gate {ctx.node_id!r}: {source} {exc}; the writer names "
                           f"one of its answers {labels}") from None
    if parsed is None:
        lines = text.strip().splitlines() or [""]
        if _list_item(lines[0]) or _list_item(lines[-1]):
            first = (f"its first line ({lines[0][:200]!r}) is a list item, not a verdict"
                     if _list_item(lines[0]) else
                     f"its first word ({_lead_word(lines[0])[0]!r}) is none of its answers")
            last = (f"its last line ({lines[-1][-200:]!r}) is a list item, not a verdict"
                    if _list_item(lines[-1]) else
                    f"its last line ({lines[-1][-200:]!r}) is none of its answers")
            raise SnippetError(f"verdict gate {ctx.node_id!r}: {source} names no verdict: {first}, "
                               f"and {last} {labels} (its out-edge conditions, or halt); the "
                               "writer starts the text with the answer, or puts it alone on the "
                               "last line")
        raise SnippetError(f"verdict gate {ctx.node_id!r}: neither the first word of {source} "
                           f"({_lead_word(lines[0])[0]!r}, in its first line {lines[0][:200]!r}) "
                           f"nor its last line ({lines[-1][-200:]!r}) is one of its answers "
                           f"{labels} (its out-edge conditions, or halt); the writer starts the "
                           "text with the answer, or puts it alone on the last line")
    label, reason = parsed
    return Verdict(label, reason=reason)


# ── a verdict the writer did not name: asked again (`node_retry.settle_verdict`) ──

#: The fresh call an agent gets when the file a verdict gate reads from it names no
#: verdict: its own answer, and the gate's answers to reply with, alone.
VERDICT_REASK = (
    "You were asked to start your answer with one word: {labels}. Your answer, below, "
    "starts with none of them and does not end with one alone on its last line, so the "
    "pipeline cannot read which one it decides.\n\n<your-answer>\n{text}\n</your-answer>"
    "\n\nReply with only the one word your answer decides: {labels}. Nothing else.")
#: How much of the answer the re-ask quotes: its start and its end, where verdicts are.
REASK_HEAD_CHARS, REASK_TAIL_CHARS = 2000, 8000
#: The line written under the verdict a re-ask named, above the answer it decides: the
#: gate's reason, and so the item's record, says how the verdict was read.
REASKED_NOTE = ("[refactory: the answer below named no verdict; asked again for the word "
                "alone, {node} answered {label!r}]")
#: The same when the re-ask named none either and the gate's declared way on is taken.
UNREADABLE_NOTE = ("[refactory: the answer below named no verdict, also when {node} was asked "
                   "again ({why}); gate {gate!r} takes {label!r}, as it does when its loop "
                   "cannot settle (on_exhausted: continue)]")


def reask_prompt(text: str, labels: Sequence[str]) -> str:
    """The re-ask (`VERDICT_REASK`) for an answer ``text`` that named none of ``labels``;
    a long answer is quoted by its start and its end."""
    body = str(text or "").strip()
    if len(body) > REASK_HEAD_CHARS + REASK_TAIL_CHARS:
        cut = len(body) - REASK_HEAD_CHARS - REASK_TAIL_CHARS
        body = (f"{body[:REASK_HEAD_CHARS]}\n[... {cut} characters left out ...]\n"
                f"{body[-REASK_TAIL_CHARS:]}")
    return VERDICT_REASK.format(labels=" or ".join(labels), text=body)


def names_verdict(text: str, labels: Sequence[str]) -> bool | None:
    """Whether ``text`` names one of ``labels`` as a verdict gate reads it
    (`parse_verdict`): ``True``, ``False`` when it names none, ``None`` when it names two
    (which the gate refuses as it is: a re-ask would only add a third)."""
    try:
        return parse_verdict(text, list(labels)) is not None
    except SnippetError:
        return None


# ── the shared grader-secret scan (E-secret) ──────────────────────────────


def _normal(text: str) -> str:
    return " ".join(str(text).casefold().split())


def secret_in(text: str, secrets: Any) -> str | None:
    """The first grader secret ``text`` contains, compared case- and whitespace-blind,
    or ``None``. Best effort: it catches a value pasted into code, not one rebuilt from
    pieces; the control that holds is that grader fields never reach a node's inputs
    (V17 and the stripped item file)."""
    haystack = _normal(text)
    for secret in sorted(secrets or (), key=lambda s: (-len(s), s)):
        needle = _normal(secret)
        if needle and needle in haystack:
            return secret
    return None
