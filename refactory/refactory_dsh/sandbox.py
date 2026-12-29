"""Running code we did not write.

create-mode writes Python and then we run it. Nothing sandboxed it: `check_package`
imported the generated package into the driver process to validate it, and the smoke
run executed it in-process too. Hand-written modes are trusted; a generated package
is not, and that distinction only appeared when create-mode existed.

Two bars, because they catch different things:

- **Validation without execution.** A generated package is parsed, not imported. An
  AST check guarantees it is syntactically valid, declares a `PACKAGE`, and declares
  its modes and operations -- which is what most broken generations actually are --
  and it guarantees it without running a line of the model's code.
- **Execution under limits.** The smoke run is a real execution, so it happens in a
  subprocess with resource limits, a scrubbed environment and a working directory
  it cannot escape.

The old system sandboxed the candidate program (`srf/ops/common/sandbox.py`, under
firejail or gvisor). This is the same idea for a different artifact.
"""

from __future__ import annotations

import ast
import collections
import contextvars
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from refactory_dsh import registry
from refactory_dsh.paths import project_root, project_for_nodes

#: Ceilings for one sandboxed run. A shell command (`run_command`) is bounded by its
#: inactivity limit (seconds of no stdout/stderr) rather than by the memory and CPU
#: ceilings, which hold for code snippets (#325).
#:
#: Measured silent gaps (PYTHONUNBUFFERED=1, 2026-11-21):
#:   ./install.sh           1.8 s max gap   (18 s total)
#:   pnpm run docs:generate 1.5 s max gap   (4 s total)
#:   pnpm test (vitest)    35.0 s max gap   (79 s total)
#:   pytest -q -n 16       ~60 s max gap   (~1170 s total, estimated from prior runs)
#:
#: 3× the largest gap (60 s) = 180 s, which is today's default.
DEFAULT_TIMEOUT_S = 180
#: Inactivity timeout for smoke passes; stops when no progress for this many seconds.
DEFAULT_MODEL_SMOKE_TIMEOUT_S = 3600
DEFAULT_MEMORY_MB = 2048
DEFAULT_CPU_S = 120
DEFAULT_FILE_MB = 16384

#: The absolute wall-clock backstop for any command, matching the model session backstop
#: (``model.DEFAULT_BACKSTOP_S``).  A command that keeps producing output is not stopped
#: before this.  Overridable with ``REFACTORY_COMMAND_BACKSTOP_S``.
COMMAND_BACKSTOP_S = int(os.environ.get("REFACTORY_COMMAND_BACKSTOP_S", "14400"))

#: What `run_command` keeps of each output stream: all of it up to this many bytes, and
#: beyond it the first part and the last ``OUTPUT_TAIL_BYTES`` with a note of what was
#: left out.  This repository's own full pytest logs measure 0.46-0.64 MB (2026-11-22),
#: so 8 MiB keeps a log more than ten times that size whole.
OUTPUT_KEEP_BYTES = 8 * 1024 * 1024
#: Of a stream longer than ``OUTPUT_KEEP_BYTES``, how much of its end is kept.
OUTPUT_TAIL_BYTES = 1024 * 1024
#: A command whose stdout and stderr together pass this many bytes is stopped, reported
#: as ``output_limit`` with its output kept, as an inactivity or backstop stop is: a
#: logging loop keeps the inactivity limit from firing and would otherwise run to the
#: backstop.  400 times the largest real pytest log above.
OUTPUT_LIMIT_BYTES = 256 * 1024 * 1024
#: How long `run_command` waits, after the command's own process exits, for what it
#: started in the background to close its output, before that is stopped.
EXIT_GRACE_S = 2.0
#: What can stop a command before it exits (`SandboxResult.timeout_kind`).
STOP_KINDS = ("inactivity", "backstop", "output_limit")
#: A watched run (`_run_watched`) started while this holds an event stops, as an
#: inactivity stop does, once the event is set: the package check's runs run at once
#: (`package_check._run_stages`), and one that has failed makes the others moot. Set per
#: thread through the context each run is started in.
CANCEL: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar(
    "refactory_sandbox_cancel", default=None)

#: Where a run nested in a watched sandbox (`run_sandboxed` with ``inactivity``) marks
#: that it is working, relative to the sandbox's directory: the output of its DSH child,
#: which the nested run keeps in its own process (`dsh_runtime.run_on_dsh`), and its
#: own shutdown once it stops for inactivity.
ACTIVITY_FILE = ".refactory/sandbox-activity"
#: How often a watched run's signs of work are looked at (`activity.signs`).
WATCH_INTERVAL_S = 0.5
#: How long a watched sandbox waits, once it has asked its run to stop, before killing
#: it: the run's own shutdown of its DSH child (`owned_process.SHUTDOWN_GRACE_S`) with
#: room to report.
STOP_GRACE_S = 30

#: Shell exit codes for signals that may be the change's own fault (SIGABRT, SIGBUS,
#: SIGSEGV).  Retried once in run_command; if they persist, the base comparison decides
#: whether the crash is the change's fault or infrastructure.
_AMBIGUOUS_SHELL_EXITS = frozenset({134, 135, 139})


def is_signal_crash(result: SandboxResult) -> tuple[bool, str]:
    """Whether a sandbox result is a signal crash that survived run_command's retry.

    Returns (True, signal_label) when the return code is a direct signal
    (rc < 0) or a shell-wrapped SIGABRT/SIGBUS/SIGSEGV (exit 134/135/139).
    run_command already retried once for both cases; a positive return code
    in _AMBIGUOUS_SHELL_EXITS means the retry also crashed.
    """
    rc = result.returncode
    if rc is None:
        return False, ""
    if rc < 0:
        sig_num = -rc
        try:
            sig_name = signal.Signals(sig_num).name
        except (ValueError, KeyError):
            sig_name = f"signal {sig_num}"
        return True, f"killed by {sig_name}"
    if rc in _AMBIGUOUS_SHELL_EXITS:
        sig_num = rc - 128
        try:
            sig_name = signal.Signals(sig_num).name
        except (ValueError, KeyError):
            sig_name = f"signal {sig_num}"
        return True, f"killed by {sig_name}"
    return False, ""

#: Anything whose name looks like a credential is removed from the environment.
#: A generated package has no reason to read a key, and every reason not to.
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")

# ── credential-name detection (single source of truth) ───────────────────
#
# ``is_credential_name`` and ``drop_credentials`` implement the same rule as
# run_shield.sh's ``dropped()``, so ops and agent shells agree on what a
# credential looks like.  A test (``test_credential_parity``) verifies they
# match.  ``_USERINFO_RE`` (defined below, near git-config helpers) covers the
# value side: a URL with embedded credentials.

#: Prefixes that mark a name as a credential regardless of the rest.
_CREDENTIAL_PREFIXES = (
    "SSH_", "AWS_", "AZURE_", "CLOUDSDK_", "DOCKER_", "GH_", "GITHUB_",
    "HUGGING_FACE_", "ANTHROPIC_", "OPENAI_", "TMUX", "DBUS_", "GPG_",
    "WAYLAND_", "KRB5",
)

#: Substrings that mark a name as a credential.
_CREDENTIAL_SUBSTRINGS = (
    "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY", "APIKEY",
    "ASKPASS",
)

#: Suffix patterns.
_CREDENTIAL_SUFFIXES = ("_AUTH",)

#: Exact names.
_CREDENTIAL_EXACT = frozenset({
    "GIT_ASKPASS", "GIT_CONFIG_PARAMETERS", "GOOGLE_APPLICATION_CREDENTIALS",
    "KUBECONFIG", "CONTAINER_HOST", "XDG_RUNTIME_DIR", "DISPLAY",
    "DSH_HOME", "REFACTORY_MODEL_DSH_HOME", "HF_TOKEN", "NETRC",
})


def is_credential_name(name: str) -> bool:
    """Whether ``name`` is a credential-like environment variable.

    Mirrors ``run_shield.sh``'s ``dropped()`` glob patterns so there is one rule
    for both runtimes.  ``drop_credentials`` also strips values that carry
    embedded ``user:password`` URLs (``_USERINFO_RE``).
    """
    if name in _CREDENTIAL_EXACT:
        return True
    for prefix in _CREDENTIAL_PREFIXES:
        if name.startswith(prefix):
            return True
    upper = name.upper()
    for sub in _CREDENTIAL_SUBSTRINGS:
        if sub in upper:
            return True
    for suffix in _CREDENTIAL_SUFFIXES:
        if name.endswith(suffix) or f"{suffix}_" in name:
            return True
    if name.startswith("GIT_SSH"):
        return True
    return False


#: A CI runner's own command files: GitHub Actions points these variables at files it
#: replaces between steps, which hold no key. Their names match a credential prefix
#: (``GITHUB_``), and the files they name are not credentials.
RUNNER_FILE_VARIABLES = frozenset({
    "GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_PATH", "GITHUB_STEP_SUMMARY", "GITHUB_STATE",
    "GITHUB_EVENT_PATH",
})


def names_a_credential_file(name: str) -> bool:
    """Whether the file a variable called ``name`` points at is a credential to hide:
    every credential-like variable (`is_credential_name`: ``GOOGLE_APPLICATION_CREDENTIALS``,
    ``AWS_SHARED_CREDENTIALS_FILE``, ``KUBECONFIG``, ``KRB5CCNAME``, ``KRB5_KTNAME``,
    ``AZURE_CLIENT_CERTIFICATE_PATH`` ...) except a CI runner's own command files
    (`RUNNER_FILE_VARIABLES`)."""
    return is_credential_name(name) and name not in RUNNER_FILE_VARIABLES


#: A URL with embedded ``user:password`` credentials.
_CREDENTIAL_USERINFO_RE = re.compile(r"://[^/:@]+:[^/@]+@")


def declared_key_variables(env: dict[str, str]) -> set[str]:
    """The key variables the run's own provider declarations name (``apiKeyEnv`` in the
    worker context's ``provider_config``): whatever they are called, they are credentials.
    The spine hands them on to node commands by name, for each node's worker."""
    # And the keys a check's trusted parent found and handed down for the run's workers
    # (`run_confine.WORKER_ONLY_ENV`): a built-in provider's among them.
    handed = {name for name in (env.get("REFACTORY_WORKER_ONLY") or "").split(":") if name}
    try:
        providers = (json.loads(env.get("REFACTORY_WORKER_CONTEXT") or "{}") or {}).get("provider_config")
    except (ValueError, AttributeError):
        return handed
    if not isinstance(providers, dict):
        return handed
    return handed | {str(entry["apiKeyEnv"]) for entry in providers.values()
                     if isinstance(entry, dict) and isinstance(entry.get("apiKeyEnv"), str)}


def drop_credentials(env: dict[str, str]) -> dict[str, str]:
    """Return *env* without credential-like entries or URL-embedded passwords.

    Used by both runtimes to strip a package op's environment before it runs.
    Platform ops (``refactory_dsh.*``) are not stripped. A provider's declared key
    variable (`declared_key_variables`) goes too, whatever its name.
    """
    declared = declared_key_variables(env)
    out: dict[str, str] = {}
    for name, value in env.items():
        if is_credential_name(name) or name in declared:
            continue
        if _CREDENTIAL_USERINFO_RE.search(value):
            continue
        out[name] = value
    return out

#: The file the EXIT-trap epilogue writes its final cwd into when it leaves the
#: worktree root.  Parsed from there and stripped from the child's output.
_CWD_SENTINEL_FILE = ".refactory-cwd-sentinel"

#: The environment a sandboxed run is allowed to see. An allowlist, not a denylist:
#: a name nobody thought of is a name that is not passed.
_ALLOWED_ENV = (
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH", "VIRTUAL_ENV",
    "REFACTORY_WORKDIR", "REFACTORY_KNOBS", "DSH_WORKFLOW_NODE", "SYSTEMROOT",
    "REFACTORY_BUDGET_LEDGER", "REFACTORY_PYTHON_BIN", "REFACTORY_CONFINED_RUNS", "REFACTORY_HOME",
    # The person's choice to run built packages unconfined (`workspace.UNCONFINED_OPT_IN`),
    # and what the shield hands down to a process it holds (`run_confine`).
    "REFACTORY_WORKSPACE_SANDBOX", "REFACTORY_SHIELDED", "REFACTORY_COVERED_PATHS",
    "REFACTORY_ALSO_WRITES",
    # The mark of an agent's command (`workspace.AGENT_SHELL_ENV`): a sandboxed run it
    # starts is still that agent's, and is refused a mode run the same way.
    "REFACTORY_AGENT_SHELL",
    # Where packages' own libraries were built (`package_env.ROOT_ENV`): a sandboxed run's
    # HOME is its folder, so it is told the parent's cache rather than looking under it.
    "REFACTORY_PACKAGE_ENVS",
    # HOME is overridden to workdir; without PYTHONUSERBASE the subprocess loses
    # user-installed packages that the driver can import (e.g. structlog).
    "PYTHONUSERBASE",
    "PYTHONDONTWRITEBYTECODE",
    # Numeric-library thread counts: OpenBLAS/MKL size internal buffers per CPU;
    # under a memory cap on many-core machines the allocation fails.  Let a caller
    # override the sandbox's default.
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
)


class SandboxError(RuntimeError):
    """A sandboxed run could not be carried out."""


class ModelKeyMissing(SandboxError):
    """A check that runs a package with a model cannot start: the key of the run's
    provider is not set anywhere. The environment's to fix, in plain words; never a
    finding about the package, and never sent back to its builder."""


@dataclass
class SandboxResult:
    """What a sandboxed run produced."""

    ok: bool
    payload: dict[str, Any] = field(default_factory=dict)
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    timeout_s: int | None = None
    elapsed_s: float | None = None
    progress: dict[str, Any] = field(default_factory=dict)
    prep_failure: dict[str, Any] | None = None
    cwd_outside: str | None = None
    change_caused_prep: dict[str, Any] | None = None
    #: When ``timed_out`` is True, what stopped the command: ``'inactivity'`` (no output
    #: for the inactivity limit), ``'backstop'`` (the absolute wall-clock cap),
    #: ``'output_limit'`` (more output than ``OUTPUT_LIMIT_BYTES``), or ``None`` (a
    #: budget-exhaustion or legacy timeout).
    timeout_kind: str | None = None
    #: Bytes the command wrote to stdout and stderr together, when `run_command` ran it.
    output_bytes: int | None = None

    def stop_reason(self) -> str:
        """What stopped a command before it exited, in words; empty when nothing did."""
        if not self.timed_out or self.timeout_kind not in STOP_KINDS:
            return ""
        if self.timeout_kind == "inactivity":
            return f"inactivity, {self.timeout_s}s silent"
        if self.timeout_kind == "output_limit":
            return f"output limit, {self.output_bytes or 0} bytes of output"
        elapsed = f" {self.elapsed_s:.0f}s elapsed" if self.elapsed_s is not None else ""
        return f"backstop,{elapsed}"

    def problem(self) -> str:
        if self.timed_out:
            stopped = self.stop_reason()
            if stopped:
                tail = output_tail(self.stdout, self.stderr, 5)
                suffix = f" — last output:\n{tail}" if tail else ""
                verb = "stopped" if self.timeout_kind == "output_limit" else "timed out"
                return f"{verb} ({stopped}){suffix}"
            limit = f" of {self.timeout_s}s" if self.timeout_s is not None else ""
            return f"the run exceeded its time limit{limit}; partial artifacts remain in the workdir"
        if self.returncode != 0:
            tail = self.stderr.strip().splitlines()
            return tail[-1] if tail else f"exit {self.returncode}"
        return ""


def output_tail(stdout: str | None, stderr: str | None, n: int) -> str:
    """The last *n* non-empty lines of each stream, each line labelled with its stream.

    For the messages a stopped command leaves: what it printed last can be on either
    stream (pytest reports on stdout, a build tool on stderr), so both are kept.
    """
    if n <= 0:
        return ""
    out: list[str] = []
    for label, text in (("stdout", stdout), ("stderr", stderr)):
        lines = [line for line in (text or "").splitlines() if line.strip()]
        out.extend(f"[{label}] {line}" for line in lines[-n:])
    return "\n".join(out)


def timeout_output(result: SandboxResult, n: int = 200) -> str:
    """The text of ``timeout-output.txt`` for a command stopped before it exited.

    Why it was stopped, then the last *n* lines of each stream, labelled (`output_tail`).
    """
    elapsed = f"{result.elapsed_s:.0f}" if result.elapsed_s is not None else "unknown"
    limit = result.timeout_s if result.timeout_s is not None else "unknown"
    header = (f"Stopped: {result.stop_reason() or 'timeout'} "
              f"(elapsed {elapsed}s, inactivity limit {limit}s)")
    return header + "\n\n" + output_tail(result.stdout, result.stderr, n) + "\n"


class _Output:
    """One output stream of a command, kept within ``keep`` bytes.

    Whole up to ``keep`` bytes; beyond that, the first ``keep - tail`` bytes and the
    last ``tail`` bytes, with a note of how much was left out between them.  Chunks are
    appended as they arrive and never re-copied, so reading is linear in the output.
    """

    def __init__(self, keep: int, tail: int) -> None:
        self.tail_cap = max(0, min(tail, keep))
        self.head_cap = max(0, keep - self.tail_cap)
        self.head = bytearray()
        self.tail: collections.deque[bytes] = collections.deque()
        self.tail_len = 0
        self.total = 0
        self.lock = threading.Lock()

    def add(self, chunk: bytes) -> None:
        with self.lock:
            self.total += len(chunk)
            room = self.head_cap - len(self.head)
            if room > 0:
                self.head += chunk[:room]
                chunk = chunk[room:]
            if not chunk:
                return
            self.tail.append(chunk)
            self.tail_len += len(chunk)
            # Drop whole chunks from the front while what remains still covers the cap.
            while self.tail and self.tail_len - len(self.tail[0]) >= self.tail_cap:
                self.tail_len -= len(self.tail.popleft())

    def text(self) -> str:
        """The kept output, decoded, with newlines normalised as ``text=True`` did."""
        with self.lock:
            tail = b"".join(self.tail)
            if self.tail_len > self.tail_cap:
                tail = tail[self.tail_len - self.tail_cap:]
            dropped = self.total - len(self.head) - len(tail)
            parts = [bytes(self.head)]
        if dropped > 0:
            parts.append(f"\n[... {dropped} bytes of output not kept ...]\n".encode())
        parts.append(tail)
        decoded = b"".join(parts).decode("utf-8", errors="replace")
        return decoded.replace("\r\n", "\n").replace("\r", "\n")


def _drain(pipe: Any, output: _Output, activity: list[float]) -> None:
    """Read *pipe* to its end in chunks into *output*, noting when output last arrived."""
    try:
        fd = pipe.fileno()
    except (OSError, ValueError):
        return
    while True:
        try:
            chunk = os.read(fd, 65536)
        except (OSError, ValueError):
            return
        if not chunk:
            return
        activity[0] = time.monotonic()
        output.add(chunk)


# ── validation without execution ───────────────────────────────────────────
def missing_init(root: Path) -> str:
    """Why a package root has no `__init__.py`, and what it holds instead.

    A package emitted with project-relative paths nests inside itself, and the
    failure then reads as a missing file four directories away from the mistake. The
    message therefore names the root it looked in, what that root holds, and the
    convention the answer was supposed to follow.
    """
    found = sorted(entry.name for entry in root.iterdir())[:8]
    return (
        f"__init__.py is missing from the package root {root}; it holds "
        f"{', '.join(found) if found else 'nothing'}. Paths in an emit answer are "
        "relative to the package root, so `__init__.py` means exactly `__init__.py`."
    )


def _says_why_unscored(cls: ast.ClassDef) -> bool:
    """Whether a mode class sets ``unscored_reason`` in its body (``nn.Mode``'s
    declaration that it is unscored on purpose). A string literal must be non-empty;
    any other value is left to the loaded-package check, which reads the real value."""
    for node in cls.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if not any(getattr(t, "id", "") == "unscored_reason" for t in targets):
            continue
        if isinstance(value, ast.Constant):
            return isinstance(value.value, str) and bool(value.value.strip())
        return value is not None
    return False

class _SafeProblem(str):
    """A structural problem that is about safety, not soundness: the package would run
    code the check cannot read (`ast_check`) or change the platform it runs on
    (`hygiene.platform_patch_problems`). Text like any other problem; its type is what
    gives the send-back its gate (`package_check.structural_gate`)."""


def ast_check(name: str, project: Path | None = None) -> list[str]:
    """Everything wrong with a package that can be seen without importing it.

    Scans all ``*.py`` files recursively (C12 fix: subdirectories were missed).
    Uses :func:`snippet.has_dangerous_calls` for the exec/eval/compile walk so the
    detection is shared with the per-code-node static check (V18).
    """
    from refactory_dsh.snippet import has_dangerous_calls

    project = Path(project or project_for_nodes())
    root = registry.where(name, project)
    problems: list[str] = []
    if root is None:
        return [f"no package {name!r} in either root"]
    files = sorted(root.rglob("*.py"))
    if not (root / "__init__.py").exists():
        return [missing_init(root)]

    parsed: dict[str, ast.Module] = {}
    for path in files:
        relative = path.relative_to(root)
        try:
            parsed[str(relative)] = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError as exc:
            problems.append(f"{relative} does not parse: line {exc.lineno}: {exc.msg}")
    if problems:
        return problems

    init = parsed["__init__.py"]
    packages = [
        node for node in init.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") == "PACKAGE" for t in node.targets)
    ]
    if not packages:
        problems.append("__init__.py does not assign PACKAGE at module level")
    else:
        text = ast.unparse(packages[0].value)
        if "Package(" not in text:
            problems.append("PACKAGE is not built by Package(...)")
        if f"name=" not in text.replace(" ", ""):
            problems.append("PACKAGE does not declare a name")
        if "modes=" not in text.replace(" ", ""):
            problems.append("PACKAGE declares no modes")

    mode_classes = {
        cls.name: cls
        for module in parsed.values()
        for cls in module.body
        if isinstance(cls, ast.ClassDef)
    }
    if not mode_classes:
        problems.append("no class is declared anywhere in the package")
    for class_name, cls in sorted(mode_classes.items()):
        methods = {
            node.name for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        bases = {ast.unparse(base) for base in cls.bases}
        declared = any("Mode" in base for base in bases)
        if declared and "build" not in methods:
            problems.append(f"class {class_name} looks like a Mode but declares no build()")
        if declared and "score" not in methods and not _says_why_unscored(cls):
            problems.append(
                f"class {class_name} looks like a Mode but declares no score(), so it "
                "produces no signal; define score(), or set unscored_reason to say why "
                "it is unscored on purpose"
            )

    # Code the check cannot read before it runs: a problem of safety (`_SafeProblem`).
    for rel_path, module in sorted(parsed.items()):
        for issue in has_dangerous_calls(module):
            problems.append(_SafeProblem(
                f"{rel_path}: {issue}; a generated package is not run with that reach"))
        for node in ast.walk(module):
            if isinstance(node, ast.Call):
                called = ast.unparse(node.func)
                if called == "__import__":
                    problems.append(_SafeProblem(
                        f"{rel_path}: the package calls __import__(); a generated package "
                        "is not run with that reach"
                    ))
    return sorted(set(problems))


# ── execution under limits ─────────────────────────────────────────────────
def is_secret(name: str) -> bool:
    """Whether an environment name looks like a credential, which a sandboxed run never sees."""
    return any(marker in name.upper() for marker in _SECRET_MARKERS)


#: What in a git setting passed through the environment (`GIT_CONFIG_KEY_n` and its
#: value) marks it as a credential: an extra header carries a token, a credential
#: helper or a URL may carry a password.
_GIT_CONFIG_SECRETS = (
    "EXTRAHEADER", "CREDENTIAL", "TOKEN", "PASSWORD", "AUTH", "SECRET",
    "SSHCOMMAND", "ASKPASS",
)

_USERINFO_RE = _CREDENTIAL_USERINFO_RE


def _git_config_is_secret(key: str, value: str) -> bool:
    """Whether a git config key/value pair looks like a credential."""
    combined = f"{key} {value}".upper()
    if any(marker in combined for marker in _GIT_CONFIG_SECRETS):
        return True
    if _USERINFO_RE.search(value):
        return True
    return False


def git_config_env(source: dict[str, str], kept: dict[str, str]) -> dict[str, str]:
    """``kept`` with git's environment configuration whole or not at all (C63).

    git reads ``GIT_CONFIG_COUNT`` settings from ``GIT_CONFIG_KEY_<n>`` and
    ``GIT_CONFIG_VALUE_<n>``, and refuses to start ("missing config key") when the count
    names one that is missing. A name filter that drops ``*KEY*`` as a secret kept the
    count and the values and dropped the keys. Here the set from ``source`` is kept when
    it is complete and no setting looks like a credential (`_GIT_CONFIG_SECRETS`,
    `_USERINFO_RE`), and dropped whole otherwise.
    """
    out = {name: value for name, value in kept.items()
           if name != "GIT_CONFIG_COUNT" and not name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))}
    try:
        count = int(source.get("GIT_CONFIG_COUNT", ""))
    except ValueError:
        return out
    if count < 0:
        return out
    whole = {"GIT_CONFIG_COUNT": str(count)}
    for index in range(count):
        key, value = source.get(f"GIT_CONFIG_KEY_{index}"), source.get(f"GIT_CONFIG_VALUE_{index}")
        if key is None or value is None:
            return out
        if _git_config_is_secret(key, value):
            return out
        whole.update({f"GIT_CONFIG_KEY_{index}": key, f"GIT_CONFIG_VALUE_{index}": value})
    return {**out, **whole}


def scrub(env: dict[str, str] | None = None) -> dict[str, str]:
    """The environment a sandboxed run sees: an allowlist, with secrets dropped.

    The caller's PATH passes through the allowlist unchanged; the worker
    environment or check environment has already set it to the target's Python.
    """
    from refactory_dsh.paths import project_root

    source = dict(os.environ if env is None else env)
    out: dict[str, str] = {}
    for name in _ALLOWED_ENV:
        if name not in source:
            continue
        if is_secret(name):
            continue
        out[name] = source[name]
    return out


def _limits(memory_mb: int, cpu_s: int, file_mb: int, *,
            address_space: bool = True):  # pragma: no cover - posix only
    """A preexec that caps what the child can consume.

    ``memory_mb`` caps the heap (RLIMIT_DATA) and, unless ``address_space`` is false,
    the whole address space (RLIMIT_AS). Node reserves address space it never uses, so
    a child that starts Node keeps the heap cap and drops only the address-space one.

    ``cpu_s`` is the soft CPU limit, and the hard limit is one second above it: Linux
    sends SIGKILL, not SIGXCPU, when a process reaches a hard limit equal to its soft
    one, and a CPU limit ended by SIGKILL cannot be told from any other kill
    (`_ended_by`). macOS sends SIGXCPU either way.
    """
    import resource

    def apply() -> None:
        # Cap RLIMIT_CPU at the system's hard limit — a non-root process cannot
        # raise its hard limit, so setrlimit would silently fail.
        soft, ceiling = cpu_s, cpu_s + 1
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            if hard != resource.RLIM_INFINITY and ceiling > hard:
                ceiling = hard
                soft = min(cpu_s, max(hard - 1, 1))
        except (ValueError, OSError):
            pass
        caps = (
            (resource.RLIMIT_CPU, (soft, ceiling)),
            # SIGXCPU (and SIGXFSZ) end a process with a core dump by default; a sandboxed
            # child leaves none.
            (resource.RLIMIT_CORE, (0, 0)),
            (resource.RLIMIT_FSIZE, (file_mb * 1024 * 1024,) * 2),
        )
        for which, value in caps:
            try:
                resource.setrlimit(which, value)
            except (ValueError, OSError):
                pass
        for attribute, value in (
            *((("RLIMIT_AS", memory_mb * 1024 * 1024),) if address_space else ()),
            ("RLIMIT_DATA", memory_mb * 1024 * 1024),
        ):
            which = getattr(resource, attribute, None)
            if which is None or memory_mb <= 0:
                continue
            try:
                resource.setrlimit(which, (value, value))
            except (ValueError, OSError):
                pass
        try:
            os.setsid()
        except OSError:
            pass

    return apply


def _data_limit_mb() -> int:
    """The heap cap this process runs under (RLIMIT_DATA, which everything it starts
    inherits), in MB; 0 when it has none."""
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_DATA)
    except (ImportError, AttributeError, ValueError, OSError):
        return 0
    return 0 if soft == resource.RLIM_INFINITY else max(soft // (1024 * 1024), 1)


def _jvm_heap_option(memory_mb: int) -> str:
    """The JVM option that keeps a JVM's heap inside a heap cap of ``memory_mb``
    (`_limits`), or '' for no cap.

    A JVM sizes its heap from the machine's memory, not from its limits: by default it
    commits a sixty-fourth of RAM at once and grows to a quarter. On a 97 GB machine that
    is 1.5 GB at the start, and under the 2,048 MB cap a Maven build of a two-class
    project died before compiling ("insufficient memory for the Java Runtime Environment
    ... committing reserved memory", measured 2026-12-12). Half the cap goes to the heap;
    the rest is left for what else the cap counts (thread stacks, metaspace, the JIT's
    code). A ``-Xmx`` a build gives its own JVMs on their command line still wins."""
    return f"-Xmx{max(memory_mb // 2, 64)}m" if memory_mb > 0 else ""


def _apply_forwarded(child_env: dict[str, str], forwarded: dict[str, str] | None) -> None:
    """Add the environment a declared tool needs, after containment is set.

    Applied last because it exists to *undo* one effect of containment: ``HOME`` is
    rewritten to the working directory, and a per-user toolchain manager -- elan,
    rustup, pyenv, nvm -- finds its installation through ``HOME``. Only a package's
    own declaration, read by the driver, reaches here.

    The secret filter still applies. A declaration is our own code, but the rule
    "no secret enters a sandbox" is not worth making an exception to for a tool,
    and a tool that needed a credential to *run* would be a different design.
    """
    for name, value in (forwarded or {}).items():
        if is_secret(name):
            continue
        child_env[name] = value


def _progress_at(workdir: Path) -> dict[str, Any]:
    """Read existing runtime progress without inventing a completion count."""
    progress: dict[str, Any] = {}
    for key, relative in (("runtime", ".refactory/progress.json"), ("item", "current_item.json")):
        try:
            value = json.loads((workdir / relative).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(value, dict):
            continue
        if key == "item":
            progress["current_item_id"] = value.get("id")
        else:
            progress["next_node"] = value.get("node")
            progress["recorded_steps"] = value.get("steps")
    return progress


def refactory_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """``scrub(env)`` with refactory's own interpreter first on PATH.

    For a check of an artifact built for refactory outside any worktree (create mode, a
    fast run with no target): its ``python`` must import ``refactory_dsh`` however the
    launching shell's PATH reads, and `scrub` does not add it. Its Python writes
    unbuffered (``PYTHONUNBUFFERED``), as a worktree check's does
    (`worktree.check_environment`): output held in a pipe's buffer looks like silence to
    `run_command`'s inactivity limit.
    """
    from refactory_dsh.paths import venv_bin

    out = scrub(env)
    bindir = str(venv_bin())
    rest = [entry for entry in out.get("PATH", "").split(os.pathsep) if entry and entry != bindir]
    out["PATH"] = os.pathsep.join([bindir, *rest])
    out["VIRTUAL_ENV"] = str(Path(bindir).parent)
    out["PYTHONUNBUFFERED"] = "1"
    return out


def run_sandboxed(
    code: str,
    *,
    workdir: Path,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    memory_mb: int = DEFAULT_MEMORY_MB,
    cpu_s: int = DEFAULT_CPU_S,
    file_mb: int = DEFAULT_FILE_MB,
    env: dict[str, str] | None = None,
    forwarded: dict[str, str] | None = None,
    address_space: bool = True,
    inactivity: bool = False,
    backstop_s: float | None = None,
    nested_watch: bool = False,
    runner: tuple[str, ...] = (),
    worker_keys: dict[str, str] | None = None,
) -> SandboxResult:
    """Run a snippet in a subprocess with resource limits (not for model-written code).

    ``worker_keys`` are the keys of the run's model providers, found by the caller before
    the environment is scrubbed (`model_worker_keys`): the one exception to "no secret
    enters a sandbox", for a snippet that drives a run with a model. They are named in
    `run_confine.WORKER_ONLY_ENV`, so the run hands them to its model workers only: a
    package's code and an agent's commands never see them.

    Resource limits only — no filesystem confinement, unless ``runner`` puts one in
    front of it (`smoke` passes `run_confine.code_shield`'s). For model-written code
    use :func:`snippet.execute <refactory_dsh.snippet.execute>` or
    :func:`snippet.check_claim <refactory_dsh.snippet.check_claim>` instead (C12).

    A subprocess rather than a thread or a same-process guard, because the thing
    being contained is *code*: only a separate process can be killed, capped and
    given its own working directory. ``address_space=False`` keeps the heap cap and
    drops the address-space cap (`_limits`).

    ``timeout_s`` is a wall clock unless ``inactivity`` is set (a smoke's choice,
    `smoke`): the run is then stopped only after ``timeout_s`` seconds with no sign of
    work -- its own output, or the run's signs of work in ``workdir`` (`activity.signs`)
    -- or at ``backstop_s`` of wall time (`_run_watched`). ``nested_watch`` says the
    snippet runs a watched run of its own (a model smoke's `run_on_dsh`), which looks at
    those signs and marks what it sees in ``ACTIVITY_FILE``: the sandbox then reads only
    that mark, so the run is looked at in one place.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    child_env = scrub(env)
    if "REFACTORY_PACKAGE_ENVS" not in child_env:
        from refactory_dsh.package_env import envs_root

        child_env["REFACTORY_PACKAGE_ENVS"] = str(envs_root())  # resolved with the real HOME
    if "PYTHONUSERBASE" not in child_env:
        import site
        child_env["PYTHONUSERBASE"] = os.environ.get("PYTHONUSERBASE") or site.USER_BASE
    child_env["HOME"] = str(workdir)
    refactory_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = f"{refactory_root}:{existing_pp}" if existing_pp else refactory_root
    _apply_forwarded(child_env, forwarded)
    if sys.platform != "win32":
        # A JVM the snippet starts (a mode's Maven or Gradle build) is told the heap cap
        # set below, which it would not find out by itself (`_jvm_heap_option`).
        capped = min(memory_mb, _data_limit_mb() or memory_mb)
        child_env["JAVA_TOOL_OPTIONS"] = " ".join(
            part for part in (child_env.get("JAVA_TOOL_OPTIONS", ""), _jvm_heap_option(capped)) if part)
        if not child_env["JAVA_TOOL_OPTIONS"]:
            del child_env["JAVA_TOOL_OPTIONS"]
    if sys.platform != "win32":
        _threads = str(min(4, os.cpu_count() or 4))
        for _tvar in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            child_env.setdefault(_tvar, _threads)
    if worker_keys:
        from refactory_dsh.run_confine import WORKER_ONLY_ENV

        child_env.update(worker_keys)
        child_env[WORKER_ONLY_ENV] = ":".join(sorted(worker_keys))
    kwargs: dict[str, Any] = {}
    if sys.platform != "win32":
        kwargs["preexec_fn"] = _limits(memory_mb, cpu_s, file_mb, address_space=address_space)
    if inactivity:
        return _run_watched(
            [*runner, sys.executable, "-c", code], workdir=workdir, env=child_env, timeout_s=timeout_s,
            backstop_s=backstop_s if backstop_s is not None else min(4 * timeout_s, COMMAND_BACKSTOP_S),
            nested_watch=nested_watch, cpu_s=cpu_s,
            **kwargs,
        )
    started = time.monotonic()
    try:
        if child_env.get("REFACTORY_BUDGET_LEDGER"):
            from refactory_dsh.owned_process import run_owned

            result = run_owned(
                [*runner, sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=str(workdir), env=child_env, timeout=timeout_s,
                label="budgeted validation", **kwargs,
            )
        else:
            result = run_in_session([*runner, sys.executable, "-c", code], timeout_s,
                                     cwd=str(workdir), env=child_env, **kwargs)
    except subprocess.TimeoutExpired as exc:
        return SandboxResult(
            ok=False,
            timed_out=True,
            returncode=124,
            timeout_s=timeout_s,
            elapsed_s=round(time.monotonic() - started, 3),
            progress=_progress_at(workdir),
            stdout=(exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
            stderr=f"timed out after {timeout_s}s",
        )
    payload: dict[str, Any] = {}
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            payload = loaded
            break
    return SandboxResult(
        ok=result.returncode == 0,
        timeout_s=timeout_s,
        elapsed_s=round(time.monotonic() - started, 3),
        payload=payload,
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
    )


def run_in_session(argv: list[str], timeout_s: float, **kwargs: Any) -> subprocess.CompletedProcess:
    """Run ``argv`` to its end or ``timeout_s``; the shield's macOS runner ends with its group.

    ``subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)``, but for the
    shield's runner on macOS. The child may be the shield's runner (``runner``, `run_confine.code_shield`), which on
    macOS starts the code as its background job (`run_shield.sh`'s ``seatbelt`` arm):
    killing only the runner left the code running and the runner's folder behind. That
    runner leads a session of its own (`run_confine.leads_group`), and its whole group is
    ended on a timeout or an interruption (`activity.end_started`). Any other child stays
    in this process's group, as ``subprocess.run`` leaves it, and is killed alone."""
    from refactory_dsh import activity, run_confine

    own = os.name == "posix" and run_confine.leads_group(argv)
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=own, **kwargs)
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except BaseException as stopped:
        if own:
            out, _ = activity.end_started(proc)
        else:
            proc.kill()
            out, _ = proc.communicate()
        if isinstance(stopped, subprocess.TimeoutExpired):
            stopped.stdout = out
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def _signs_of_work(workdir: Path, env: dict[str, str], *, nested_watch: bool) -> Any:
    """What `_run_watched` compares: the mark a nested watched run leaves in
    ``ACTIVITY_FILE``, or, with none, the run's own signs of work (`activity.signs`);
    never the run's budget ledger."""
    return _signs_watch(workdir, env, nested_watch=nested_watch)()


def _signs_watch(workdir: Path, env: dict[str, str], *, nested_watch: bool) -> Any:
    """A look at `_signs_of_work`, with what it reads resolved once."""
    from refactory_dsh import activity

    if nested_watch:
        mark = workdir / ACTIVITY_FILE

        def _mark() -> int | None:
            try:
                return mark.stat().st_mtime_ns
            except OSError:
                return None

        return _mark
    return activity.Watch(workdir, ignore=(env.get("REFACTORY_BUDGET_LEDGER"),)).look


def mark_activity(path: Path) -> None:
    """Leave the mark `_run_watched` reads as work: the time, in ``path``.

    For a run nested inside a watched sandbox (a smoke's DSH run,
    `dsh_runtime.run_on_dsh`), whose output its own process keeps.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(time.time_ns()))
    except OSError:
        pass


def _stop_watched(proc: subprocess.Popen, workdir: Path) -> bool:
    """Ask a watched run to stop and give it ``STOP_GRACE_S`` to do so; then kill its group.

    Only the direct child is asked, as `owned_process.shutdown` asks: a smoke's process
    shuts its own DSH run down in that window. Whatever is left in its process group is
    killed afterwards either way. Returns whether the child had to be killed.
    """
    try:
        proc.terminate()
    except ProcessLookupError:
        pass
    forced = False
    try:
        proc.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        forced = True
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    elif forced:
        proc.kill()
    _end_left_behind(proc, workdir, own_group=False)
    if forced:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    return forced


def _end_left_behind(proc: subprocess.Popen, workdir: Path, *, own_group: bool = True) -> None:
    """End what a watched run left running once its process is gone, however it went:
    what is left in its own process group, and the groups its nested run recorded --
    the DSH child and each node command (`activity.end_recorded`), which a process that
    died (a CPU limit, a kill) could not end itself."""
    from refactory_dsh import activity

    if own_group and os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    activity.end_recorded(activity.watch_dir(workdir))


def _ended_by(returncode: int | None, cpu_s: int | None) -> str:
    """Why a watched run's process ended, when a signal ended it, for the person."""
    if returncode is None or returncode >= 0:
        return ""
    number = -returncode
    if number == getattr(signal, "SIGXCPU", None):
        limit = f" ({cpu_s} s of CPU time per process)" if cpu_s else ""
        return f"the smoke hit its CPU limit{limit}"
    try:
        name = signal.Signals(number).name
    except ValueError:
        name = f"signal {number}"
    return f"the smoke's process was ended by {name}"


def _run_watched(
    argv: list[str],
    *,
    workdir: Path,
    env: dict[str, str],
    timeout_s: int,
    backstop_s: float,
    nested_watch: bool = False,
    cpu_s: int | None = None,
    **kwargs: Any,
) -> SandboxResult:
    """`run_sandboxed` with an inactivity limit and a wall-clock backstop.

    Work is any output, or a change in the run's signs of work (`_signs_of_work`). A run
    stopped for either limit is asked to stop and given ``STOP_GRACE_S`` before it is
    killed (`_stop_watched`); a kill says that its cleanup is unconfirmed, as
    `owned_process.shutdown` does. A run that stopped itself for one of these limits
    reports it in its payload's ``timeout_kind``, which is returned as the result's. A
    run whose process ended any other way -- its CPU limit, a signal, a crash -- has
    what it left running ended the same way (`_end_left_behind`), and a signal says
    which (`_ended_by`).
    """
    from refactory_dsh import activity as activity_module
    from refactory_dsh.owned_process import _termination_as_exit

    started = time.monotonic()
    out = _Output(OUTPUT_KEEP_BYTES, OUTPUT_TAIL_BYTES)
    err = _Output(OUTPUT_KEEP_BYTES, OUTPUT_TAIL_BYTES)
    activity = [started]
    with _termination_as_exit():
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(workdir), env=env,
            start_new_session=os.name == "posix", **kwargs,
        )
        readers = [threading.Thread(target=_drain, args=(pipe, sink, activity), daemon=True,
                                    name="sandbox-drain")
                   for pipe, sink in ((proc.stdout, out), (proc.stderr, err))]
        for reader in readers:
            reader.start()
        look = _signs_watch(workdir, env, nested_watch=nested_watch)
        interval = activity_module.look_interval(timeout_s, WATCH_INTERVAL_S)
        seen = look()
        look_at = started + WATCH_INTERVAL_S
        stop: str | None = None
        cancel = CANCEL.get()
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if cancel is not None and cancel.is_set():
                    stop = "cancelled"
                    break
                if now >= look_at:
                    current = look()
                    if current != seen:
                        seen, activity[0] = current, now
                    look_at = now + interval
                if now - activity[0] >= timeout_s:
                    stop = "inactivity"
                elif now - started >= backstop_s:
                    stop = "backstop"
                if stop is not None:
                    break
                time.sleep(0.05)
        except BaseException:
            _stop_watched(proc, workdir)
            for reader in readers:
                reader.join(timeout=5)
            raise
        if stop is not None:
            forced = _stop_watched(proc, workdir)
            for reader in readers:
                reader.join(timeout=5)
            note = (f"timed out (backstop) after {round(backstop_s)}s, the backstop of its "
                    f"{timeout_s}s inactivity limit" if stop == "backstop" else
                    f"timed out ({stop}) after {timeout_s}s" if stop != "cancelled" else
                    "stopped: a run beside it failed, so its result was not needed")
            if forced:
                note += (f"; the run did not stop within {STOP_GRACE_S}s of being asked; "
                         "forced exit; child cleanup unconfirmed")
            return SandboxResult(
                ok=False, timed_out=True, returncode=124, timeout_s=timeout_s, timeout_kind=stop,
                elapsed_s=round(time.monotonic() - started, 3), progress=_progress_at(workdir),
                stdout=out.text(), stderr="\n".join(part for part in (err.text().rstrip(), note) if part),
            )
        _end_left_behind(proc, workdir)
        grace_end = time.monotonic() + EXIT_GRACE_S
        for reader in readers:
            reader.join(timeout=max(0.0, grace_end - time.monotonic()))
    stdout, stderr = out.text(), err.text()
    ended = _ended_by(proc.returncode, cpu_s)
    if ended:
        stderr = "\n".join(part for part in (stderr.rstrip(), ended) if part)
    payload: dict[str, Any] = {}
    for line in reversed(stdout.strip().splitlines()):
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            payload = loaded
            break
    inner = payload.get("timeout_kind")
    return SandboxResult(
        ok=proc.returncode == 0,
        timed_out=inner in STOP_KINDS,
        timeout_kind=inner if inner in STOP_KINDS else None,
        timeout_s=timeout_s,
        elapsed_s=round(time.monotonic() - started, 3),
        payload=payload,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def run_command(
    command: str,
    *,
    workdir: Path,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    memory_mb: int = 0,
    cpu_s: int | None = None,
    file_mb: int = DEFAULT_FILE_MB,
    env: dict[str, str] | None = None,
    budget: Any = None,
    home: Path | None = None,
    exact_env: bool = False,
    stdin: Any = None,
    worktree_root: Path | None = None,
) -> SandboxResult:
    """Run a shell command in the sandbox, bounded by inactivity rather than memory.

    A command is what a brief declares as its check ("run the tests", "build it"),
    and it is arbitrary, so it gets the same scrubbed environment and file limit as
    anything else we did not write. It is stopped when it has written nothing to stdout
    or stderr for ``timeout_s`` seconds, at the ``COMMAND_BACKSTOP_S`` wall clock however
    much it writes, or once its output passes ``OUTPUT_LIMIT_BYTES``; the result says
    which (``timeout_kind``) and keeps its output (`_Output`). It has no memory cap
    unless ``memory_mb`` sets one, because V8 reserves far more address space than it
    uses, so Node fails under any practical address-space limit once it starts worker
    threads, as vitest does (#325).
    Its CPU limit, unless ``cpu_s`` sets one, is the backstop on every core, so a test
    runner's worker threads are not stopped before it. When it is stopped, everything
    the command started is stopped with it, not only its shell; so is what it left
    running in the background that still holds its output ``EXIT_GRACE_S`` after it
    exits. ``exact_env``
    runs it with ``env`` as given instead -- a design run's worktree builds its own,
    without refactory's interpreter or variables (`worktree.check_environment`) -- and
    ``home`` moves HOME out of ``workdir``, so tool caches stay out of what is checked.
    ``stdin`` is the command's standard input, empty unless given: a check runs
    unattended, so nothing it runs can read or wait on the launcher's stdin.
    ``worktree_root``, when given, enables cwd-escape detection: an EXIT trap compares
    the command's final working directory with the worktree root (both realpath'd, prefix
    check) and records the directory in ``SandboxResult.cwd_outside`` when it has left.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    child_env = dict(env or {}) if exact_env else scrub(env)
    child_env["HOME"] = str(home or workdir)
    kwargs: dict[str, Any] = {}
    if sys.platform != "win32":
        # RLIMIT_CPU is based on the backstop, not on the inactivity limit, so a
        # long-running active command is not killed by SIGXCPU (PIT-001).
        cpu = cpu_s if cpu_s is not None else math.ceil(COMMAND_BACKSTOP_S) * (os.cpu_count() or 1)
        kwargs["preexec_fn"] = _limits(memory_mb, cpu, file_mb)
    # When the caller wants cwd-escape detection, wrap the command in a shell that
    # installs an EXIT trap: the trap writes the final $PWD to a sentinel file so
    # the sentinel never reaches stdout or stderr.  The command sits on its own
    # line, so comments, `exit` and multi-line commands all work, and the trap
    # fires after `exit` too (#351 I3).
    sentinel_path: Path | None = None
    if worktree_root is not None:
        sentinel_path = workdir / _CWD_SENTINEL_FILE
        sentinel_path.unlink(missing_ok=True)
        wt_real = str(Path(worktree_root).resolve())
        wrapped = (
            f"__refactory_wt_root='{wt_real}'\n"
            f"__refactory_sentinel='{sentinel_path}'\n"
            "trap '__refactory_final=\"$(cd -P . 2>/dev/null && pwd -P)\"; "
            "case \"$__refactory_final\" in \"$__refactory_wt_root\"/*|\"$__refactory_wt_root\") ;; "
            "*) printf \"%s\" \"$__refactory_final\" > \"$__refactory_sentinel\" ;; "
            "esac' EXIT\n"
            f"{command}\n"
        )
    else:
        wrapped = command
    # text=False: reader threads take raw bytes from the pipes (`_drain`), decoded at the end.
    options = dict(shell=True, text=False, cwd=str(workdir), env=child_env,
                   stdin=subprocess.DEVNULL if stdin is None else stdin, **kwargs)

    def _stop_session(proc: subprocess.Popen[bytes], readers: list[threading.Thread]) -> None:
        """Stop everything the command started, then let the readers drain to the end.

        This session was created by this call and contains only this command's shell and
        tools. No descendant discovery or name matching.
        """
        try:
            os.killpg(proc.pid, signal.SIGTERM) if os.name == "posix" else proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        try:
            # Whatever ignored SIGTERM, or outlived its shell, still holds the pipes.
            os.killpg(proc.pid, signal.SIGKILL) if os.name == "posix" else proc.kill()
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=2)
        for reader in readers:
            reader.join(timeout=5)

    def _once() -> tuple[int | None, str, str, str | None, int]:
        """Run the command once: (returncode, stdout, stderr, stop kind, output bytes).

        It is stopped when it has been silent for ``timeout_s``, at the backstop, or once
        its output passes ``OUTPUT_LIMIT_BYTES``; the stop kind says which, with the
        returncode None. A budget stop raises. Each call has its own output and reader
        threads, and joins them before it returns, so a retry shares nothing with it.
        """
        backstop, limit = COMMAND_BACKSTOP_S, OUTPUT_LIMIT_BYTES
        out = _Output(OUTPUT_KEEP_BYTES, OUTPUT_TAIL_BYTES)
        err = _Output(OUTPUT_KEEP_BYTES, OUTPUT_TAIL_BYTES)
        began = time.monotonic()
        proc = subprocess.Popen(wrapped, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=os.name == "posix", **options)
        # activity[0]: when output last arrived (a float assignment, atomic under the GIL).
        activity = [began]
        readers = [threading.Thread(target=_drain, args=(pipe, sink, activity), daemon=True,
                                    name="sandbox-drain")
                   for pipe, sink in ((proc.stdout, out), (proc.stderr, err))]
        for reader in readers:
            reader.start()
        stop: str | None = None
        try:
            while proc.poll() is None:
                if budget is not None:
                    budget.checkpoint()
                now = time.monotonic()
                if out.total + err.total > limit:
                    stop = "output_limit"
                elif now - activity[0] >= timeout_s:
                    stop = "inactivity"
                elif now - began >= backstop:
                    stop = "backstop"
                if stop is not None:
                    break
                time.sleep(0.05)
        except BaseException:
            _stop_session(proc, readers)
            raise
        if stop is not None:
            _stop_session(proc, readers)
            return None, out.text(), err.text(), stop, out.total + err.total
        # The command's own process exited. What it started in the background may still
        # hold the pipes: it gets a short grace to finish, then is stopped as at a timeout,
        # so nothing the command started outlives it.
        grace_end = time.monotonic() + EXIT_GRACE_S
        for reader in readers:
            reader.join(timeout=max(0.0, grace_end - time.monotonic()))
        if any(reader.is_alive() for reader in readers):
            _stop_session(proc, readers)
        return proc.returncode, out.text(), err.text(), None, out.total + err.total

    started = time.monotonic()

    def _stopped(stdout: str, stderr: str, kind: str, total: int) -> SandboxResult:
        if sentinel_path is not None:
            sentinel_path.unlink(missing_ok=True)
        return SandboxResult(
            ok=False, timed_out=True, returncode=124, timeout_s=timeout_s,
            elapsed_s=round(time.monotonic() - started, 3), progress=_progress_at(workdir),
            stdout=stdout, stderr=stderr or f"timed out after {timeout_s}s",
            timeout_kind=kind, output_bytes=total,
        )

    if budget is not None:
        budget.checkpoint()
    returncode, stdout, stderr, kind, total = _once()
    if kind is not None:
        return _stopped(stdout, stderr, kind, total)
    assert returncode is not None
    if returncode < 0:
        # Killed by a signal — retry once; the first death is transient.
        returncode, stdout, stderr, kind, total = _once()
        if kind is not None:
            return _stopped(stdout, stderr, kind, total)
        assert returncode is not None
        if returncode < 0:
            sig_num = -returncode
            try:
                sig_name = signal.Signals(sig_num).name
            except (ValueError, KeyError):
                sig_name = f"signal {sig_num}"
            sig_label = f"killed by {sig_name}"
            if sentinel_path is not None:
                sentinel_path.unlink(missing_ok=True)
            return SandboxResult(
                ok=False,
                timeout_s=timeout_s,
                elapsed_s=round(time.monotonic() - started, 3),
                returncode=returncode,
                stdout=stdout,
                stderr=f"{sig_label}\n{stderr}" if stderr else sig_label,
                output_bytes=total,
            )
    elif returncode in _AMBIGUOUS_SHELL_EXITS:
        # Shell-wrapped SIGABRT/SIGBUS/SIGSEGV — retry once (#377, extended to
        # 128+N shells).  If the retry still crashes, the result falls through to
        # the caller's base comparison, which decides whether the crash is the
        # change's fault or infrastructure.
        returncode, stdout, stderr, kind, total = _once()
        if kind is not None:
            return _stopped(stdout, stderr, kind, total)
        assert returncode is not None
    cwd_outside: str | None = None
    if sentinel_path is not None:
        try:
            cwd_outside = sentinel_path.read_text().strip() or None
        except OSError:
            pass
        finally:
            sentinel_path.unlink(missing_ok=True)
    return SandboxResult(
        ok=returncode == 0,
        timeout_s=timeout_s,
        elapsed_s=round(time.monotonic() - started, 3),
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        cwd_outside=cwd_outside,
        output_bytes=total,
    )


def model_readiness(
    workdir: Path, *, model_context: dict[str, str] | None = None, require_ready: bool = True,
) -> dict[str, Any]:
    """Check the model path after the same scrub/HOME rewrite as real smoke.

    No package is imported and no model is called. Presence is not proof that the
    provider will accept the key; the later real smoke remains mandatory.
    Diagnostic callers may set require_ready=False to receive a known local
    refusal as data. Authoring keeps the default that raises before research.
    """
    from refactory_dsh.model import DshModelClient

    context = model_context if model_context is not None else DshModelClient().context()
    code = (
        "import json\nfrom pathlib import Path\n"
        "from refactory_dsh.model import DshModelClient\n"
        f"print(json.dumps(DshModelClient(**{context!r}).readiness(workdir=Path.cwd(), require_ready={require_ready!r})))\n"
    )
    result = run_sandboxed(code, workdir=workdir, timeout_s=40)
    if not result.ok or not (
        result.payload.get("ready") is True
        or (result.payload.get("ready") is None and result.payload.get("status") == "diagnostic-unavailable")
        or (not require_ready and result.payload.get("status") in ("missing-credential", "invalid-configuration"))
    ):
        import re

        # The probe's own refusal is the last line of its traceback; a person reads the
        # sentence, not the exception class it was raised as.
        problem = re.sub(r"^[A-Za-z_][\w.]*(Error|Exception): ", "", result.problem())
        raise SandboxError(problem or "sandbox model configuration is not ready; run refactory doctor")
    return result.payload


def smoke_backstop_s(timeout_s: float) -> float:
    """The wall-clock backstop of a smoke whose inactivity limit is ``timeout_s``.

    The backstop a command gets (four times its limit, at most ``COMMAND_BACKSTOP_S``),
    plus ``STOP_GRACE_S``, so a smoke with a model reaches its own run's backstop, stops
    and reports first.
    """
    return min(4 * timeout_s, COMMAND_BACKSTOP_S) + STOP_GRACE_S


def smoke_wall_s(timeout_s: float) -> float:
    """The longest one smoke can take: its backstop, then the stop's grace and kill.

    What a node that runs smokes covers per run (`lowering._smoke_envelope_s`), so the
    node's own timeout does not fire before the smoke's stop is reported.
    """
    return smoke_backstop_s(timeout_s) + STOP_GRACE_S + 5


#: The mode's own methods that report or set knob values, or run the mode with them
#: (`nn.Mode`), and attribute lookup itself. An edit's frozen-knob check reads values
#: through them, so a revision that overrides one where the original did not can hide a
#: frozen knob's real value (ea2's builder shipped a `state_dict()` override):
#: `knob_method_overrides`.
KNOB_METHODS = ("values", "load_state_dict", "state_dict", "_apply_knob_values", "k",
                "evaluate", "run", "graph", "__getattribute__", "__getattr__")


def _library(module: Any) -> bool:
    name = str(module or "")
    return name in ("refactory_dsh", "builtins") or name.startswith("refactory_dsh.")


def knob_method_overrides(mode: Any) -> dict[str, str]:
    """The `KNOB_METHODS` a mode does not take from the library, each with where it
    resolves instead: a method defined on the mode's class or a base outside
    ``refactory_dsh`` (or a library class whose method was replaced from outside it), or
    an attribute of that name set on the instance itself. Found from where each name
    resolves, never from the source text. ``mode`` is an instance or a class.

    Known limit: metaprogramming is not caught. A metaclass or ``__getattribute__`` trick
    on another class, a patch of a library class made where this does not look (another
    module's function, a closure), or values moved by the ops at run time all pass this
    check; the reviews judge the diff for those.
    """
    cls = mode if isinstance(mode, type) else type(mode)
    found: dict[str, str] = {}
    for name in KNOB_METHODS:
        if not isinstance(mode, type) and name in getattr(mode, "__dict__", {}):
            found[name] = "the instance (set when it is constructed)"
            continue
        owner = next((klass for klass in cls.__mro__ if name in vars(klass)), None)
        if owner is None:
            continue
        member = vars(owner)[name]
        function = getattr(member, "fget", None) or getattr(member, "__func__", None) or member
        defined_in = getattr(function, "__module__", None)
        if not _library(owner.__module__) or (defined_in is not None
                                              and not _library(defined_in)):
            found[name] = f"{owner.__module__}.{owner.__qualname__}"
    return found


class SampleRefused(ValueError):
    """A smoke's sample cannot be drawn: a Task-bound node has no train item to run."""


#: The most bytes a shielded child's answer may carry back for item listing.
_SMOKE_TASK_ITEMS_CAP = 64 * 1024 * 1024  # 64 MiB


def _answer_smoke_item_keys(request: dict[str, Any]) -> dict[str, Any]:
    """The child's side of `_smoke_item_keys`, inside the shield: run the one item loader
    both runtimes use (`full_items`) and answer the keys it names them by
    (``task._item_key``). Item values never cross the shield, so a tuple id, a ``Path``
    or a dict with int keys cannot come back changed."""
    from refactory_dsh.nn.executor.items import full_items
    from refactory_dsh.nn.graph import Node
    from refactory_dsh.task import _item_key  # noqa: SLF001

    node = Node.from_state(request["node"])
    items = full_items(node, Path(request["workdir"]))
    keys = [_item_key(item, index) for index, item in enumerate(items)]
    cap = int(request.get("cap") or 0)
    size = len(json.dumps(keys))
    if cap and size > cap:
        raise ValueError(
            f"the items of Task {node.task_ref!r} exceed the {cap} byte cap "
            f"({size} bytes)")
    return {"keys": keys}


def _smoke_item_keys(
    node: Any, workdir: Path, timeout_s: int | float | None = None,
) -> list[str] | None:
    """The keys (`task._item_key`) of a data node's Task items, loaded behind the shield
    when the Task is model-written; ``None`` when it is not (the caller loads them
    in-process and computes the same keys).

    The child runs `full_items` -- declared items, the run's ``part``/``seed``, a
    dataset API's ``limit`` and ``node.limit`` -- so the items are exactly the ones the
    run's own loader yields. It answers through a file, the way every shielded question
    does (`shielded_package.ask`), so nothing the Task prints can reach the answer; and
    it answers keys alone, so no value is round-tripped through JSON. Where nothing can
    shield the child (Linux without bubblewrap or the Landlock launcher), the in-process
    load runs and refuses as it always did.

    PIT-001/002/003: no change to ``load_task``, the guard, ``wanted``,
    ``_under_construction``, ``full_items`` or any other caller.
    """
    from refactory_dsh import run_confine, shielded_package
    from refactory_dsh.nn.executor.items import declared_items
    from refactory_dsh.nn.package import PackageError as _PackageError

    if not node.task_ref:
        return None
    # Items the node's own source declares need no Task at all.
    if declared_items(node, workdir):
        return None
    package = run_confine.task_package(node.task_ref, workdir)
    if package is None:
        # Not model-written (or already shielded, or not Linux): load in-process as before.
        return None
    try:
        answer = shielded_package.ask(
            package.name, Path(workdir), package,
            {"do": "smoke_items",
             "answer_with": "refactory_dsh.sandbox:_answer_smoke_item_keys",
             "node": node.to_state(), "workdir": str(Path(workdir).resolve()),
             "cap": _SMOKE_TASK_ITEMS_CAP},
            timeout_s=timeout_s, answer_cap=_SMOKE_TASK_ITEMS_CAP)
    except run_confine.ConfinementRefused:
        # Nothing here can shield the child: the in-process load keeps today's refusal.
        return None
    except _PackageError as exc:
        from refactory_dsh.task import TaskError

        raise TaskError(
            f"Task {node.task_ref!r} refused behind the shield: {exc}"
        ) from None
    except RuntimeError as exc:
        from refactory_dsh.task import TaskError

        raise TaskError(
            f"Task {node.task_ref!r} could not list its items behind the shield: {exc}"
        ) from None
    keys = answer.get("keys") if isinstance(answer, dict) else None
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        from refactory_dsh.task import TaskError

        raise TaskError(
            f"the shielded child answered no list of item keys for Task "
            f"{node.task_ref!r} ({type(keys).__name__})")
    if len(json.dumps(keys)) > _SMOKE_TASK_ITEMS_CAP:
        from refactory_dsh.task import TaskError

        raise TaskError(
            f"the item keys of Task {node.task_ref!r} exceed the "
            f"{_SMOKE_TASK_ITEMS_CAP} byte cap")
    return keys


def _some(ids: Any, shown: int = 10) -> str:
    listed = sorted(str(item) for item in ids)
    more = f", and {len(listed) - shown} more" if len(listed) > shown else ""
    return ", ".join(listed[:shown]) + more


def smoke_sample(mode: Any, workdir: Path, items: int, *, holdout: float | None = None,
                 parts_manifest: Path | str | None = None,
                 timeout_s: int | float | None = None) -> dict[str, Any]:
    """Cut ``mode`` down to a smoke's sample: ``items`` items of each Task's train part.

    The train part is the one a real run of the mode uses: under ``parts_manifest``
    (a ``parts.json`` with train/val/test id lists) its ``train`` ids, otherwise the
    ``holdout`` fraction's split (`task.partition`; by default the outer loop's own,
    ``task.DEFAULT_HOLDOUT``). Of that part the sample takes the ``items`` lowest ids --
    the split holds out the highest ids, so these stay train under any larger holdout
    too while the part has room. The run directory names them: all nodes' samples as
    its ``parts.json`` train part (`task.write_subset`), so no held-out item can be run,
    and each node's own in ``SMOKE_SAMPLE``, which only a smoke writes, so each node
    runs only its sample (`nn.executor.load_items`). A part with fewer items runs them
    all. Each such node runs its sample at once. A
    node whose parallelism is a knob (``parallelism_knob``, or a ``parallelism`` field
    binding) gets that knob set, held to the knob's own value as a ceiling, since a node
    may not carry both; any other node gets ``parallelism``, held to the value it
    declares when that is above one. Nothing changes for ``items`` 0 or a mode with no
    Task-bound data node.

    Runs in the smoke's sandboxed process, before the run. What it sets is state and the
    run directory's part, which the walker and DSH read the same way
    (`nn.executor.load_items`, `Node.effective_parallelism`).
    A node that would run nothing is `SampleRefused`, naming why: under a manifest, none
    of its train ids is one of the node's items; otherwise the node has no train item. A
    manifest some of whose train ids the node lacks is sampled from the rest, with a
    warning naming the missing ids.

    ``timeout_s`` bounds a shielded child that lists a model-written Task's items: the
    smoke's own limit, so the listing cannot outlive the smoke that asked for it.
    Returns ``{"item_limit": items, "nodes": [...], "items": [...], "per_node": {...},
    "warnings": [...]}`` for the nodes cut, or ``{}``.
    """
    from refactory_dsh import task as task_module
    from refactory_dsh.nn.edits import configure
    from refactory_dsh.nn.executor import SMOKE_SAMPLE, full_items
    from refactory_dsh.nn.graph import MAX_PARALLELISM, Node

    if items <= 0:
        return {}
    fraction = task_module.DEFAULT_HOLDOUT if holdout is None else float(holdout)
    manifest_train: set[str] | None = None
    if parts_manifest:
        manifest = json.loads(Path(parts_manifest).read_text())
        manifest_train = set(task_module.manifest_part_ids(manifest, task_module.TRAIN) or [])
    state = mode.state_dict()
    nodes = (state.get("graph") or {}).get("nodes") or {}
    knob_widths: dict[str, int] = {}
    sampled: list[str] = []
    chosen: list[str] = []
    per_node: dict[str, list[str]] = {}
    warnings: list[str] = []
    # The part, before any manifest or sample of the smoke's own is written, so a Task
    # whose items depend on it sees it (`full_items`).
    (Path(workdir) / task_module.MANIFEST).unlink(missing_ok=True)
    (Path(workdir) / SMOKE_SAMPLE).unlink(missing_ok=True)
    task_module.write_subset(workdir, task_module.TRAIN, fraction)
    for node_id, entry in nodes.items():
        node = Node.from_state({**entry, "id": node_id})
        if node.kind != "data" or not node.task_ref:
            continue
        # A Task the package itself defines is model-written code: read its items behind
        # the shield, not in this process, which may hold the person's keys.  Where no
        # shield runner exists (Linux without one), full_items raises the existing
        # refusal.  None means "not applicable" (not model-written); [] means "zero items".
        keys = _smoke_item_keys(node, Path(workdir), timeout_s=timeout_s)
        if keys is None:
            every = full_items(node, Path(workdir))
            keys = [task_module._item_key(item, index) for index, item in enumerate(every)]  # noqa: SLF001
        if manifest_train is not None:
            train = [key for key in keys if key in manifest_train]
            missing = manifest_train - set(keys)
            if not train:
                raise SampleRefused(
                    f"data node {node_id}: none of the parts manifest's {len(manifest_train)} "
                    f"train ids is one of its {len(keys)} items ({_some(manifest_train)}); "
                    "the manifest is not this Task's")
            if missing:
                warnings.append(
                    f"data node {node_id}: {len(missing)} of the parts manifest's "
                    f"{len(manifest_train)} train ids are not among its items ({_some(missing)})")
        else:
            # The part is chosen from the keys alone, which is what names an item on
            # both paths (`_item_key`): a shielded answer is exactly the in-process keys.
            named = [{"id": key} for key in keys]
            train_ids = set(task_module.resolve_part_ids(named, task_module.TRAIN, holdout=fraction))
            train = [key for key in keys if key in train_ids]
            if not train:
                raise SampleRefused(f"data node {node_id} has no train item to run "
                                    f"({len(keys)} items, holdout {fraction})")
        per_node[node_id] = sorted(train)[:items]
        chosen.extend(key for key in per_node[node_id] if key not in chosen)
        knob = node.parallelism_knob or node.bound_knob("parallelism")
        if knob:
            entry_of_knob = (state.get("knobs") or {}).get(knob, {})
            ceiling = int(entry_of_knob.get("value") or 0)
            width = min(items, ceiling) if ceiling > 0 else items
            floor = (entry_of_knob.get("spec") or {}).get("lo")
            # Never below the knob's own floor, which `configure` refuses: a floor above
            # the sample leaves the width there, and the run still has only ``items``
            # items to run at once.
            width = max(width, int(floor)) if floor is not None else width
            knob_widths[knob] = min(knob_widths.get(knob, width), width)
        else:
            declared = node.parallelism if node.parallelism > 1 else MAX_PARALLELISM
            entry["parallelism"] = min(items, declared)
        sampled.append(node_id)
    if not sampled:
        task_module._subset_file(Path(workdir)).unlink(missing_ok=True)  # noqa: SLF001
        return {}
    for knob, width in knob_widths.items():
        state = configure(state, knob, max(1, min(width, MAX_PARALLELISM)))
    mode.load_state_dict(state)
    # The part names the union, so the run's selection holds every node's sample; each
    # node then runs only its own (`nn.executor.load_items`).
    task_module.make_manifest(Path(workdir), train_ids=chosen)
    sample_file = Path(workdir) / SMOKE_SAMPLE
    sample_file.parent.mkdir(parents=True, exist_ok=True)
    sample_file.write_text(json.dumps(per_node, indent=2))
    return {"item_limit": items, "nodes": sampled, "items": chosen, "per_node": per_node,
            "warnings": warnings}


def model_worker_keys(context: dict[str, Any]) -> dict[str, str]:
    """The keys a check's run needs for its model workers, found before the sandbox takes
    the environment away (`run_confine.worker_keys`): in the environment, the DSH home's
    ``.env`` or its credential store. The one helper every check that runs a package with
    a model goes through (`smoke`). Raises `ModelKeyMissing`, in plain words, when the
    run's own provider needs a key that is set nowhere."""
    from refactory_dsh import run_confine

    try:
        return run_confine.worker_keys(context)
    except run_confine.WorkerKeyMissing as missing:
        where = f"{missing.home}/.env" if missing.home else "your DSH home's .env"
        raise ModelKeyMissing(
            f"the model of this run needs {missing.variable} (provider {missing.provider!r}), "
            f"and it is not set: export {missing.variable}, or add it to {where}, and run "
            "it again. Nothing is wrong with the package") from missing


def smoke(
    identifier: str,
    workdir: Path,
    *,
    project: Path | None = None,
    model: bool = False,
    knobs: dict[str, Any] | None = None,
    model_context: dict[str, str] | None = None,
    smoke_items: int = 0,
    holdout: float | None = None,
    parts_manifest: Path | str | None = None,
    env: dict[str, str] | None = None,
    **kwargs: Any,
) -> SandboxResult:
    """Run one mode once, in a sandbox, and report what it scored.

    ``env`` adds variables the run's processes see (the package check's "claim already
    satisfied" run sets `outcomes.PROBE_ENV`, C56). The payload reports ``model_calls``.

    Model-backed smoke runs use the production DSH graph executor, including its
    worker input checks. Deterministic smoke runs keep the model-free walker.

    The package's declared tools have their environment forwarded, so a mode whose
    checker is a per-user toolchain finds it here exactly as it does unsandboxed.
    Without that, this path and the walker disagree about the same mode on the same
    machine -- which is how the Lean mode came to score 1.0 one way and 0.0 the
    other.

    ``model`` supplies a model client. Almost every mode worth shipping has an
    `agent` node, and a smoke without a model cannot score one at all -- it would
    report "not measured" for the common case, which makes the check vacuous exactly
    where it matters. The client reaches a model the same way every other path does
    (`DshModelClient`, which runs the one-shot DSH profile from the checkout), so the
    contained process receives only the trusted model context. DSH reads the managed
    credential store itself; it does not materialize a key into the environment.
    This local same-user store is not a filesystem secret-isolation boundary.

    ``knobs`` overrides the mode's declared defaults for this run. Without it a smoke
    exercises the *default* path only, so a mode whose new input path is broken --
    the one the brief asked for -- scores on the fixture and is accepted.

    ``smoke_items`` cuts each data node bound to a Task down to at most that many items
    of the Task's train part, run at once (`smoke_sample`), with a model or without;
    never a held-out item. The train part is the one the mode's real runs use: the
    ``holdout`` fraction's, or the train ids of ``parts_manifest``; by default the outer
    loop's default split. 0 runs every item.

    ``timeout_s`` is an inactivity limit here, not a wall clock: a smoke that is still
    working is not stopped before the backstop (`smoke_backstop_s`). Work is output, or
    the run's signs of work (`activity.signs`): the run's state, every item's pass,
    every worker's activity, and each node's output and declared writes. A run with a
    model gets a slightly shorter limit of its own, so it stops itself first and says
    why; it is the one that looks at those signs, and it marks what it sees in
    ``ACTIVITY_FILE`` for this sandbox to see.

    Its CPU limit, unless ``cpu_s`` sets one, is the backstop on every core, as a
    command's is (`run_command`, PIT-001), and every process of the smoke inherits it.
    The inactivity limit and the backstop are what stop a runaway smoke; the CPU limit
    no longer ends a working one before the backstop, and only catches a run that keeps
    every core busy for the whole of it.
    """
    # An agent's shell has no model (X29): QA's live runs are the check's (`qa_cases`).
    from refactory_dsh.workspace import refuse_in_tool_shell
    refuse_in_tool_shell()
    project = Path(project or project_for_nodes())
    # The package a smoke runs is one a model wrote: its agents work in the run folder
    # and nowhere else (`run_confine`), before it has the `.origin.json` that says so.
    from refactory_dsh import run_confine

    Path(workdir).mkdir(parents=True, exist_ok=True)
    # create's view of the package lies in create's own run folder: the smoke's agents may
    # read it, though it is another run's (C45 review).
    package_name = identifier.split("/", 1)[0]
    run_confine.mark(Path(workdir), package=package_name, by=run_confine.SMOKE,
                     allow=(str(project),) if run_confine.in_a_run(project) else (),
                     network=run_confine.declares_network(registry.workspace_root(project) / package_name))
    client = (
        "from refactory_dsh.model import DshModelClient\n"
        "from refactory_dsh.dsh_runtime import evaluate_on_dsh\n"
        "import os\n"
        f"os.environ['REFACTORY_PROJECT'] = {str(project.resolve())!r}\n"
        if model
        else ""
    )
    from refactory_dsh.model import DshModelClient

    # Bind the trusted parent's home/route before HOME becomes the smoke directory.
    # The generated package still receives no credential environment variables.
    context = model_context if model_context is not None else DshModelClient().context()
    # The key its model workers call the model with, found here while the environment
    # still has it: the sandbox scrubs it, and the run's own lookup would find nothing.
    keys = model_worker_keys(context) if model else {}
    call = f"model=DshModelClient(**{context!r})" if model else ""
    evaluation = (
        f"evaluate_on_dsh(mode, mode.state_dict(), Path({str(Path(workdir))!r}), "
        f"timeout_s=smoke_timeout_s, inactivity=True, "
        f"activity_file=Path({str(Path(workdir) / ACTIVITY_FILE)!r}), {call})"
        if model else f"mode.evaluate(Path({str(Path(workdir))!r}))"
    )
    # The walker's own node writes mark the run as working (`activity.mark`); a run with
    # a model names its watch directory to its node commands itself.
    watch = (
        ""
        if model else
        "import os\nfrom refactory_dsh import activity\n"
        f"os.environ[activity.WATCH_ENV] = str(activity.watch_dir(Path({str(Path(workdir))!r})))\n"
    )
    # The smoke's own limit, known before the snippet names it: a shielded child that
    # lists a model-written Task's items gets the same bound as the smoke itself.
    kwargs.setdefault("timeout_s", DEFAULT_MODEL_SMOKE_TIMEOUT_S if model else DEFAULT_TIMEOUT_S)
    code = (
        "import json\n"
        "from pathlib import Path\n"
        "from refactory_dsh import registry\n"
        "from refactory_dsh.nn.edits import configure\n"
        f"{client}"
        f"package, mode_class = registry.resolve(Path({str(project)!r}), {identifier!r})\n"
        "mode = mode_class()\n"
        # The knob values the mode holds as constructed, before this smoke sets anything:
        # what its own code chose (`declare()`, then anything its `__init__` moved), read
        # from the instance, never from a `state_dict()` it may override. The frozen-knob
        # check of an edit compares these with the original's defaults.
        "try:\n"
        "    constructed_knobs = json.loads(json.dumps({name: (entry or {}).get('value')"
        " for name, entry in dict(mode._knobs).items()}, default=str))\n"
        "except Exception:\n"
        "    constructed_knobs = None\n"
        "try:\n"
        "    from refactory_dsh.sandbox import knob_method_overrides\n"
        "    knob_methods = knob_method_overrides(mode)\n"
        "except Exception:\n"
        "    knob_methods = None\n"
        f"overrides = {dict(knobs or {})!r}\n"
        "if overrides:\n"
        "    state = mode.state_dict()\n"
        "    for name, value in overrides.items():\n"
        "        state = configure(state, name, value)\n"
        "    mode.load_state_dict(state)\n"
        "from refactory_dsh.sandbox import SampleRefused, smoke_sample\n"
        "try:\n"
        f"    sample = smoke_sample(mode, Path({str(Path(workdir))!r}), {int(smoke_items)!r}, "
        f"holdout={holdout!r}, parts_manifest={str(parts_manifest) if parts_manifest else None!r}, "
        f"timeout_s=__LISTING_TIMEOUT_S__)\n"
        # Refused before the run: said as the result, so the caller stops rather than
        # repairing code that has nothing wrong with it.
        "except SampleRefused as refused:\n"
        "    print(json.dumps({'exit_ok': False, 'error': str(refused), 'sample_refused': True}))\n"
        "    raise SystemExit(0)\n"
        f"{watch}"
        f"result = {evaluation}\n"
        # Persist per-item records so the caller can read them (the walker keeps
        # them in memory; the spine writes them itself).
        f"_irp = Path({str(Path(workdir))!r}) / 'item_records.json'\n"
        "if not _irp.exists() and getattr(result, 'item_records', None):\n"
        "    _irp.write_text(json.dumps(list(result.item_records), default=str))\n"
        # The knob values the run used, so a comparison can say what differed (dm-263).
        # Reported after the run, so a mode that cannot report them still passes.
        # C59: score() on an empty run (no facts, an empty folder) beside the real one, so
        # the package check can tell a score that measures nothing; and the change the run
        # made (repo_change's ``files``) beside the scope the mode declares.
        "try:\n"
        "    import tempfile as _tempfile\n"
        "    from refactory_dsh.nn import RunResult as _RunResult\n"
        f"    _empty = Path(_tempfile.mkdtemp(prefix='degraded-', dir={str(Path(workdir))!r}))\n"
        "    degraded_score = mode.score(_RunResult(facts={}, exit_ok=True, workdir=_empty))\n"
        "except Exception as _exc:\n"
        "    degraded_score = 'error: ' + type(_exc).__name__\n"
        "scored = bool(mode.is_scored()) and not getattr(mode, 'unscored_reason', '')\n"
        "_files = (getattr(result, 'facts', None) or {}).get('files')\n"
        "changed = [str(f) for f in _files] if isinstance(_files, (list, tuple)) else None\n"
        # A worktree run's files are its branch's diff (it says ``commit``); a directory
        # run's list every file it copied.
        "changed_is_diff = bool((getattr(result, 'facts', None) or {}).get('commit'))\n"
        "output_scope = list(getattr(mode, 'output_scope', ()) or ())\n"
        "try:\n"
        "    knobs = {name: entry.get('value') for name, entry in"
        " (mode.state_dict().get('knobs') or {}).items() if isinstance(entry, dict)}\n"
        "except Exception:\n"
        "    knobs = None\n"
        # What the mode's code declares (`declare()`), not what the run held: the run's
        # input knobs point at copies, and a `state_dict()` may say anything. The
        # frozen-knob check of an edit compares these with the original's.
        "try:\n"
        "    declared_knobs = {name: {'default': knob.default, 'frozen': bool(knob.frozen)}"
        " for name, knob in mode.declare().items()}\n"
        "except Exception:\n"
        "    declared_knobs = None\n"
        "print(json.dumps({'exit_ok': result.exit_ok, 'error': result.error,"
        " 'score': result.score, 'iterations': result.iterations, 'knobs': knobs,"
        " 'declared_knobs': declared_knobs, 'constructed_knobs': constructed_knobs,"
        " 'knob_methods': knob_methods,"
        " 'model_calls': getattr(result, 'model_calls', None),"
        " 'degraded_score': degraded_score, 'scored': scored, 'changed': changed,"
        " 'changed_is_diff': changed_is_diff,"
        " 'output_scope': output_scope,"
        " 'timeout_kind': getattr(result, 'timeout_kind', None),"
        " 'item_limit': sample.get('item_limit'), 'sample': sample}, default=str))\n"
    )
    # The package's code runs behind the shield, or the smoke is refused
    # (`run_confine.ConfinementRefused`). Without a model the whole smoke does: importing
    # the package, building its mode, its steps and its score. With one, the process that
    # reaches the model stays outside (DSH reads the credential store), and each of the
    # package's steps is shielded on its own (`run_confine.code_runner`).
    found = run_confine.find(Path(workdir))
    if found is not None:
        run_confine.require_shield(found)
    ledger = context.get("budget_ledger")
    shielded = run_confine.code_runner(Path(workdir), reads=(project, *run_confine.named_paths(knobs),
                                                             *([parts_manifest] if parts_manifest else [])),
                                       writes=(Path(ledger).parent,) if ledger else ())
    shield_env = {run_confine.COVERED_ENV: os.pathsep.join(
        str(path) for path in run_confine._named_by_environment() if ":" not in str(path))}
    if shielded is not None and not model:
        kwargs["runner"] = shielded[0]
        shield_env.update(shielded[1])
    from refactory_dsh import toolchain

    forwarded = toolchain.tool_env(identifier.split("/", 1)[0], project)
    forwarded.update(shield_env)
    forwarded.update(env or {})
    declaration = toolchain._module_path(identifier.split("/", 1)[0], project)
    if model or (declaration is not None and declaration.is_file()):
        # Two runtimes a smoke may start reserve far more address space than they use,
        # and fail under the snippet's address-space cap on Linux:
        # - a model call starts a DSH worker, which is Node, whose WebAssembly (fetch's
        #   HTTP parser among it) fails with "WebAssembly.instantiate(): Out of memory"
        #   (dm-256);
        # - a package that declares tools of its own (its tools.py) runs something that
        #   is not Python: a JVM (a Maven or Gradle build) reserves 1 GB for class
        #   metadata alone and fails with "Could not allocate compressed class space:
        #   1073741824 bytes" before it runs anything (measured, 2026-12-12).
        # Such a smoke drops only that cap. The heap cap stays, so the mode's own code is
        # still bounded; a smoke of a Python-only package without a model keeps both.
        kwargs.setdefault("address_space", False)
    if context.get("budget_ledger"):
        from refactory_dsh.budgets import RunBudget

        budget = RunBudget.from_path(context["budget_ledger"])
        budget.checkpoint()
        remaining = budget.remaining_s()
        if remaining is not None:
            kwargs["timeout_s"] = min(kwargs["timeout_s"], remaining)
            # A caller's own backstop (the empty-input run's share of a smoke) is capped
            # by the run's budget too, never allowed past it.
            given = kwargs.get("backstop_s")
            kwargs["backstop_s"] = min(
                smoke_backstop_s(kwargs["timeout_s"]) if given is None else given, remaining)
        forwarded["REFACTORY_BUDGET_LEDGER"] = str(budget.path)
    if model:
        # Leave time for the inner runtime to shut down before sandbox termination.
        timeout = kwargs["timeout_s"]
        code = f"smoke_timeout_s={max(1, int(timeout - min(5, timeout / 2)))!r}\n" + code
    code = code.replace("__LISTING_TIMEOUT_S__", repr(int(kwargs["timeout_s"])))
    kwargs.setdefault("backstop_s", smoke_backstop_s(kwargs["timeout_s"]))
    # The CPU limit every process of the smoke inherits -- its own, the DSH child's, each
    # node command's -- is the backstop on every core, as a command's is (`run_command`,
    # PIT-001): a run that is still working reaches its backstop before it could use that
    # much, so the limit no longer ends one early, as `DEFAULT_CPU_S` did once a smoke
    # could run for hours. What is past it is runaway.
    kwargs.setdefault("cpu_s", math.ceil(kwargs["backstop_s"]) * (os.cpu_count() or 1))
    return run_sandboxed(
        code, workdir=Path(workdir), env=dict(os.environ), forwarded=forwarded,
        inactivity=True, nested_watch=model, worker_keys=keys, **kwargs,
    )


def _behind_the_shield(name: str, project: Path, kwargs: dict[str, Any],
                       reads: tuple[Any, ...] = ()) -> Any:
    """``kwargs`` for a `run_sandboxed` that inspects the package ``name`` by importing it
    (its structure, its manifest), and a folder to remove afterwards: when the package is
    one a model wrote (`shielded_package.wanted`), the whole inspection runs behind the
    shield (`run_confine.code_shield`), where it may import the package for real. Refused
    (`run_confine.ConfinementRefused`) where nothing can shield it."""
    import tempfile

    from refactory_dsh import run_confine, shielded_package

    if not shielded_package.wanted(registry.where(name, project)):
        return kwargs, None
    scratch = Path(tempfile.mkdtemp(prefix="refactory-inspect-")).resolve()
    confinement = run_confine.Confinement(run=scratch, package=name, by=run_confine.SMOKE)
    runner, why = run_confine.code_shield(
        confinement, reads=(project, *(path for path in reads if path)))
    if runner is None:
        import shutil

        shutil.rmtree(scratch, ignore_errors=True)
        raise shielded_package._refused_type()(shielded_package.refusal(name, why))
    forwarded = {**(kwargs.get("forwarded") or {}), run_confine.SHIELDED_ENV: "1"}
    if run_confine.private_tmp(runner):
        forwarded.update(dict.fromkeys(("TMPDIR", "TMP", "TEMP"), "/tmp"))
    else:
        forwarded.update({key: str(confinement.tmp()) for key in ("TMPDIR", "TMP", "TEMP")})
        confinement.tmp().mkdir(parents=True, exist_ok=True)
    return {**kwargs, "runner": runner, "forwarded": forwarded}, scratch


def _inspect(name: str, project: Path, code: str, kwargs: dict[str, Any],
             reads: tuple[Any, ...] = ()) -> SandboxResult:
    """`run_sandboxed` for a snippet that imports the package ``name`` to look at it,
    behind the shield when a model wrote it (`_behind_the_shield`)."""
    import shutil

    kwargs, scratch = _behind_the_shield(name, project, kwargs, reads)
    try:
        return run_sandboxed(code, workdir=project, env=dict(os.environ), **kwargs)
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)


def verify_sandboxed(
    name: str,
    *,
    project: Path | None = None,
    shared_project: Path | None = None,
    requires_data_node: bool = False,
    requires_task_ref: str = "",
    requires_task_refs: tuple[str, ...] = (),
    requires_input: tuple[str, ...] = (),
    is_new: bool = True,
    requires_success: dict[str, Any] | None = None,
    env_site_packages: str | None = None,
    **kwargs: Any,
) -> SandboxResult:
    """Everything wrong with a package, checked without importing it here.

    The check needs the package loaded, and loading **is** execution. So the whole
    check runs in a subprocess: the package name, its ops modules, every mode's
    construction, its score and its knobs, and every validator rule. This is the
    only place a generated package is loaded, and it is loaded somewhere that
    cannot reach the driver's filesystem, environment, or imports.

    ``shared_project``, when given alongside ``project``, puts the shared
    workspace's packages on the import path behind the staging root so that a
    staged package can import from other workspace packages (e.g.
    ``from refactory_packages.base_ws import ops``).

    Answers in one call what would otherwise be three: there is no read-only way
    to ask whether model-written code is a usable mode.
    """
    project = Path(project or project_for_nodes())
    required_tasks = tuple(dict.fromkeys(
        ref for ref in (*requires_task_refs, requires_task_ref) if ref
    ))
    _shared_str = str(shared_project) if shared_project else ""
    _env_site = repr(env_site_packages) if env_site_packages else "None"
    code = (
        "import json\n"
        "import importlib\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"_env_site = {_env_site}\n"
        "if _env_site:\n"
        "    import site; site.addsitedir(_env_site)\n"
        "from refactory_dsh import package_env, registry\n"
        "package_env.BUILD_ALLOWED = False\n"
        "from refactory_dsh.nn import validate_state\n"
        f"_shared = {_shared_str!r}\n"
        "if _shared:\n"
        f"    registry.install_workspace(Path(_shared), project_override=Path({str(project)!r}))\n"
        "problems = []\n"
        "warnings = []\n"
        "modes = {}\n"
        "knob_use = {}\n"
        f"requires_data_node = {bool(requires_data_node)!r}\n"
        f"required_tasks = {required_tasks!r}\n"
        f"required_inputs = {tuple(requires_input)!r}\n"
        f"required_success = {dict(requires_success or {})!r}\n"
        "try:\n"
        f"    package = registry.load({name!r}, Path({str(project)!r}))\n"
        "except Exception as _load_exc:\n"
        "    problems.append(str(_load_exc))\n"
        "    print(json.dumps({'problems': problems, 'warnings': warnings,"
        " 'modes': modes, 'knob_use': knob_use}))\n"
        "    raise SystemExit(0)\n"
        f"expected = {name!r}\n"
        # Concatenation, not a nested f-string: `{name!r}` inside one would insert
        # the quotes too and break the enclosing literal.
        "if package.name != expected:\n"
        "    problems.append('PACKAGE.name is ' + repr(package.name) + ', not ' + repr(expected))\n"
        "if not package.modes:\n"
        "    problems.append('PACKAGE.modes is empty; a package with no mode cannot be run')\n"
        "for ops_module in package.ops:\n"
        "    try:\n"
        "        importlib.import_module(ops_module)\n"
        "    except Exception as exc:\n"
        "        _hint = ''\n"
        "        if isinstance(exc, ModuleNotFoundError):\n"
        "            _miss = getattr(exc, 'name', '') or ''\n"
        "            _top = _miss.split('.')[0] if _miss else ''\n"
        "            if _top and _top not in getattr(sys, 'stdlib_module_names', ())"
        f" and _top not in ({name!r}, 'refactory_packages', 'refactory_dsh'):\n"
        f"                _hint = ('; declare ' + repr(_miss) + ' in `{name}/requirements.txt`"
        " (pip format, e.g. `numpy>=1.26`)')\n"
        "        problems.append(f'the declared ops module {ops_module!r} does not import:"
        " {type(exc).__name__}: {exc}' + _hint)\n"
        "for mode_class in package.modes:\n"
        "    identifier = f'{package.name}/{mode_class.name}'\n"
        "    try:\n"
        "        mode = mode_class()\n"
        "    except Exception as exc:\n"
        "        problems.append(f'{identifier}: cannot be constructed: {exc}')\n"
        "        continue\n"
        "    modes[identifier] = sorted((mode.state_dict().get('knobs') or {}).keys())\n"
        "    try:\n"
        "        import re as _re\n"
        "        from refactory_dsh.nn.loops import loop_edges as _loop_edges\n"
        "        _graph = mode.graph()\n"
        "        _bound = set()\n"
        "        for _node in _graph.nodes.values():\n"
        "            _bound.update(_knob for _field, _knob in _node.field_bindings)\n"
        "            for _text in (_node.prompt_template or '', getattr(_node, 'system_prompt_template', '') or ''):\n"
        "                _bound.update(_re.findall(r'\\{\\{\\s*(\\w+)\\s*\\}\\}', _text))\n"
        "        _loops = {_source for _source, _target, _cond in _loop_edges(_graph)}\n"
        "        knob_use[identifier] = {'knobs': modes[identifier], 'bound': sorted(_bound),\n"
        "            'gates': sorted([_id, _node.evaluator] for _id, _node in _graph.nodes.items()\n"
        "                            if _node.kind == 'gate' and _node.evaluator and _id in _loops)}\n"
        "    except Exception:\n"
        "        pass\n"
        "    if not mode.is_scored() and not getattr(mode, 'unscored_reason', ''):\n"
        "        problems.append(f'{identifier} does not override score(), so it produces no signal')\n"
        "    if not mode.parameters():\n"
        "        problems.append(f'{identifier} declares no knobs, so there is nothing to optimize')\n"
        "    for issue in validate_state(mode.state_dict(), invariants=mode.invariants(),"
        " resolve_calls=True, **mode.grader_scope()):\n"
        "        problems.append(f'{identifier}: {issue}')\n"
        # A creation can be asked for a mode that iterates data. The brief reaching
        # the prompt is a request; this is the check, and it runs where the package is
        # loaded because that is the only place its graph exists.
        "    if requires_data_node and not any(\n"
        "        node.kind == 'data' and node.subgraph_entry and node.subgraph_exit\n"
        "        for node in mode.graph().nodes.values()\n"
        "    ):\n"
        "        problems.append(f'{identifier} declares no DataNode that iterates a "
        "subgraph, which this creation asked for')\n"
        # A Task binding is a declaration too: the mode has to be bound to the Task
        # the brief named, or the run produced something the Task does not describe.
        "    for required_task in required_tasks:\n"
        "        if not any(node.kind == 'data' and node.task_ref == required_task\n"
        "                   for node in mode.graph().nodes.values()):\n"
        "            problems.append(f'{identifier} declares no DataNode bound to the Task "
        "{required_task!r}, which this creation or revision requires')\n"
        # A Task-bound data node must declare item_scores so the spine writes
        # facts.json and evaluate_on_dsh can read the run's results.
        "    for _nid, _node in mode.graph().nodes.items():\n"
        "        if _node.kind == 'data' and _node.task_ref and 'item_scores' not in _node.produces:\n"
        "            problems.append(f'{identifier}: data node {_nid!r} is bound to a Task "
        "but does not declare item_scores in produces; "
        "add produces=(\"item_scores\",) to the data node {_nid!r}')\n"
        # The brief's inputs are a declaration too, and the one the pipeline could not
        # check before: a mode can ignore the thing it was asked to operate on and
        # still be structurally perfect. What is checkable is whether the mode has a
        # way to receive it — a knob, or a read named after it — because those are the
        # two ways a caller hands anything to a mode.
        "    surface = [str(knob).lower() for knob in mode.parameters()] + [\n"
        "        str(read).lower()\n"
        "        for node in mode.graph().nodes.values()\n"
        "        for read in node.reads\n"
        "    ]\n"
        # The design's success check (C57): a mode that wires the generic verifier
        # declares it, so the verifier judges what the person approved and corrected.
        "    verifier = mode.graph().nodes.get('verifier')\n"
        "    if required_success and 'gate_verification' in mode.graph().nodes and verifier is not None:\n"
        "        said = ' '.join(str(verifier.prompt_template or '').split())\n"
        "        wanted_condition = ' '.join(str(required_success.get('condition') or '').split())\n"
        "        if ('Output kind: ' + str(required_success.get('kind')) not in said\n"
        "                or (wanted_condition and wanted_condition not in said)):\n"
        "            problems.append(identifier + ': its verifier does not declare the design success check; '\n"
        "                            'call wire_verification(..., output_kind=' + repr(required_success.get('kind'))\n"
        "                            + ', success_condition=' + repr(required_success.get('condition')) + '), '\n"
        "                            'as brief.json output_kind and success_condition say')\n"
        "    for wanted in required_inputs:\n"
        "        slug = str(wanted).strip().lower()\n"
        "        if slug and not any(slug in entry or entry in slug for entry in surface):\n"
        "            problems.append(\n"
        "                f'{identifier} has no way to receive {wanted!r}, which this '\n"
        "                'creation asked for: declare a knob named after it, or read a '\n"
        "                'file under that name from the run directory, rather than '\n"
        "                'hardcoding a fixture'\n"
        "            )\n"
        # C17: every agent node must have an output-token cap — either via its
        # route or via a frozen field_binding to route.max_completion_tokens — so
        # created modes bound their own spend per item. A cap of 0 does not count.
        # A binding to an unfrozen knob is refused on new creates (the outer loop
        # refuses route-field bindings on unfrozen knobs too).
        f"    _is_new = {bool(is_new)!r}\n"
        "    agent_nodes = [node for node in mode.graph().nodes.values() if node.kind == 'agent']\n"
        "    all_knobs = mode.state_dict().get('knobs') or {}\n"
        "    for anode in agent_nodes:\n"
        "        cap_val = (anode.route or {}).get('max_completion_tokens')\n"
        "        has_route_cap = bool(cap_val) and int(cap_val or 0) != 0\n"
        "        cap_binding = None\n"
        "        for field, knob_name in anode.field_bindings:\n"
        "            if field == 'route.max_completion_tokens':\n"
        "                cap_binding = knob_name\n"
        "                break\n"
        "        if cap_binding:\n"
        "            knob_entry = all_knobs.get(cap_binding) or {}\n"
        "            knob_spec = knob_entry.get('spec') or {}\n"
        "            knob_val = knob_entry.get('value')\n"
        "            if knob_val is not None and int(knob_val) == 0:\n"
        "                msg = (\n"
        "                    f'{identifier}: agent node {anode.id!r} has a cap of 0 '\n"
        "                    f'(knob {cap_binding!r}); set it to a positive token limit'\n"
        "                )\n"
        "                if _is_new:\n"
        "                    problems.append(msg)\n"
        "                else:\n"
        "                    warnings.append(msg)\n"
        "            elif not knob_spec.get('frozen'):\n"
        "                msg = (\n"
        "                    f'{identifier}: agent node {anode.id!r} binds its cap to unfrozen '\n"
        "                    f'knob {cap_binding!r}; the cap knob must be frozen '\n"
        "                    '(nn.Knob(..., frozen=True)) so the outer loop cannot remove it'\n"
        "                )\n"
        "                if _is_new:\n"
        "                    problems.append(msg)\n"
        "                else:\n"
        "                    warnings.append(msg)\n"
        "            if cap_binding not in (anode.knobs or ()):\n"
        "                msg = (\n"
        "                    f'{identifier}: agent node {anode.id!r} binds cap to '\n"
        "                    f'{cap_binding!r} but does not list it in knobs=(...); '\n"
        "                    'add it so the node receives the value at run time'\n"
        "                )\n"
        "                if _is_new:\n"
        "                    problems.append(msg)\n"
        "                else:\n"
        "                    warnings.append(msg)\n"
        "        elif not has_route_cap:\n"
        "            msg = (\n"
        "                f'{identifier}: agent node {anode.id!r} has no output-token cap; '\n"
        "                'declare a frozen max_completion_tokens knob '\n"
        "                '(nn.Knob(64000, \"int\", frozen=True)), list it in the node\\'s '\n"
        "                'knobs=(...), and bind it with '\n"
        "                'field_bindings=((\"route.max_completion_tokens\", '\n"
        "                '\"max_completion_tokens\"),), or set route={\"max_completion_tokens\": N}'\n"
        "            )\n"
        "            if _is_new:\n"
        "                problems.append(msg)\n"
        "            else:\n"
        "                warnings.append(msg)\n"
        "print(json.dumps({'problems': problems, 'warnings': warnings, 'modes': modes,"
        " 'knob_use': knob_use}))\n"
    )
    return _inspect(name, project, code, kwargs, (shared_project, env_site_packages))


def describe_package(
    name: str, *, project: Path | None = None, include_contracts: bool = False, **kwargs: Any,
) -> SandboxResult:
    """A package's manifest and mode ids, read without importing it here.

    Reading ``PACKAGE`` means importing the module that declares it, and for a
    generated package that is the model's code. So the read happens where the
    check happens. A caller that only wants to *name* what a package contains — to
    report what was registered, or to choose a mode to smoke — should not have to
    run the package in the driver to find out. ``include_contracts`` also constructs
    the modes here and reports their data-node Task/runtime-source bindings.
    """
    project = Path(project or project_for_nodes())
    code = (
        "import json\n"
        "from pathlib import Path\n"
        "from refactory_dsh import registry\n"
        f"package = registry.load({name!r}, Path({str(project)!r}))\n"
        "payload = {'describe': package.describe(), 'ids': package.ids()}\n"
        f"if {include_contracts!r}:\n"
        "    payload['mode_contracts'] = {\n"
        "        f'{package.name}/{mode.name}': [\n"
        "            {'node': node.id, 'task_ref': node.task_ref,\n"
        "             'source_path': node.source_path, 'source_format': node.source_format}\n"
        "            for node in mode().graph().nodes.values() if node.kind == 'data'\n"
        "        ] for mode in package.modes\n"
        "    }\n"
        "print(json.dumps(payload))\n"
    )
    return _inspect(name, project, code, kwargs)


def promote(project: Path, name: str, *, note: str = "") -> dict[str, Any]:
    """Mark a package trusted, explicitly, and record who did it.

    Nothing acts on the tier until someone decides it may: a package that was
    generated stays generated until a person says otherwise.
    """
    project = Path(project)
    root = registry.workspace_root(project) / name
    if not (root / "__init__.py").exists():
        raise SandboxError(f"no workspace package {name!r}")
    origin = root / registry.ORIGIN
    recorded = json.loads(origin.read_text()) if origin.exists() else {}
    import datetime

    recorded["trust"] = "trusted"
    recorded.pop("confined", None)
    recorded.setdefault("origin", "promoted")
    recorded["promoted_at"] = datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat(timespec="seconds")
    if note:
        recorded["note"] = note
    origin.write_text(json.dumps(recorded, indent=2))
    return recorded


def usage() -> str:
    """The one usage line, printed both for ``--help`` and for misuse."""
    return (
        "usage: python -m refactory_dsh.sandbox "
        "--ast <package> | --verify <package> | --smoke <package>/<mode>"
    )


def main(argv: list[str] | None = None) -> int:
    """``python -m refactory_dsh.sandbox --ast <pkg> | --smoke <pkg>/<mode>``.

    Runnable so the smoke check can itself be run under a different containment
    (firejail, gvisor, a container) without changing anything above it.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    project = project_for_nodes()
    workdir = Path(os.environ.get("REFACTORY_WORKDIR") or project)
    if argv[:1] in (["-h"], ["--help"]):
        # Asking for help is not a failure: usage goes to stdout and the exit
        # status is 0, so a person or a doc checker can read it. A bare
        # invocation with no instruction is still misuse: usage on stderr, 2.
        print(usage())
        return 0
    try:
        if argv[:1] == ["--ast"] and len(argv) == 2:
            problems = ast_check(argv[1], project)
            print(json.dumps({"package": argv[1], "problems": problems}))
            return 1 if problems else 0
        if argv[:1] == ["--verify"] and len(argv) == 2:
            result = verify_sandboxed(argv[1], project=project, is_new=False)
            problems = list(result.payload.get("problems") or [])
            if not result.ok and not problems:
                problems = [result.problem() or "the check could not be run"]
            print(json.dumps({"package": argv[1], "problems": problems}))
            return 1 if problems else 0
        if argv[:1] == ["--smoke"] and len(argv) == 2:
            result = smoke(argv[1], workdir, project=project)
            print(json.dumps({"ok": result.ok, "problem": result.problem(), **result.payload}))
            return 0 if result.ok else 1
    except SandboxError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except RuntimeError as exc:
        from refactory_dsh.run_confine import ConfinementRefused

        if not isinstance(exc, ConfinementRefused):
            raise
        # Nothing here can shield the package's code: said, never a traceback.
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(usage(), file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
