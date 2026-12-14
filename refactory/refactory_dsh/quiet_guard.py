"""Run one agent shell command, and stop it once it has printed nothing for a while.

    python -I quiet_guard.py WINDOW_S -- bash -c COMMAND

DSH's bash tool runs every command of a node session through this (the
``refactory-quiet-commands`` plugin, `workers.write_patch`), with the session's own
inactivity limit as WINDOW_S (`model.DEFAULT_INACTIVITY_S`). A silent command is idle
work, as a silent model is: a hung test, a ``find /``, a long run piped through ``tail``.
It is stopped, and the agent reads why in the command's output (`STOPPED`). A command
that keeps printing runs as long as it needs.

A search of a whole home folder or of ``/`` (``find ~``, ``grep -r x /home/lab``) is
refused before it starts (`wide_search`, `REFUSED`): it prints nothing for many minutes
and would only be stopped at the window (c2/d1_rc3_1209_2344 lost 10 min a find looking
for a reference package whose source was in the run directory). A ``find`` bounded by
``-maxdepth`` of `SHALLOW` or less, and any search of a narrower folder, runs as before.
A ``cd`` earlier in the command moves where a relative path starts (``cd / && find .``);
a heredoc's body is text and is not checked. This is a time guard, not a security
boundary: ``rg``, ``fd``, prefixes with options and paths in variables are not judged.

The command stays in this process's group, which DSH started it in and stops as one, so
a SIGKILL DSH sends ends the command too. This process stops the command by signalling
every other member of that group (`_end_group`), never itself or anything outside it; a
stop sent to this process alone (SIGTERM, SIGINT, SIGHUP) is passed on the same way.
Output is relayed as it comes, stdout to stdout and stderr to stderr. Once the command's
own process exits, a background process it left holding the output gets `EXIT_GRACE_S`,
as without the guard, and is left running. The exit code is the command's (128 + N for a
signal), or `STOPPED_EXIT` when stopped.

Standard library only: it runs under ``-I`` in the target's environment.
"""
from __future__ import annotations

import os
import re
import selectors
import shlex
import signal
import subprocess
import sys
import time

#: What the agent reads when its command was stopped (``{quiet}`` is the window).
STOPPED = ("\n[refactory: your command printed nothing for {quiet} and was stopped; narrow "
           "it (for tests, only the test files of the code you changed). A long run piped "
           "through tail or head prints nothing until it ends.]\n")
#: The exit code of a stopped command: `timeout`'s.
STOPPED_EXIT = 124
#: What the agent reads when its search of a whole home folder or of / was refused.
REFUSED = ("\n[refactory: refused without running: a search of {path} (a whole home folder or "
           "the filesystem root) prints nothing for many minutes; search a narrow folder "
           "instead (the run folder, the package, the repository).]\n")
#: The exit code of a refused command: a usage error's.
REFUSED_EXIT = 2
#: The deepest ``find -maxdepth`` that may still start at a home folder or at /.
SHALLOW = 3
#: How long the rest of the command's group gets to exit on SIGTERM before SIGKILL.
GRACE_S = 2.0
#: How long, after the command's own process exits, output from a background process it
#: left is still relayed (as `sandbox.EXIT_GRACE_S`).
EXIT_GRACE_S = 2.5


def quiet_words(seconds: float) -> str:
    """The window as the agent reads it: ``10 min``, ``90 s``."""
    whole = int(seconds)
    return f"{whole // 60} min" if whole >= 60 and whole % 60 == 0 else f"{whole} s"


def _members(group: int) -> list[int]:
    """The live processes of process group ``group`` other than this one."""
    me, found = os.getpid(), []
    if os.path.isdir("/proc/self"):
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) == me:
                continue
            try:
                with open(f"/proc/{name}/stat", "rb") as stat:
                    fields = stat.read().rsplit(b")", 1)[1].split()
            except OSError:
                continue
            if fields[0] != b"Z" and int(fields[2]) == group:
                found.append(int(name))
        return found
    table = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True,
                           text=True).stdout
    for line in table.splitlines():
        parts = line.split()
        if len(parts) == 3 and int(parts[1]) == group and int(parts[0]) != me \
                and not parts[2].startswith("Z"):
            found.append(int(parts[0]))
    return found


def _end_group(proc: subprocess.Popen) -> None:
    """SIGTERM every other member of this group, then SIGKILL what is left after
    `GRACE_S` (the command may be gone while a child that ignores SIGTERM is not)."""
    group = os.getpgrp()
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        os.killpg(group, signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)
    deadline = time.monotonic() + GRACE_S
    while time.monotonic() < deadline:
        proc.poll()  # reap the command: its zombie is no member
        if not _members(group):
            return
        time.sleep(0.05)
    for pid in _members(group):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    proc.poll()


#: Words that may come before a command without changing what it searches.
_PREFIXES = frozenset({"sudo", "time", "nice", "nohup", "command", "exec", "env", "builtin",
                       "then", "do", "else", "elif", "if", "while", "until", "!", "{"})
#: grep's options that take the next word as their value.
_GREP_VALUED = frozenset({"-e", "-f", "-m", "-A", "-B", "-C", "-d", "-D", "--regexp", "--file",
                          "--max-count", "--after-context", "--before-context", "--context",
                          "--include", "--exclude", "--exclude-dir", "--exclude-from",
                          "--directories", "--devices", "--label"})


#: A heredoc's start: ``<<WORD``, ``<<-WORD``, ``<<'WORD'`` or ``<<"WORD"`` (not ``<<<``).
_HEREDOC = re.compile(r"(?<!<)<<(-?)[ \t]*(['\"]?)([A-Za-z_][\w.-]*)\2")


def _without_heredocs(command: str) -> str:
    """``command`` with each heredoc's body left out: its lines are text, not commands."""
    kept: list[str] = []
    pending: list[str] = []
    for line in command.split("\n"):
        if pending:
            if line.strip() == pending[0]:
                pending.pop(0)
            continue
        kept.append(line)
        pending = [match.group(3) for match in _HEREDOC.finditer(line)]
    return "\n".join(kept)


def _home() -> str:
    return os.environ.get("HOME", "")


def _path(arg: str, cwd: str | None) -> str | None:
    """``arg`` as a normalised absolute path from ``cwd``; None when that cannot be told (a
    variable, or a relative path from an unknown folder)."""
    for name in ("${HOME}", "$HOME"):
        if arg == name or arg.startswith(name + "/"):
            arg = _home() + arg[len(name):]
    if arg.startswith("~"):
        arg = os.path.expanduser(arg)
    if "$" in arg or "`" in arg or (cwd is None and not arg.startswith("/")):
        return None
    return os.path.normpath(os.path.join(cwd or "/", arg))


def _segments(command: str) -> list[tuple[list[str], str | None]]:
    """The simple commands of ``command`` as words (redirections and heredoc bodies left
    out), each with the folder it runs in: a ``cd`` or ``pushd`` moves the commands after it,
    until the subshell it ran in, ``( … )``, ends. [] when it does not parse (then nothing
    is refused)."""
    lexer = shlex.shlex(_without_heredocs(command).replace("\n", ";"), posix=True,
                        punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return []
    segments: list[tuple[list[str], str | None]] = []
    cwd: str | None = os.getcwd()
    outer: list[str | None] = []
    words: list[str] = []

    def close() -> None:
        nonlocal cwd, words
        if words[:1] in (["cd"], ["pushd"]):
            target = [word for word in words[1:] if not word.startswith("-") or word == "-"]
            cwd = _path(target[0], cwd) if target and target[0] != "-" else (
                None if target else os.path.normpath(_home() or "/"))
        elif words:
            segments.append((words, cwd))
        words = []

    skip = False
    for token in tokens + [";"]:
        if skip:
            skip = False
        elif token and all(c in "();<>|&" for c in token):
            if "<" in token or ">" in token:
                skip = True  # a redirection's target is no argument
                continue
            close()
            for c in token:
                if c == "(":
                    outer.append(cwd)
                elif c == ")" and outer:
                    cwd = outer.pop()
        else:
            words.append(token)
    return segments


def _is_wide(arg: str, cwd: str | None) -> str:
    """``arg``, run from ``cwd``, as a path when it names a whole home folder or the
    filesystem root, else ""."""
    path = _path(arg, cwd)
    if path is None:
        return ""
    if os.path.basename(path) == "*":  # /home/* and ~/* sweep what their folder holds
        path = os.path.dirname(path)
    try:
        import pwd
        own = os.path.normpath(pwd.getpwuid(os.getuid()).pw_dir)
    except (ImportError, KeyError):
        own = ""
    for candidate in {path, os.path.realpath(path)}:
        if (candidate in ("/", "/home", "/Users", "/root", own)
                or os.path.dirname(candidate) in ("/home", "/Users")):
            return candidate
    return ""


def _find_roots(words: list[str]) -> list[str] | None:
    """The folders a ``find`` starts from, or None when ``-maxdepth`` keeps it shallow."""
    rest = words[1:]
    while rest and rest[0] in ("-H", "-L", "-P") or rest and rest[0].startswith("-O"):
        rest = rest[1:]
    if rest[:1] == ["-D"]:
        rest = rest[2:]
    roots = []
    while rest and not rest[0].startswith(("-", "(", "!", ",")):
        roots.append(rest.pop(0))
    for flag, value in zip(rest, rest[1:]):
        if flag == "-maxdepth" and value.isdigit() and int(value) <= SHALLOW:
            return None
    return roots or ["."]


def _grep_roots(words: list[str]) -> list[str]:
    """The paths a recursive grep searches ([] when it is not recursive)."""
    recursive = words[0] == "rgrep"
    pattern_given = False
    positional: list[str] = []
    rest = iter(words[1:])
    for word in rest:
        if word == "--":
            positional.extend(rest)
            break
        if word.startswith("--"):
            name = word.split("=", 1)[0]
            recursive |= name in ("--recursive", "--dereference-recursive")
            pattern_given |= name in ("--regexp", "--file")
            if name in _GREP_VALUED and "=" not in word:
                next(rest, None)
        elif word.startswith("-") and len(word) > 1:
            for i, letter in enumerate(word[1:], 1):
                recursive |= letter in "rR"
                if f"-{letter}" in _GREP_VALUED:
                    pattern_given |= letter in "ef"
                    if i == len(word) - 1:
                        next(rest, None)
                    break
        else:
            positional.append(word)
    if not recursive:
        return []
    paths = positional if pattern_given else positional[1:]
    return paths or ["."]


def wide_search(command: str) -> str:
    """The home folder or root a ``find`` or recursive ``grep`` in ``command`` would sweep
    whole, or "" when it searches nothing that wide."""
    for words, cwd in _segments(command):
        while words and (words[0] in _PREFIXES or "=" in words[0].split("/", 1)[0]
                         and words[0][:1].isalpha()):
            words = words[1:]
        if words[:1] == ["timeout"]:
            words = words[1:]
            while words and words[0].startswith("-"):
                words = words[1:]
            words = words[1:]
        if not words:
            continue
        name = os.path.basename(words[0])
        if name == "find":
            roots = _find_roots(words) or []
        elif name in ("grep", "egrep", "fgrep", "rgrep"):
            roots = _grep_roots(words)
        else:
            continue
        for root in roots:
            wide = _is_wide(root, cwd)
            if wide:
                return wide
    return ""


def _write(fd: int, data: bytes) -> None:
    while data:
        try:
            data = data[os.write(fd, data):]
        except BrokenPipeError:
            return


def _code(returncode: int) -> int:
    return returncode if returncode >= 0 else 128 - returncode


def run(window_s: float, argv: list[str]) -> int:
    if len(argv) == 3 and os.path.basename(argv[0]) in ("bash", "sh") and argv[1] == "-c":
        wide = wide_search(argv[2])
        if wide:
            _write(2, REFUSED.format(path=wide).encode())
            return REFUSED_EXIT
    if os.getpgrp() != os.getpid():
        # Not started as a group's leader (DSH starts it as one): make the group, so
        # ending it reaches nothing outside the command.
        os.setpgid(0, 0)
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def forward(signum: int, _frame: object) -> None:
        _end_group(proc)
        os._exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)

    def stop() -> int:
        _write(2, STOPPED.format(quiet=quiet_words(window_s)).encode())
        _end_group(proc)
        return STOPPED_EXIT

    streams = {proc.stdout.fileno(): 1, proc.stderr.fileno(): 2}  # type: ignore[union-attr]
    selector = selectors.DefaultSelector()
    for fd in streams:
        selector.register(fd, selectors.EVENT_READ)
    last = time.monotonic()
    exited_at: float | None = None
    while streams:
        now = time.monotonic()
        if exited_at is None and proc.poll() is not None:
            exited_at = now
        if exited_at is not None:
            if now - exited_at >= EXIT_GRACE_S:
                return _code(proc.returncode)
            wait = exited_at + EXIT_GRACE_S - now
        elif now - last >= window_s:
            return stop()
        else:
            wait = window_s - (now - last)
        for key, _ in selector.select(timeout=min(wait, 0.25)):
            data = os.read(key.fd, 65536)
            if not data:
                selector.unregister(key.fd)
                del streams[key.fd]
                continue
            _write(streams[key.fd], data)
            last = time.monotonic()
    # Both streams closed: a command still running counts its silence from its last output.
    try:
        return _code(proc.wait(timeout=max(0.0, window_s - (time.monotonic() - last))))
    except subprocess.TimeoutExpired:
        return stop()


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[2] != "--":
        print("usage: quiet_guard.py WINDOW_S -- COMMAND...", file=sys.stderr)
        return 2
    return run(float(argv[1]), argv[3:])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
