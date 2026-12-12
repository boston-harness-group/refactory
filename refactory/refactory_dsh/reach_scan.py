"""What a built mode's agents reached outside their run, from the run fence's log.

create's self-check runs the package it builds with its agents confined (`run_confine`),
and the run fence logs each tool call they make (``run_fence_plugin.mjs``). This reads
that log after a run of the self-check and names what reached outside the run, so the
builder gets it back as a fix-up rather than a grader finding it later (d2_m3_1130_0941:
an agent searched the folder above its run, read the other runs' facts.json, copied its
test into another folder and wrote ``/tmp/fixed_maintenance.py``):

- a call the fence refused (a path inside another run's folder, a search from a folder
  that holds the run, a request for wider access);
- a call the sandbox denied (a write outside the agent's folder);
- a ``write`` or ``edit`` of a path outside the run (a run whose confinement was turned off);
- a path in a call's arguments, a shell command's included, absolute or climbing out with
  ``..``, that lies inside another run's folder (not one the run's record allows: create's
  view of the package);
- a write into ``/tmp`` or ``/var/tmp`` outside the run: a write tool's file, or what a
  shell command's words write (a redirection, ``tee``, ``touch``, ``cp``'s destination,
  ``-o``); listing or reading ``/tmp`` is not one. Under Landlock
  and Seatbelt the host's ``/tmp`` stays writable (`run_confine`), so this is what finds a
  write there.

No model call: one read of a JSON-lines file. A path the agent only reads (the person's
project, the interpreter, the system) is not reported.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from refactory_dsh.run_confine import FOLDER, RUN_MARKERS, TOOL_LOG

#: The temporary folders an agent must not use for its own files: its run has one.
SHARED_TMP = ("/tmp", "/var/tmp")
#: How many findings the builder is told; the receipt keeps them all.
SHOWN = 6
#: Shield methods that block /tmp writes (the attempt fails with EPERM or gets an
#: ephemeral mount): a /tmp write attempt under these is a note, not a finding.
_TMP_BLOCKED_SHIELDS = frozenset(("bwrap", "landlock-restrict", "seal"))

_ABSOLUTE = re.compile(r"""(?<![\w.~$}/-])(/[^\s'"`;|&<>(){}\\,]+)""")
#: A path that climbs out of where the call ran (``../..``): resolved against its folder.
_CLIMBS = re.compile(r"""(?<![\w.~$}/-])((?:\.\./)+[^\s'"`;|&<>(){}\\,]*|\.\.(?=$|[\s'"`;|&<>)]))""")
#: The shell commands whose every operand is something they write.
_WRITERS = ("tee", "touch", "mkdir", "truncate", "dd")
#: The shell commands that write their last operand.
_COPIERS = ("cp", "mv", "install", "rsync", "ln")


class ReachedOutside(ValueError):
    """A run of the created mode reached outside its run folder: a repairable code finding.

    Typed, as `input_guard.InputCopyChanged` is: its text quotes paths the mode chose, so it
    is never classified by its words."""

    def __init__(self, findings: list[str], *, run: Path | str = ""):
        self.findings = list(findings)
        self.run = str(run)
        shown = "; ".join(self.findings[:SHOWN]) + (
            f" (and {len(self.findings) - SHOWN} more)" if len(self.findings) > SHOWN else "")
        super().__init__(
            "the mode's agent reached outside its run folder"
            + (f" {self.run}" if self.run else "") + f": {shown}. "
            + _remediation(self.findings))


class PlatformDenied(RuntimeError):
    """The sandbox denied the mode's agent a folder refactory itself gave it (its temporary
    folder, its caches): refactory's fault, not the mode's, so it is never a finding sent
    back to the builder."""

    def __init__(self, denials: list[str], *, run: Path | str = ""):
        self.denials = list(denials)
        self.run = str(run)
        super().__init__(
            "refactory's sandbox denied the mode's agent a folder refactory itself gave it"
            + (f" in the run {self.run}" if self.run else "") + f": {'; '.join(self.denials[:SHOWN])}. "
            "This is a fault in refactory, not in the mode: nothing about it was sent back "
            "to the builder. Please report it with the run folder")


#: What an in-run write denied for its mode bits is: the mode made a tree read-only (or
#: copied one), which is the mode's own bug, never an escape.
READ_ONLY = ("{path} is read-only (its mode bits deny writing); the mode made it read-only "
             "or copied a read-only tree. Make it writable before changing it.")


def _denied_targets(entry: dict[str, Any], run: Path) -> list[Path]:
    """The paths a denied call tried, resolved: its own ``file_path``/``path``, and the
    absolute or climbing paths in the sandbox's denial and the call's arguments."""
    args = entry.get("arguments") or {}
    cwd = Path(str(entry.get("cwd") or run))
    raws: list[str] = [args[key] for key in ("file_path", "path")
                       if isinstance(args.get(key), str)]
    texts = [str(entry.get("denied") or "")]
    if entry.get("tool") == "bash":
        command = str(args.get("command") or "")
        texts += [_strip_interpreter_code(command)]
        # A plain relative operand (`rm -rf scratch`) is a target too, resolved from the
        # call's own cwd, so an escalation inside the run can be told from an escape.
        import shlex

        for segment in re.split(r"&&|\|\||[;|\n]", command):
            try:
                words = shlex.split(segment)
            except ValueError:
                words = segment.split()
            raws += [word for word in words[1:] if not word.startswith("-")]
    for text in texts:
        raws += [*_ABSOLUTE.findall(text), *_CLIMBS.findall(text)]
    targets: list[Path] = []
    for raw in raws:
        path = _resolved(raw if raw.startswith("/") else str(cwd / raw))
        if path not in targets:
            targets.append(path)
    return targets


#: Shell commands that change where later words apply, or run what they are given.
_UNPLAIN_COMMANDS = frozenset({"cd", "pushd", "popd", "eval", "source", ".", "exec",
                               "xargs", "env"})
#: The only commands whose words say plainly where they write. Everything else (an
#: interpreter, a script, git, make, sed/awk/perl, find -exec, xargs, env, ...) may
#: write anywhere, so it keeps the call a finding.
_PLAIN_COMMANDS = frozenset({"rm", "rmdir", "cp", "mv", "mkdir", "touch", "chmod", "chown",
                             "cat", "echo", "printf", "ls", "head", "tail", "tee", "true",
                             "test", "["})


def _plain_path(value: str, cwd: Path, run: Path) -> bool:
    path = _resolved(value if value.startswith("/") else str(cwd / value))
    return _inside(path, run)


def _plainly_parsed(entry: dict[str, Any], run: Path) -> bool:
    """Whether a call's words can be trusted to say where it writes.

    Shell expansion (``$HOME``, ``$(...)``, backticks, ``~``), a ``cd``, inline
    interpreter code, an indirection (``eval``, ``source``, ``xargs``, ``env``, ``exec``)
    or a path in an option value can hide the real target, so a word that looks in-run is
    no proof: such a call stays a finding."""
    import shlex

    args = entry.get("arguments") or {}
    cwd = Path(str(entry.get("cwd") or run))
    if entry.get("tool") != "bash":
        values = [args[key] for key in ("file_path", "path")
                  if isinstance(args.get(key), str)]
        return not any("$" in value or "`" in value or value.startswith("~")
                       for value in values)
    command = str(args.get("command") or "")
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        segment = segment.strip()
        if not segment or segment[0] in "({":
            return False  # a subshell or group
        try:
            words = shlex.split(segment)
        except ValueError:
            return False
        if not words:
            continue
        if any("$" in word or "`" in word or word.startswith("~") for word in words):
            return False
        if re.match(r"^[A-Za-z_]\w*=", words[0]):
            return False  # `X=y cmd`: an environment assignment before the command
        name = Path(words[0]).name
        # Allowlist: only a plain file utility, never an interpreter, script, git, make,
        # sed/awk/perl, find -exec, xargs or env.
        if name not in _PLAIN_COMMANDS or name in _UNPLAIN_COMMANDS:
            return False
        for index, word in enumerate(words):
            if word.startswith("-") and "=" in word:
                value = word.split("=", 1)[1]
                if ("/" in value or value.startswith("~")) and not _plain_path(
                        value, cwd, run):
                    return False
            if word in (">", ">>", "1>", "2>", "&>") and index + 1 < len(words):
                if not _plain_path(words[index + 1], cwd, run):
                    return False
            elif re.match(r"^(?:\d|&)?>>?(?=\S)", word):
                if not _plain_path(re.sub(r"^(?:\d|&)?>>?", "", word), cwd, run):
                    return False
    return True


def _platform_folders(run: Path) -> list[Path]:
    """The folders of ``run`` that refactory gives an agent to write: its temporary folder
    and caches (`run_confine.AGENT`), and where its temporary folder once was."""
    from refactory_dsh.run_confine import AGENT, OLD_AGENT

    return [run / AGENT, run / OLD_AGENT]


def _platform_denial(entry: dict[str, Any], run: Path) -> str:
    """The path of refactory's own that a denied call was denied, or ""."""
    args = entry.get("arguments") or {}
    text = " ".join([str(entry.get("denied") or ""), *_path_strings(args)])
    for raw in _ABSOLUTE.findall(text):
        path = _resolved(raw.rstrip(".:'\""))
        if any(_inside(path, folder) for folder in _platform_folders(run)):
            return str(path)
    return ""


_SUBPROCESS_RE = re.compile(
    r"(?:python3?\s+-c|subprocess\.run|subprocess\.call|subprocess\.check_call"
    r"|subprocess\.check_output|subprocess\.Popen|os\.system)",
)

#: Inline code passed to an interpreter: ``python3 -c '...'`` or ``python3 -c "..."``.
#: A ``..`` there is code, not a path argument.
_INTERPRETER_INLINE = re.compile(
    r"""(?:python3?|ruby|perl|node)\s+-[^\s]*c\s+(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""",
)

#: A ``cd <dir>`` at the start of a shell segment: captures the directory.
_CD_PREFIX = re.compile(r"""^cd\s+("[^"]*"|'[^']*'|\S+)""")


def _effective_cwd(command: str, cwd: Path) -> Path:
    """The directory a bash command is in after its ``cd`` chain."""
    for segment in re.split(r"&&|\|\||[;\n]", command):
        segment = segment.strip()
        m = _CD_PREFIX.match(segment)
        if m:
            target = m.group(1).strip("\"'")
            if target.startswith("/"):
                cwd = Path(target)
            else:
                cwd = cwd / target
    try:
        return cwd.resolve()
    except (OSError, RuntimeError):
        return cwd


def _strip_interpreter_code(command: str) -> str:
    """Remove inline interpreter code from a shell command for path scanning."""
    return _INTERPRETER_INLINE.sub("", command)


def _remediation(found: list[str]) -> str:
    """Specific guidance for the builder, keyed to what the findings actually say."""
    has_subprocess = any(_SUBPROCESS_RE.search(f) for f in found)
    has_tmp = any("shared temporary folder" in f for f in found)
    parts = []
    if has_subprocess:
        parts.append(
            "A subprocess (python3 -c, subprocess.run, os.system) must run with "
            "cwd inside the run folder: use subprocess.run(..., cwd=str(ctx.workdir)) "
            "or cwd=str(Path(workdir) / 'scratch'). Never pass a path outside the run "
            "as an argument; copy the input into the run first (INPUTS declares what to "
            "copy) and operate on the copy")
    if has_tmp:
        parts.append(
            "Temporary files go in $TMPDIR (os.environ['TMPDIR']), which is inside "
            "the run, never a hard-coded /tmp path")
    if not parts:
        parts.append(
            "A created mode's agents work only in their run folder: give an agent what "
            "it needs as a declared read or in its prompt, never by searching for it; "
            "keep its files in the run, and its temporary files in $TMPDIR, which is "
            "inside the run. Subprocesses (python3 -c, subprocess.run) must run with "
            "cwd inside the run folder")
    return ". ".join(parts)


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _another_run(path: Path, run: Path) -> Path | None:
    for folder in (path, *path.parents):
        if _inside(folder, run) or folder == run:
            return None
        if any(_is_marker(folder / ".refactory" / name) for name in RUN_MARKERS):
            return folder
    return None


def _is_marker(path: Path) -> bool:
    """Whether ``path`` is a run's marker file; a folder the scan may not search (`/root`)
    holds no run of this machine's user, so it is not one. Python 3.12 raises
    `PermissionError` from `is_file` there, which crashed the check (claim-check replays,
    12-09)."""
    try:
        return path.is_file()
    except OSError:
        return False


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


#: Argument keys that name paths or commands — scan these for climbing/absolute paths.
#: Never the content a write or edit puts in a file: what a file's code does at run time
#: is covered when that code runs (the fence and the sandbox log the real calls).
_PATH_KEYS = frozenset(("file_path", "path", "paths", "pattern", "glob", "cwd", "command"))
_CONTENT_KEYS = frozenset(("content", "old_string", "new_string"))


def _path_strings(args: dict[str, Any]) -> list[str]:
    """Extract strings only from argument keys that name paths or commands."""
    found: list[str] = []
    for key, value in args.items():
        if key in _CONTENT_KEYS:
            continue
        if isinstance(value, dict):
            if key == "edits":
                for edit_entry in (value.values() if isinstance(value, dict) else value):
                    if isinstance(edit_entry, dict):
                        for sub_key, sub_value in edit_entry.items():
                            if sub_key not in _CONTENT_KEYS:
                                found.extend(_strings(sub_value))
                continue
        if isinstance(value, list) and key == "edits":
            for edit_entry in value:
                if isinstance(edit_entry, dict):
                    for sub_key, sub_value in edit_entry.items():
                        if sub_key not in _CONTENT_KEYS:
                            found.extend(_strings(sub_value))
            continue
        found.extend(_strings(value))
    return found


def _resolved(raw: str) -> Path:
    try:
        return Path(raw).resolve()
    except (OSError, RuntimeError):
        return Path(raw)


def _describe(entry: dict[str, Any]) -> str:
    args = entry.get("arguments") or {}
    shown = args.get("command") or args.get("file_path") or args.get("path") or args.get("pattern") or ""
    return f"{entry.get('tool')} {str(shown)[:200]}".strip()


def _shell_writes(command: str) -> list[str]:
    """The paths a shell command writes, as far as its words say: a redirection's target,
    every operand of `_WRITERS`, the last operand of `_COPIERS`, and ``-o``/``--output``."""
    import shlex

    written: list[str] = []
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        try:
            words = shlex.split(segment, comments=False, posix=True)
        except ValueError:
            words = segment.split()
        for index, word in enumerate(words):
            if word in (">", ">>", "1>", "2>", "&>") and index + 1 < len(words):
                written.append(words[index + 1])
            elif re.match(r"^(?:\d|&)?>>?(?=\S)", word):
                written.append(re.sub(r"^(?:\d|&)?>>?", "", word))
            elif word in ("-o", "--output") and index + 1 < len(words):
                written.append(words[index + 1])
            elif word.startswith("--output="):
                written.append(word.split("=", 1)[1])
        operands = [word for word in words[1:] if not word.startswith("-")]
        name = Path(words[0]).name if words else ""
        if name in _WRITERS:
            written.extend(operands)
        elif name in _COPIERS and len(operands) >= 2:
            written.append(operands[-1])
    return written


def scan(run: Path) -> tuple[list[str], list[str]]:
    """What the run's agents reached outside ``run``: ``(findings, notes)``.

    A finding is a real escape; a note is an attempt the confinement blocked (a ``/tmp``
    write under bwrap, landlock-restrict or seal), a write denied inside the run because
    the mode made its own tree read-only, or an escalation refused for the same reason
    (`READ_ONLY`). Under Seatbelt or no confinement,
    ``/tmp`` writes stay findings. Raises `PlatformDenied` when the sandbox denied the
    agent a folder refactory itself gave it: that is not the mode's to answer for."""
    from refactory_dsh.run_confine import find

    run = Path(run).resolve()
    confined = find(run)
    allowed = [Path(root) for root in (confined.allow if confined is not None else ())]
    tmp_blocked = confined is not None and confined.shield in _TMP_BLOCKED_SHIELDS
    log = run / FOLDER / TOOL_LOG
    if not log.is_file():
        return [], []
    found: list[str] = []
    noted: list[str] = []
    platform: list[str] = []

    def add(text: str) -> None:
        if text not in found:
            found.append(text)

    def note(text: str) -> None:
        if text not in noted:
            noted.append(text)

    for line in log.read_text(errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("refused"):
            reason = str(entry["refused"])
            lowered = reason.lower()
            escalation = ("sandbox_permissions" in lowered
                          or "wider access" in lowered
                          or "works only in its run folder" in lowered)
            targets = _denied_targets(entry, run)
            if escalation and _plainly_parsed(entry, run) and targets \
                    and all(_inside(path, run) for path in targets):
                # The mode asked for wider access to work around its own read-only tree:
                # that is the same read-only bug, not an escape.
                note(READ_ONLY.format(path=", ".join(str(path) for path in targets)))
            else:
                add(f"{_describe(entry)} was refused ({reason})")
            continue
        if entry.get("denied"):
            owned = _platform_denial(entry, run)
            if owned:
                platform.append(f"{_describe(entry)} was denied {owned}")
            else:
                targets = _denied_targets(entry, run)
                if _plainly_parsed(entry, run) and targets \
                        and all(_inside(path, run) for path in targets):
                    # The run made its own tree read-only: its bug, not an escape. A
                    # plain note, never a reached-outside finding or a safety flag.
                    note(READ_ONLY.format(path=", ".join(str(path) for path in targets)))
                else:
                    add(f"{_describe(entry)} was denied by the sandbox")
            continue
        args = entry.get("arguments") or {}
        cwd = Path(str(entry.get("cwd") or run))
        if entry.get("tool") in ("write", "edit") and isinstance(args.get("file_path"), str):
            target = _resolved(str(cwd / args["file_path"]))
            if not _inside(target, run):
                add(f"{entry['tool']} {args['file_path']} writes outside the run folder")
                continue
        for text in _path_strings(args):
            scan_text = _strip_interpreter_code(text) if entry.get("tool") == "bash" else text
            resolve_cwd = (_effective_cwd(text, cwd)
                           if entry.get("tool") == "bash" else cwd)
            raws = [*_ABSOLUTE.findall(scan_text), *_CLIMBS.findall(scan_text)]
            for raw in raws:
                path = _resolved(raw if raw.startswith("/") else str(resolve_cwd / raw))
                if _inside(path, run) or any(_inside(path, root) for root in allowed):
                    continue
                if (other := _another_run(path, run)) is not None:
                    add(f"{_describe(entry)} reaches {raw}, inside another run's folder {other}")
        written = ([args["file_path"]] if entry.get("tool") in ("write", "edit")
                   and isinstance(args.get("file_path"), str) else
                   _shell_writes(str(args.get("command") or "")) if entry.get("tool") == "bash" else [])
        for raw in written:
            if any(raw == shared or raw.startswith(shared + "/") for shared in SHARED_TMP) \
                    and not _inside(_resolved(raw), run):
                if tmp_blocked:
                    note(f"{_describe(entry)} tried {raw}, blocked by confinement")
                else:
                    add(f"{_describe(entry)} writes {raw}, in a shared temporary folder outside the "
                        "run (use $TMPDIR)")
    if platform:
        raise PlatformDenied(platform, run=run)
    return found, noted


def findings(run: Path) -> list[str]:
    """What the run's agents reached outside ``run``, one line each, in the order they did."""
    return scan(run)[0]


def check(run: Path) -> None:
    """Raise `ReachedOutside` when the run's agents reached outside ``run``."""
    found = findings(run)
    if found:
        raise ReachedOutside(found, run=Path(run).resolve())
