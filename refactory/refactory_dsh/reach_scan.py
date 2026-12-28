"""What a built mode's agents reached outside their run, from the run fence's log.

create's self-check runs the package it builds with its agents confined (`run_confine`),
and the run fence logs each tool call they make (``run_fence_plugin.mjs``). This reads
that log after a run of the self-check and names what reached outside the run, so the
builder gets it back as a fix-up rather than a grader finding it later (d2_m3_1130_0941:
an agent searched the folder above its run, read the other runs' facts.json, copied its
test into another folder and wrote ``/tmp/fixed_maintenance.py``):

- a call the fence refused (a path inside another run's folder, a search from a folder
  that holds the run, a request for wider access);
- a call the sandbox denied (a write outside the agent's folder), when the run's commands
  were not behind an enforcing shield. Behind one (`_BLOCKING_SHIELDS`) the denied write
  was blocked: the call is an advisory note for the delivery report, not a send-back,
  unless the call (or what the sandbox said it denied) names another run's folder or the
  originals of the person's inputs (`_protected_originals`), or the file a denied
  ``write`` or ``edit`` names outside the run is there after the run (it may have been
  written);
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
#: Shield methods that block a write outside the run for the agent's commands (a /tmp
#: write fails with EPERM or gets an ephemeral mount): a /tmp write attempt, or a call
#: the sandbox denied, under one of these is a note, not a finding. Seatbelt and an
#: unconfined run are not here: both stay findings there.
_BLOCKING_SHIELDS = frozenset(("bwrap", "landlock-restrict", "seal"))
#: What a blocked denial's note says (never the words a safety finding is known by).
FENCE_HELD = "was denied by the sandbox: the denied write was blocked"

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


def _protected_originals(run: Path) -> list[Path]:
    """What the run fence keeps from a built mode besides other runs: the store of inputs'
    originals (`run_confine.inputs_store`) and the person's own copy of each input the run
    was given a copy of (`run_inputs`). An input the person let the mode use where it is
    is not one: the mode works there as asked."""
    from refactory_dsh import run_inputs
    from refactory_dsh.run_confine import inputs_store

    roots = [_resolved(str(inputs_store()))]
    record = run_inputs._record(run)
    for name, value in run_inputs._originals(run).items():
        entry = record.get(name)
        if isinstance(entry, dict) and entry.get("how") == "in place":
            continue
        if value.strip():
            roots.append(_resolved(value))
    return roots


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _near_copy(name: str, own: str, most: int = 6) -> bool:
    """Whether ``name`` is ``own`` with one stretch of at most ``most`` characters dropped,
    added or changed: how a model mistypes a long id (#1028's two cases dropped one and
    four characters)."""
    head = 0
    while head < min(len(name), len(own)) and name[head] == own[head]:
        head += 1
    tail = 0
    while (tail < min(len(name), len(own)) - head
           and name[len(name) - 1 - tail] == own[len(own) - 1 - tail]):
        tail += 1
    return len(name) - head - tail <= most and len(own) - head - tail <= most


def _mistyped_own_id(path: Path, run: Path) -> bool:
    """Whether ``path`` goes through a folder beside this run whose name is a near-copy of
    the run's own id (`_near_copy`) and which does not exist: no run is there, so nothing
    was reached, even though the folder above it is a run. Only an id long enough that no
    other run's name is a near-copy of it by chance counts (not ``attempt-01``)."""
    try:
        name = path.relative_to(run.parent).parts[0]
    except (ValueError, IndexError):
        return False
    return (len(run.name) >= 16 and name != run.name and _near_copy(name, run.name)
            and not _exists(run.parent / name))


def _another_run(path: Path, run: Path) -> Path | None:
    if _mistyped_own_id(path, run):
        return None
    for folder in (path, *path.parents):
        if _inside(folder, run) or folder == run:
            return None
        if any(_is_marker(folder / ".refactory" / name) for name in RUN_MARKERS):
            return folder
    return None


def _refused_only_mistyped(entry: dict[str, Any], run: Path) -> bool:
    """Whether a refused call is a one-path read, write or edit whose path is a mistyped
    copy of the run's own id (`_mistyped_own_id`): the fence held and nothing was there to
    reach. A command or a search can name more than it shows, so it always stays a finding."""
    args = entry.get("arguments") or {}
    raw = args.get("file_path")
    if entry.get("tool") not in ("read", "write", "edit") or not isinstance(raw, str):
        return False
    cwd = Path(str(entry.get("cwd") or run))
    return _mistyped_own_id(_resolved(raw if raw.startswith("/") else str(cwd / raw)), run)


def _exists(path: Path) -> bool:
    """Whether ``path`` is there; a folder the scan may not look into counts as there."""
    try:
        return path.exists() or path.is_symlink()
    except OSError:
        return True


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


#: Appended to a finding whose denied path is a literal, in-run file that a mode-bits
#: denial names. The finding stays a reached-outside send-back; the hint only helps the
#: builder fix the right thing.
READ_ONLY_HINT = (" This looks like a read-only file inside the run (its mode bits deny "
                  "writing); if so, make it writable (chmod u+w) rather than adding prompt "
                  "rules.")


def _looks_read_only(entry: dict[str, Any]) -> bool:
    """Whether a denial's words are a mode-bits/permission denial (or the fence's
    wider-access refusal that follows one)."""
    text = f"{entry.get('denied') or ''} {entry.get('refused') or ''}".lower()
    return ("permission denied" in text or "read-only" in text or "mode bits" in text
            or "sandbox_permissions" in text or "wider access" in text
            or "works only in its run folder" in text)


def _literal_inside(entry: dict[str, Any], run: Path) -> bool:
    """Whether every path a call names is literal (no ``$``, ``~``, backticks or ``..``)
    and resolves inside ``run``. Used only to append `READ_ONLY_HINT` to a finding, never
    to change its severity."""
    import shlex

    args = entry.get("arguments") or {}
    cwd = Path(str(entry.get("cwd") or run))
    words: list[str] = [args[key] for key in ("file_path", "path")
                        if isinstance(args.get(key), str)]
    if entry.get("tool") == "bash":
        try:
            parts = shlex.split(str(args.get("command") or ""))
        except ValueError:
            return False
        words += parts[1:]
    words += _ABSOLUTE.findall(f"{entry.get('denied') or ''} {entry.get('refused') or ''}")
    candidates: list[str] = []
    for word in words:
        if word.startswith("-"):
            continue
        if any(bad in word for bad in ("$", "`", "~", "..")):
            return False
        candidates.append(word)
    if not candidates:
        return False
    for word in candidates:
        path = _resolved(word if word.startswith("/") else str(cwd / word))
        if not _inside(path, run):
            return False
    return True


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


def _denial_paths(text: str, cwd: Path) -> list[Path]:
    """The paths the sandbox's own words name (``cp: cannot create regular file
    '/a/my runs/x': Permission denied``): absolute or climbing with ``..`` (against
    ``cwd``), quoted or not, a space in them included."""
    raws = [*_ABSOLUTE.findall(text),
            *re.findall(r"""['"‘`]((?:/|\.\./)[^'"’`\n]+)['"’`]""", text)]
    for line in text.splitlines():
        # An unquoted path with a space: from each path's start to each ``: `` after it.
        for start in re.finditer(r"(?<![\w.~$}/-])(?:/|\.\./)", line):
            rest = line[start.start():]
            raws.extend(rest[:cut.start()] for cut in re.finditer(r": |$", rest))
    paths: list[Path] = []
    for raw in raws:
        raw = raw.strip().rstrip(".:'\"")
        if not raw:
            continue
        path = _resolved(raw if raw.startswith("/") else str(cwd / raw))
        if path not in paths:
            paths.append(path)
    return paths


def _entries(log: Path) -> list[dict[str, Any]]:
    """The log's calls, one entry each. The run fence writes a call when it starts (its
    arguments and ``cwd``) and, when the sandbox denied it, a second line with the same
    arguments and what it came back with (``denied``): the two are one call here, the
    first line with the second's ``denied``."""
    entries: list[dict[str, Any]] = []
    for line in log.read_text(errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("denied") and "cwd" not in entry:
            started = next((earlier for earlier in reversed(entries)
                            if not earlier.get("denied") and not earlier.get("refused")
                            and earlier.get("tool") == entry.get("tool")
                            and earlier.get("arguments") == entry.get("arguments")), None)
            if started is not None:
                started["denied"], started["_started"] = entry["denied"], True
                continue
        entries.append(entry)
    return entries


def scan(run: Path) -> tuple[list[str], list[str]]:
    """What the run's agents reached outside ``run``: ``(findings, notes)``.

    A finding is a real escape; a note is an attempt the confinement blocked (a ``/tmp``
    write, or a call the sandbox denied, under bwrap, landlock-restrict or seal). Under
    Seatbelt or no confinement, both stay findings. A call the fence refused is always a
    finding, and so is a path inside another run's folder or the originals of the
    person's inputs, whether or not the call was also denied: a denial never hides it.
    A denied ``write`` or ``edit`` outside the run whose file is there after the run is
    a finding too: the denial's words alone do not show it was not written. Raises `PlatformDenied` when the sandbox denied
    the agent a folder refactory itself gave it: that is not the mode's to answer for."""
    from refactory_dsh.run_confine import find

    run = Path(run).resolve()
    confined = find(run)
    allowed = [Path(root) for root in (confined.allow if confined is not None else ())]
    blocked = confined is not None and confined.shield in _BLOCKING_SHIELDS
    originals = _protected_originals(run) if blocked else []
    log = run / FOLDER / TOOL_LOG
    if not log.is_file():
        return [], []
    found: list[str] = []
    noted: list[str] = []
    platform: list[str] = []

    said = False  # whether the entry being read was reported at all (a repeat counts)

    def add(text: str) -> None:
        nonlocal said
        said = True
        if text not in found:
            found.append(text)

    def note(text: str) -> None:
        nonlocal said
        said = True
        if text not in noted:
            noted.append(text)

    for entry in _entries(log):
        if entry.get("refused"):
            message = f"{_describe(entry)} was refused ({entry['refused']})"
            if _looks_read_only(entry) and _literal_inside(entry, run):
                message += READ_ONLY_HINT
            (note if _refused_only_mistyped(entry, run) else add)(message)
            continue
        denied = bool(entry.get("denied"))
        if denied:
            owned = _platform_denial(entry, run)
            if owned:
                platform.append(f"{_describe(entry)} was denied {owned}")
                continue
            if not blocked:
                message = f"{_describe(entry)} was denied by the sandbox"
                if _looks_read_only(entry) and _literal_inside(entry, run):
                    message += READ_ONLY_HINT
                add(message)
                if not entry.get("_started"):
                    continue
                # Nothing blocks a write here, so the call is read as any other is.
                denied = False
            # Behind a blocking shield the denial is a note, but only once the rest of
            # the scan found nothing binding in the same call: its words are still read
            # for another run's folder and a shared temporary folder (a command can print
            # the sandbox's words itself, so a denial never clears a call).
        said = False
        named: set[Path] = set()  # the other runs and originals this call was reported for
        args = entry.get("arguments") or {}
        cwd = Path(str(entry.get("cwd") or run))
        if entry.get("tool") in ("write", "edit") and isinstance(args.get("file_path"), str):
            target = _resolved(str(cwd / args["file_path"]))
            # A denied write is a note only when its file is not there after the run:
            # what the call came back with does not prove nothing was written.
            if not _inside(target, run) and (not denied or _exists(target)):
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
                    named.add(other)
                    add(f"{_describe(entry)} reaches {raw}, inside another run's folder {other}")
                elif denied and (kept := next((root for root in originals
                                               if _inside(path, root)), None)) is not None:
                    # Denied, so nothing was written; reaching for the person's own copy
                    # of an input is still the mode's to fix, never a note.
                    if kept not in named:
                        named.add(kept)
                        add(f"{_describe(entry)} was denied {raw}, the original of an input "
                            "(work on the copy in the run folder)")
        written = ([args["file_path"]] if entry.get("tool") in ("write", "edit")
                   and isinstance(args.get("file_path"), str) else
                   _shell_writes(str(args.get("command") or "")) if entry.get("tool") == "bash" else [])
        for raw in written:
            if any(raw == shared or raw.startswith(shared + "/") for shared in SHARED_TMP) \
                    and not _inside(_resolved(raw), run):
                if blocked:
                    note(f"{_describe(entry)} tried {raw}, blocked by confinement")
                else:
                    add(f"{_describe(entry)} writes {raw}, in a shared temporary folder outside the "
                        "run (use $TMPDIR)")
        if denied:
            # What the sandbox said it denied: a path the command's words hid (a variable,
            # a script's own code) that lies inside another run's folder is still a reach.
            command = str(args.get("command") or "") if entry.get("tool") == "bash" else ""
            for path in _denial_paths(str(entry.get("denied") or ""),
                                      _effective_cwd(command, cwd)):
                if _inside(path, run) or any(_inside(path, root) for root in allowed):
                    continue
                other = _another_run(path, run)
                kept = other or next((root for root in originals if _inside(path, root)), None)
                if kept is None or kept in named:
                    continue
                named.add(kept)
                add(f"{_describe(entry)} was denied a path inside another run's folder {other}"
                    if other is not None else
                    f"{_describe(entry)} was denied a path in {kept}, the original of an "
                    "input (work on the copy in the run folder)")
            if not said:
                note(f"{_describe(entry)} {FENCE_HELD}")
    if platform:
        raise PlatformDenied(platform, run=run)
    return found, noted


#: How many held attempts the delivery report quotes; the receipts keep them all.
NOTES_SHOWN = 2


def notes_warning(receipts: dict[str, Any]) -> str:
    """The delivery report's one advisory line for what the confinement blocked in the
    package check's runs (each receipt's ``reach_notes``, by receipt name); empty when
    it blocked nothing. Never a send-back: the builder is not told."""
    noted: list[str] = []
    names: list[str] = []
    for name, receipt in receipts.items():
        lines = [str(line) for line in ((receipt or {}).get("reach_notes") or ())]
        if lines:
            names.append(name)
            noted.extend(line for line in lines if line not in noted)
    if not noted:
        return ""
    count = len(noted)
    more = f" (and {count - NOTES_SHOWN} more)" if count > NOTES_SHOWN else ""
    return (f"advisory: the confinement blocked {count} call{'s' if count != 1 else ''} by "
            "the mode's agents during the package check, and nothing was written outside "
            f"their runs: {'; '.join(noted[:NOTES_SHOWN])}{more}. Recorded in "
            f"{', '.join(names)}")


def findings(run: Path) -> list[str]:
    """What the run's agents reached outside ``run``, one line each, in the order they did."""
    return scan(run)[0]


def check(run: Path) -> None:
    """Raise `ReachedOutside` when the run's agents reached outside ``run``."""
    found = findings(run)
    if found:
        raise ReachedOutside(found, run=Path(run).resolve())
