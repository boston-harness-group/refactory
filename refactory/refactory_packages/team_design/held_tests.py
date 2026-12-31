"""The approved new tests, delivered as the person approved them: approval means approval.

The strategy gate binds the person's verdict to the team's files, among them the approved
new tests (``ops.NEW_TESTS``), each one by its digest (``ops.shown``'s ``new_test_sha256``,
in ``ops.APPROVED``, which is among the gate's reads, and in the op's ``inputs.json``). No
build of the team changes them (``approved_tests``), but design's builder makes every
attempt after the team's, and nothing in design stops a later round from editing an
approved test, to make it pass, say, or from deleting one.

``hold_approved_tests``, the node after every materialise (``design.py``), compares each
approved test in the attempt materialise just committed with its approved digest. One the
attempt changed, deleted or replaced is put back, byte for byte as the op reads it from
``ops.NEW_TESTS`` (the bytes the team's builds were graded with and its winner carried),
and amended into that attempt (``worktree.amend``). What materialise reported follows the
new head (``repo_change.amended``), so the check, the reviews and the delivery all judge
and carry the approved bytes. The design step is asked to say so in ``design.md``, which
the builder reads (``design.FIXED_TESTS_LINE``): the approved test files are fixed, and a
new test goes in a new file.

Nothing the attempt wrote is dropped: its version of the file is saved, byte for byte, in
the run (``RESTORED/<round>/<path>``), and the restoration is named in the
``approved_tests_restored`` fact: ``files``, every approved test put back so far, by its
path in the repository; ``round``, the attempt in which the latest was put back (the run's
commits from its base, as materialise numbers its attempts); and ``restorations``, one
entry a file and round, saying where that round's version is saved and what it did to the
file -- ``added`` when it only added lines (every approved line kept, in order), with the
tests and lines it added; ``changed`` otherwise, with the lines it added and removed;
``deleted`` when it removed the file -- and ``said``, the line a person reads, worded for
each (``_said``). The fact is built from paths and counts only, never from a model's text;
core renders it, in the pull request's description among other places. A file restored
twice in one round (a fix-up amends its attempt) keeps that round's later version.

An attempt that leaves every approved test as approved changes nothing here and records
nothing: its branch, its facts and its delivery are what they were before this node.
Nothing is put back from a file that is not what the gate approved: an approved test whose
file in ``ops.NEW_TESTS`` no longer has its approved digest is refused, by name, and so is
a path in the attempt where a folder, or a symbolic link above it, stands in the way.
"""

from __future__ import annotations

import difflib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

from refactory_dsh import git_exe, repo_change, worktree

from refactory_packages.team_design import ops

#: The fact that names what was put back.
FACT = "approved_tests_restored"
#: Where each round's version of a file put back is saved, under the round's number.
RESTORED = "team/restored/"
#: What the node writes and produces: what materialise reported, which follows the
#: amended attempt (``repo_change.amended``), the versions it saved, and the fact.
WRITES = ("changes.diff", "changed-functions.json", RESTORED)
PRODUCES = ("commit", "files", "changed_functions", FACT)
#: A line that starts a test: a Python test function or method, or a JavaScript one.
TEST_LINE = re.compile(r"^\s*(?:async\s+)?def\s+test|^\s*(?:it|test)\s*\(")


def hold_approved_tests(ctx: Any) -> dict[str, Any]:
    """The op (see the module docstring)."""
    found = worktree.recorded(ctx.workdir)
    approved = _approved(ctx)
    if found is None or found.head == found.base or not approved:
        return {}
    found = worktree.require_current(ctx.workdir)
    texts = _as_approved(ctx, approved)
    changed = [path for path in sorted(approved) if not _holds(found, path, texts[path])]
    if not changed:
        return {}
    root = Path(found.path)
    attempt = len(worktree.git(root, "rev-list", f"{found.base}..{found.head}").split())
    made = [_saved(ctx, found, path, texts[path], attempt) for path in changed]
    for path in changed:
        _put_back(root, path, texts[path])
    found = worktree.amend(found, ctx.workdir, changed, "approved tests restored")
    result: dict[str, Any] = {}
    repo_change.amended(ctx, found, result.__setitem__)
    earlier = ctx.facts.get(FACT) if isinstance(ctx.facts.get(FACT), dict) else {}
    kept = [entry for entry in earlier.get("restorations") or () if isinstance(entry, dict)
            and (entry.get("file"), entry.get("round")) not in {(path, attempt) for path in changed}]
    before = [name for name in earlier.get("files") or () if isinstance(name, str)]
    result[FACT] = {"files": sorted({*before, *changed}), "round": attempt,
                    "restorations": [*kept, *made]}
    return result


def _saved(ctx: Any, found: worktree.Worktree, path: str, approved: str,
           attempt: int) -> dict[str, Any]:
    """What attempt ``attempt`` did to the approved test at ``path`` (``approved``, its
    text), its version saved byte for byte under ``RESTORED`` (see the module docstring)."""
    blob = _blob(found, path)
    if blob is None:
        entry = {"file": path, "round": attempt, "saved": "", "change": "deleted",
                 "tests_added": 0, "lines_added": 0, "lines_removed": len(approved.splitlines())}
        return {**entry, "said": _said(entry)}
    saved = f"{RESTORED}{attempt}/{path}"
    ctx.write_text(saved, "").write_bytes(blob)
    have, want = blob.decode(errors="replace").splitlines(), approved.splitlines()
    added: list[str] = []
    removed = 0
    for kind, i1, i2, j1, j2 in difflib.SequenceMatcher(None, want, have, autojunk=False).get_opcodes():
        if kind in ("insert", "replace"):
            added += have[j1:j2]
        if kind in ("delete", "replace"):
            removed += i2 - i1
    entry = {"file": path, "round": attempt, "saved": saved,
             "change": "added" if added and not removed else "changed",
             "tests_added": sum(1 for line in added if TEST_LINE.match(line)),
             "lines_added": len(added), "lines_removed": removed}
    return {**entry, "said": _said(entry)}


def _said(entry: dict[str, Any]) -> str:
    """The line a person reads for one restoration, from its paths and counts."""
    head = f"{entry['file']}: restored to the approved version; the round-{entry['round']} edit"
    if entry["change"] == "deleted":
        return f"{head} deleted it"
    if entry["change"] == "added":
        tests = entry["tests_added"]
        what = (f"{tests} {'test' if tests == 1 else 'tests'} added" if tests
                else f"{entry['lines_added']} {'line' if entry['lines_added'] == 1 else 'lines'} added")
        return (f"{head} only added to it ({what}) and is saved at {entry['saved']}; to keep "
                "what it added, put it in a new test file")
    lines = entry["lines_added"] + entry["lines_removed"]
    return (f"{head} ({lines} {'line' if lines == 1 else 'lines'} changed) is saved at "
            f"{entry['saved']}")


def _blob(found: worktree.Worktree, path: str) -> bytes | None:
    """The file at ``path`` in the attempt, byte for byte; None when it has none."""
    entry = worktree.git(Path(found.path), "ls-tree", found.head, "--", path).split()
    if len(entry) < 2 or entry[1] != "blob":
        return None
    return subprocess.run([git_exe.git(), "-C", found.path, "cat-file", "blob", entry[2]],
                          capture_output=True, check=True, timeout=300).stdout


def _approved(ctx: Any) -> dict[str, str]:
    """Each approved new test's digest, by its path in the repository, as the strategy
    gate's card recorded it (``ops.APPROVED``); empty when there is no record, or it holds
    no approved new test."""
    if not ctx.exists(ops.APPROVED):
        return {}
    try:
        recorded = json.loads(ctx.read_text(ops.APPROVED))
    except ValueError as exc:
        raise ValueError(f"hold_approved_tests: {ops.APPROVED} cannot be read: {exc}") from exc
    found = recorded.get("new_test_sha256") if isinstance(recorded, dict) else None
    if not isinstance(found, dict) or not all(isinstance(path, str) and isinstance(sha, str)
                                              for path, sha in found.items()):
        return {}
    return dict(found)


def _as_approved(ctx: Any, approved: dict[str, str]) -> dict[str, str]:
    """Each approved new test's text, read from ``ops.NEW_TESTS`` as the op reads it; a
    ``ValueError`` naming any that is gone or no longer has its approved digest."""
    try:
        texts = ops.new_tests(ctx)
    except ValueError as exc:
        raise ValueError(f"hold_approved_tests: {ops.NEW_TESTS}: {exc}") from exc
    differ = [path for path, sha in sorted(approved.items())
              if path not in texts or ops.digest(texts[path]) != sha]
    if differ:
        raise ValueError(f"hold_approved_tests: {', '.join(differ)} in {ops.NEW_TESTS} "
                         f"{'is' if len(differ) == 1 else 'are'} not what the strategy gate "
                         f"approved ({ops.APPROVED}), so the approved bytes cannot be put back")
    return {path: texts[path] for path in approved}


def _holds(found: worktree.Worktree, path: str, text: str) -> bool:
    """Whether the attempt committed ``text`` at ``path``, as a regular file: not when it
    has no file there, or a link, or bytes that are not that text."""
    entry = worktree.git(Path(found.path), "ls-tree", found.head, "--", path).split()
    if len(entry) < 2 or entry[1] != "blob" or entry[0] not in ("100644", "100755"):
        return False
    try:
        return worktree.committed_text(found, Path(path)) == text
    except worktree.AttemptRefused:  # not UTF-8 text
        return False


def _put_back(root: Path, path: str, text: str) -> None:
    """The approved ``text`` written at ``path`` in the worktree ``root``, over whatever
    file or link the attempt left there; a ``ValueError`` when a folder stands there, or a
    file or a symbolic link stands where one of its folders goes."""
    folder = root
    for part in PurePosixPath(path).parts[:-1]:
        folder = folder / part
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"hold_approved_tests: the approved test {path} cannot be put back: "
                             f"{folder.relative_to(root)} is "
                             f"{'a symbolic link' if folder.is_symlink() else 'a file'} in the attempt")
    target = root / path
    if target.is_dir() and not target.is_symlink():
        raise ValueError(f"hold_approved_tests: the approved test {path} cannot be put back: the "
                         "attempt has a folder there")
    if target.is_symlink() or target.exists():
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text.encode())
