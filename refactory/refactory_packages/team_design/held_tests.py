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
and carry the approved bytes. The restoration is named in the ``approved_tests_restored``
fact, ``{"files": [...], "round": N}``: every approved test put back so far, by its path in
the repository, and the attempt in which the latest one was put back (the run's commits
from its base, as materialise numbers its attempts). The fact is built from paths and
counts only, never from a model's text, and core renders it for the person.

An attempt that leaves every approved test as approved changes nothing here and records
nothing: its branch, its facts and its delivery are what they were before this node.
Nothing is put back from a file that is not what the gate approved: an approved test whose
file in ``ops.NEW_TESTS`` no longer has its approved digest is refused, by name, and so is
a path in the attempt where a folder, or a symbolic link above it, stands in the way.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

from refactory_dsh import repo_change, worktree

from refactory_packages.team_design import ops

#: The fact that names what was put back.
FACT = "approved_tests_restored"
#: What the node writes and produces: what materialise reported, which follows the
#: amended attempt (``repo_change.amended``), and the fact.
WRITES = ("changes.diff", "changed-functions.json")
PRODUCES = ("commit", "files", "changed_functions", FACT)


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
    for path in changed:
        _put_back(root, path, texts[path])
    found = worktree.amend(found, ctx.workdir, changed, "approved tests restored")
    result: dict[str, Any] = {}
    repo_change.amended(ctx, found, result.__setitem__)
    earlier = ctx.facts.get(FACT)
    before = earlier.get("files") if isinstance(earlier, dict) else None
    files = sorted({*(name for name in before or () if isinstance(name, str)), *changed})
    attempt = len(worktree.git(root, "rev-list", f"{found.base}..{found.head}").split())
    result[FACT] = {"files": files, "round": attempt}
    return result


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
