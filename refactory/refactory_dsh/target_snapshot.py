"""A plain folder as a repository-changing run's target: snapshotted, never written (C31).

`repo_change` works on a git repository: a run branches from a pinned commit in its own
worktree. A folder that is not in any git repository has no commit to branch from, so
the run snapshots it instead: `snapshot` copies it into ``<run>/target-snapshot/<name>``
(writable, without ``.factory``, the run folder or any nested ``.git``), makes that copy
a git repository with one commit by a fixed author, and the run branches from that. The
person's folder is only ever read.

What the run made comes back as files (`write_result`): ``<run>/result/changes.patch``,
the change from the snapshot's commit to the run's head, and each changed file under
``<run>/result/files/``, with a sentence on how to apply them. Nothing is pushed and no
pull request is opened: there is no repository of the person's to open one on.

A folder *inside* a git repository is not a plain folder: it stays refused
(`worktree.repository_root`), since whether the person meant the repository or the
folder is theirs to say.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from refactory_dsh import git_exe, input_guard, worktree

#: Where a run keeps its snapshots, under its own directory.
SNAPSHOTS = "target-snapshot"

#: What a snapshot records about itself, inside its own ``.git`` so that anything holding
#: the target's path (`worktree.Worktree.target`) can tell it is one.
RECORD = "refactory-snapshot.json"

#: Where `write_result` puts what the run changed, under the run's directory.
RESULT = "result"
PATCH = "changes.patch"
FILES = "files"


def is_plain_folder(path: Path) -> bool:
    """Whether ``path`` is a directory that no git repository holds: not one, not in one.

    Both git's own answer and the path's ancestors are asked, so a repository git will
    not open here (another owner's, or one above a ceiling directory) is not mistaken
    for a plain folder: that stays `worktree.repository_root`'s refusal.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        return False
    if any((place / ".git").exists() for place in (path, *path.parents)):
        return False
    try:
        worktree.git(path, "rev-parse", "--git-dir")
    except ValueError as error:
        return "not a git repository" in str(error)
    return False


def snapshot_of(target: Path | str) -> Path | None:
    """The folder the repository ``target`` is a snapshot of, or None when it is no snapshot."""
    found = worktree._json(Path(target) / ".git" / RECORD)
    original = str(found.get("original") or "")
    return Path(original) if original else None


def _git(repo: Path, *args: str) -> str:
    return worktree.git(repo, *worktree.NO_HOOKS, "-c", "gc.auto=0", "-c", "maintenance.auto=false",
                        "-c", "commit.gpgsign=false", "-c", f"core.excludesFile={os.devnull}", *args,
                        env={**os.environ, **worktree.COMMITTER})


def snapshot(original: Path, run: Path) -> Path:
    """The run's git snapshot of the plain folder ``original``, made once per run.

    A redo of the run's prepare finds the snapshot it made and keeps it, so the run's
    base commit never moves under it. One a died prepare left half made is made again.
    Files the folder's own ``.gitignore`` names are copied but not committed, as a
    repository would have them; the person's global excludes are not applied.
    """
    original, run = Path(original).expanduser().resolve(), Path(run).resolve()
    name = original.name or "folder"
    dest = run / SNAPSHOTS / name
    found = worktree._json(dest / ".git" / RECORD)
    if found.get("original") == str(original) and found.get("commit"):
        try:
            if worktree.git(dest, "rev-parse", "-q", "--verify", f"{found['commit']}^{{commit}}").strip():
                return dest
        except ValueError:
            pass
    staging = dest.with_name(f".{name}.new")
    for leftover in (dest, staging):
        if leftover.exists() or leftover.is_symlink():
            input_guard._make_writable(leftover)
            shutil.rmtree(leftover)
    try:
        # A nested repository's files are the folder's files: copied without its `.git`,
        # they are committed in the snapshot instead of left out as an embedded repository.
        input_guard.copy_folder(original, staging, run_dir=run, leave_out=frozenset({".git"}))
    except (shutil.Error, OSError) as error:
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(f"the target {original} is a plain folder, and it could not be copied into "
                         f"this run's snapshot {dest}: {error}") from error
    _git(staging, "init", "-q", "-b", "main")
    _git(staging, "add", "--all")
    _git(staging, "commit", "-q", "--no-verify", "--allow-empty", "-m", f"Snapshot of {original}")
    commit = worktree.git(staging, "rev-parse", "HEAD").strip()
    worktree._write_json(staging / ".git" / RECORD, {
        "original": str(original), "commit": commit, "run": str(run),
        "created": datetime.now(timezone.utc).isoformat()})
    staging.rename(dest)
    return dest


def _blob(repo: Path, rev: str, path: str) -> bytes:
    """What ``path`` holds at ``rev``, as bytes: a changed file may be binary."""
    args = ("cat-file", "blob", f"{rev}:{path}")
    done = subprocess.run([git_exe.program(*args), "-C", str(repo), *args],
                          capture_output=True, timeout=300)
    if done.returncode != 0:
        raise ValueError(f"git cat-file could not read {path} at {rev[:12]} in {repo}: "
                         f"{done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def write_result(found: worktree.Worktree, run: Path, original: Path) -> dict[str, Any]:
    """What a run on a snapshot made, as a patch and files under ``<run>/result/``.

    Written again whole on each report, so it is always the branch's change from the
    snapshot's commit to the run's head. Returns the report's fields, with ``apply``, a
    sentence on how to bring the change into ``original``.
    """
    repo, run = Path(found.path), Path(run).resolve()
    result = run / RESULT
    if result.exists():
        input_guard._make_writable(result)
        shutil.rmtree(result)
    files = result / FILES
    files.mkdir(parents=True)
    patch = result / PATCH
    diff = ("diff", "--binary", "--no-color", "--no-ext-diff", found.base, found.head)
    done = subprocess.run([git_exe.program(*diff), "-C", str(repo), *diff], capture_output=True, timeout=300)
    if done.returncode != 0:
        raise ValueError(f"git diff could not write the run's patch in {repo}: "
                         f"{done.stderr.decode(errors='replace').strip()}")
    patch.write_bytes(done.stdout)
    listing = worktree.git(repo, "diff", "--name-status", "--no-renames", "-z", found.base, found.head)
    fields = listing.split("\0")
    changed: list[str] = []
    deleted: list[str] = []
    for status, path in zip(fields[0::2], fields[1::2]):
        if status.startswith("D"):
            deleted.append(path)
            continue
        changed.append(path)
        mode = worktree.git(repo, "ls-tree", found.head, "--", path).split(" ", 1)[0]
        written = files / path
        written.parent.mkdir(parents=True, exist_ok=True)
        content = _blob(repo, found.head, path)
        if mode == "120000":
            written.symlink_to(os.fsdecode(content))
            continue
        written.write_bytes(content)
        if mode == "100755":
            written.chmod(0o755)
    folder = shlex.quote(str(original))
    apply = (f"Your folder {original} was only read: this run worked on a snapshot of it, and nothing "
             f"was pushed. To bring the change into your folder, run `cd {folder} && git apply "
             f"{shlex.quote(str(patch))}`, or copy the files under {files} into it"
             + (f" and delete {', '.join(deleted)}" if deleted else "") + ".")
    return {"snapshot_of": str(original), "patch": str(patch), "result_files": str(files),
            "changed": changed, "deleted": deleted, "apply": apply}


def apply_command(found: worktree.Worktree, run: Path) -> str | None:
    """The shell command that applies a snapshot run's patch to the folder, or None."""
    original = snapshot_of(found.target)
    if original is None:
        return None
    patch = Path(run).resolve() / RESULT / PATCH
    return f"cd {shlex.quote(str(original))} && git apply {shlex.quote(str(patch))}"


def no_pull_request(original: Path | str) -> str:
    """Why delivery opens no pull request for a snapshot target, for the plan and the gate."""
    return (f"the target {original} is a plain folder, not a git repository, so there is no repository to "
            f"open a pull request on; the change comes back as {RESULT}/{PATCH} and the changed files under "
            f"{RESULT}/{FILES}/ in the run's folder, and your folder is never written")


def describe(original: Path | str, snapshot_path: Path | str) -> str:
    """The sentence emit's scope adds for a snapshot target."""
    return (f"{snapshot_path} is this run's snapshot of the plain folder {original}, which is only read: "
            "never write to that folder, or run git, chmod or anything else in it.")

