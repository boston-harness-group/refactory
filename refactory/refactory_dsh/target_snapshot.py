"""A plain folder as a repository-changing run's target: snapshotted, never written (C31).

`repo_change` works on a git repository: a run branches from a pinned commit in its own
worktree. A folder that is not in any git repository has no commit to branch from, so
the run snapshots it instead: `snapshot` copies it into ``<run>/target-snapshot/<name>``
(writable, without ``.factory``, the run folder or any nested ``.git``; a link into the
folder stays a link, one out of it is left out and named), makes that copy a git
repository with every file in one commit by a fixed author -- a plain folder has no
``.gitignore`` meaning, so a file it names is committed too -- and the run branches from
that. The person's folder is only ever read. Every git call here runs without the
variables that point git elsewhere (`GIT_DIR` and its kin, set inside a git hook), so
none can reach the person's folder.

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

#: The variables that make git act on another repository, index or object store than the
#: one it is run in. Set (as git sets them for a hook), they would point a snapshot's
#: `init` or `add` at the person's folder.
GIT_LOCATION_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
                    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES")


def _env(**extra: str) -> dict[str, str]:
    """This process's environment without `GIT_LOCATION_ENV`, plus ``extra``."""
    return {**{key: value for key, value in os.environ.items() if key not in GIT_LOCATION_ENV}, **extra}


def is_plain_folder(path: Path, run: Path | None = None) -> bool:
    """Whether ``path`` is a directory that no git repository holds: not one, not in one.

    Both git's own answer and the path's ancestors are asked, so a repository git will
    not open here (another owner's, or one above a ceiling directory) is not mistaken
    for a plain folder: that stays `worktree.repository_root`'s refusal. A directory this
    process cannot read is refused here, in words, since nothing could be snapshotted.

    A folder inside the ``run`` folder that has no repository of its own between it and
    the run (a protected copy of the person's input that create's smoke made there) is
    the run's own, so it is plain wherever the run folder lives, even inside a project
    that is a git repository.
    """
    path = Path(path).expanduser().resolve()
    try:
        if not path.is_dir():
            return False
        if not os.access(path, os.R_OK | os.X_OK):
            raise PermissionError(13, "permission denied")
        owner = Path(run).resolve() if run is not None else None
        inside_run = owner is not None and path != owner and path.is_relative_to(owner)
        # Inside the run, only the folders up to the run folder are asked, the run folder
        # included: it may sit in a project that is a repository, which does not make the
        # run's copy part of it, but a repository at or below it does.
        above = [place for place in (path, *path.parents)
                 if not inside_run or place.is_relative_to(owner)]
        if any((place / ".git").exists() for place in above):
            return False
        if inside_run:
            return True
    except OSError as error:
        raise ValueError(f"the target {path} cannot be read ({error.strerror or error}), so this run "
                         "cannot tell whether it is a repository or copy it; give yourself read "
                         "access to it, or pass another target") from error
    try:
        worktree.git(path, "rev-parse", "--git-dir", env=_env())
    except ValueError as error:
        return "not a git repository" in str(error)
    return False


def snapshot_of(target: Path | str) -> Path | None:
    """The folder the repository ``target`` is a snapshot of, or None when it is no snapshot."""
    found = worktree._json(Path(target) / ".git" / RECORD)
    original = str(found.get("original") or "")
    return Path(original) if original else None


def left_out_links(target: Path | str) -> list[str]:
    """The links a snapshot left out, by their paths in the folder: they point outside it."""
    found = worktree._json(Path(target) / ".git" / RECORD)
    return [str(path) for path in found.get("left_out_links") or []]


def _git(repo: Path, *args: str) -> str:
    return worktree.git(repo, *worktree.NO_HOOKS, "-c", "gc.auto=0", "-c", "maintenance.auto=false",
                        "-c", "commit.gpgsign=false", *args, env=_env(**worktree.COMMITTER))


def snapshot(original: Path, run: Path) -> Path:
    """The run's git snapshot of the plain folder ``original``, made once per run.

    A redo of the run's prepare finds the snapshot it made and keeps it, so the run's
    base commit never moves under it. One a died prepare left half made is made again.
    Every file copied is committed, whatever a ``.gitignore`` there says: in a folder that
    is no repository it means nothing, and a check may read what it names (a data file,
    an ``.env``). Links that point outside the folder are left out and recorded.
    """
    original, run = Path(original).expanduser().resolve(), Path(run).resolve()
    name = original.name or "folder"
    dest = run / SNAPSHOTS / name
    found = worktree._json(dest / ".git" / RECORD)
    if found.get("original") == str(original) and found.get("commit"):
        try:
            if worktree.git(dest, "rev-parse", "-q", "--verify", f"{found['commit']}^{{commit}}",
                            env=_env()).strip():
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
        outside = input_guard.copy_folder(original, staging, run_dir=run, leave_out=frozenset({".git"}),
                                          keep_inside_links=True)
    except (shutil.Error, OSError) as error:
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(f"the target {original} is a plain folder, and it could not be copied into "
                         f"this run's snapshot {dest}: {error}") from error
    _git(staging, "init", "-q", "-b", "main")
    _git(staging, "add", "--all", "--force")
    _git(staging, "commit", "-q", "--no-verify", "--allow-empty", "-m", f"Snapshot of {original}")
    commit = worktree.git(staging, "rev-parse", "HEAD", env=_env()).strip()
    worktree._write_json(staging / ".git" / RECORD, {
        "original": str(original), "commit": commit, "run": str(run), "left_out_links": outside,
        "created": datetime.now(timezone.utc).isoformat()})
    staging.rename(dest)
    return dest


def _read_git(repo: Path, *args: str) -> str:
    """What a reading git command prints in the person's repository ``repo``.

    No optional locks (`GIT_OPTIONAL_LOCKS`), so nothing is refreshed there: a `status`
    or `ls-files` that rewrote the index would change the person's `.git`.
    """
    return worktree.git(repo, "-c", "core.fsmonitor=false", *args, env=_env(GIT_OPTIONAL_LOCKS="0"))


def _working_files(original: Path, run: Path) -> list[str]:
    """The paths git sees in ``original``'s work tree: tracked and untracked, not ignored.

    What a person has there, committed or not, minus what their ignores leave out (a
    ``node_modules``, a build). The run folder and ``.factory`` are the run's own.
    """
    listed = _read_git(original, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    found: list[str] = []
    for relative in dict.fromkeys(path for path in listed.split("\0") if path):
        full = original / relative
        if ".factory" in Path(relative).parts or full.resolve().is_relative_to(run):
            continue
        if full.is_symlink() or full.is_file():
            found.append(relative)
    return found


def clone_repository(original: Path, run: Path) -> Path:
    """The run's own clone of the person's git repository ``original``, made once per run.

    A built mode never works in the person's repository (C40): no branch, worktree,
    commit, hook or index write there. The clone copies the repository's objects into
    ``<run>/target-snapshot/<name>`` (``git clone --no-hardlinks``, which only reads the
    person's ``.git``), with every branch and tag, HEAD's commit checked out, and no remote,
    so nothing can be pushed back. Then the person's working state -- staged, unstaged and
    untracked changes, and deletions -- is committed on top, as one commit, so the run
    starts from what the person has on disk. A ``base`` the run names is resolved in the
    clone instead. A redo keeps the clone it made.
    """
    original, run = Path(original).expanduser().resolve(), Path(run).resolve()
    name = original.name or "repository"
    dest = run / SNAPSHOTS / name
    found = worktree._json(dest / ".git" / RECORD)
    if found.get("original") == str(original) and found.get("commit"):
        try:
            if worktree.git(dest, "rev-parse", "-q", "--verify", f"{found['commit']}^{{commit}}",
                            env=_env()).strip():
                return dest
        except ValueError:
            pass
    staging = dest.with_name(f".{name}.new")
    for leftover in (dest, staging):
        if leftover.exists() or leftover.is_symlink():
            input_guard._make_writable(leftover)
            shutil.rmtree(leftover)
    staging.parent.mkdir(parents=True, exist_ok=True)
    head = _read_git(original, "rev-parse", "--verify", "HEAD^{commit}").strip()
    files = _working_files(original, run)
    try:
        _git(staging.parent, "clone", "-q", "--no-hardlinks", "--no-checkout", str(original), str(staging))
        # Every branch the person has, as a branch of the clone, then no way back to theirs.
        for ref in _git(staging, "for-each-ref", "--format=%(refname)", "refs/remotes/origin/").split():
            if ref != "refs/remotes/origin/HEAD":
                _git(staging, "update-ref", "refs/heads/" + ref.removeprefix("refs/remotes/origin/"), ref)
        _git(staging, "remote", "remove", "origin")
        _git(staging, "checkout", "-q", "--force", "--detach", head)
        for tracked in _git(staging, "ls-files", "-z").split("\0"):
            if tracked and ((staging / tracked).is_symlink() or (staging / tracked).is_file()):
                (staging / tracked).unlink()
        for relative in files:
            source, copied = original / relative, staging / relative
            copied.parent.mkdir(parents=True, exist_ok=True)
            if copied.is_symlink() or copied.exists():
                copied.unlink()
            if source.is_symlink():
                copied.symlink_to(os.readlink(source))
            else:
                shutil.copy2(source, copied)
                copied.chmod(copied.stat().st_mode | 0o200)
        _git(staging, "add", "--all", "--force")
        if _git(staging, "status", "--porcelain").strip():
            _git(staging, "commit", "-q", "--no-verify", "-m", f"Working state of {original}")
    except (ValueError, shutil.Error, OSError) as error:
        if staging.exists():
            input_guard._make_writable(staging)
            shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(f"the target {original} could not be cloned into this run's {dest}: {error}") from error
    commit = worktree.git(staging, "rev-parse", "HEAD", env=_env()).strip()
    worktree._write_json(staging / ".git" / RECORD, {
        "original": str(original), "kind": "clone", "head": head, "commit": commit, "run": str(run),
        "created": datetime.now(timezone.utc).isoformat()})
    staging.rename(dest)
    return dest


def _kind(target: Path | str) -> str:
    """``clone`` for a clone of a person's repository, ``snapshot`` for a plain folder's."""
    return str(worktree._json(Path(target) / ".git" / RECORD).get("kind") or "snapshot")


def _blob(repo: Path, rev: str, path: str) -> bytes:
    """What ``path`` holds at ``rev``, as bytes: a changed file may be binary."""
    args = ("cat-file", "blob", f"{rev}:{path}")
    done = subprocess.run([git_exe.program(*args), "-C", str(repo), *args],
                          capture_output=True, timeout=300, env=_env())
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
    done = subprocess.run([git_exe.program(*diff), "-C", str(repo), *diff], capture_output=True, timeout=300,
                          env=_env())
    if done.returncode != 0:
        raise ValueError(f"git diff could not write the run's patch in {repo}: "
                         f"{done.stderr.decode(errors='replace').strip()}")
    patch.write_bytes(done.stdout)
    listing = worktree.git(repo, "diff", "--name-status", "--no-renames", "-z", found.base, found.head, env=_env())
    fields = listing.split("\0")
    changed: list[str] = []
    deleted: list[str] = []
    for status, path in zip(fields[0::2], fields[1::2]):
        if status.startswith("D"):
            deleted.append(path)
            continue
        changed.append(path)
        mode = worktree.git(repo, "ls-tree", found.head, "--", path, env=_env()).split(" ", 1)[0]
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
    copy = "a clone" if _kind(found.target) == "clone" else "a snapshot"
    apply = (f"Your folder {original} was only read: this run worked on {copy} of it, and nothing "
             f"was pushed. To bring the change into your folder, run `cd {folder} && git apply "
             f"{shlex.quote(str(patch))}`, or copy the files under {files} into it"
             + (f" and delete {', '.join(deleted)}" if deleted else "") + ".")
    outside = left_out_links(found.target)
    if outside:
        apply += (f" The links {', '.join(outside)} point outside your folder, so the run never had "
                  "them and the change leaves them as they are.")
    return {"snapshot_of": str(original), "patch": str(patch), "result_files": str(files),
            "changed": changed, "deleted": deleted, "left_out_links": outside, "apply": apply}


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
    outside = left_out_links(snapshot_path)
    if _kind(snapshot_path) == "clone":
        return (f"{snapshot_path} is this run's clone of the git repository {original}, with its "
                "uncommitted and untracked changes committed on top; that repository is only read: "
                "never write to it, or run git, chmod or anything else in it.")
    return (f"{snapshot_path} is this run's snapshot of the plain folder {original}, which is only read: "
            "never write to that folder, or run git, chmod or anything else in it."
            + (f" These links point outside the folder and are not in the snapshot: {', '.join(outside)}."
               if outside else ""))

