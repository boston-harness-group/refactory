"""Where a design run's team keeps its candidates: commits in a store inside the run, and
the clones a build or a grading works in, outside it.

A candidate of the team's design-run op (``ops.py``, akashgit/refactory#14) is a commit.
This module has one job: those commits and the folders made from them.

**The store** (``Store``) is a bare repository in the op's folder of the run
(``team_build/store.git``), made once as a clone of the run's target repository that shares
its objects (``git clone --bare --shared``), so the run's attempts -- which its worktree
commits into the target's object store -- are there without a copy. Each candidate is kept
under ``refs/team/<id>`` (``REF``). A new candidate's commit is made from its parent's and
the files its build changed with git's plumbing on an index of its own (``Store.commit``):
the parent's tree, each changed file's new text (a file the parent had keeps its mode; a
new one is a plain file), each deleted file gone. Its author, committer and date are fixed
(``worktree.COMMITTER``, ``DATE``), so the same change on the same parent is the same
commit on a resumed run, and these commits never leave the store: what the op delivers is
the winner's files as an emission (``GitWorkspace.emission``), which materialise commits
as every attempt is committed.

**A clone** (``clone``) is a fresh folder in the system's temporary directory, never inside
the run (it is refused there), holding a repository of its own: it fetches the commits it
is made from out of the store at depth 1 (each a whole tree, its own objects, no alternates
to borrow from), so a shell sealed to the folder can run git in it, and nothing in it
points back at the store or the run (no remote, no ``FETCH_HEAD``). It is checked out,
detached, at its first commit; other commits it is given are named by refs (the seed's
``refs/team/seed``, so a build can diff its parent against it), and a crossover's second
parent is its ref ``refs/team/parent-b`` with its files under ``SIDE/parent_b/`` beside the
tree. ``SIDE`` -- also where a build's task and its parent's
test output go -- and refactory's own folder (``workspace.OWN``, where a session's home
is) are ignored by git there, so nothing in them is ever part of a change. It is removed
when its block ends, however it ends.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from refactory_dsh import worktree
from refactory_dsh.git_hooks import NO_HOOKS
from refactory_dsh.workspace import OWN

#: The refs the store keeps each candidate's commit under: ``refs/team/<id>``.
REF = "refs/team/"
#: A clone's folder beside the repository's own files, which git there ignores: a build's
#: task, its parent's test output and a crossover's second parent.
SIDE = ".refactory-team"
#: Where a crossover's second parent is, in a clone: its files, and its ref.
OTHER = f"{SIDE}/parent_b"
OTHER_REF = "refs/team/parent-b"
#: The seed's ref in a clone.
SEED_REF = "refs/team/seed"
#: A clone's folder name prefix, in the system's temporary directory.
PREFIX = "refactory-team-clone-"
#: The date every candidate commit carries: fixed, so a commit is a function of its
#: parent, its files and its message.
DATE = "946684800 +0000"


class Store:
    """The run's store of candidate commits at ``path`` (see the module docstring)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @classmethod
    def opened(cls, path: Path, source: Path) -> "Store":
        """The store at ``path``, made the first time as a bare clone of ``source`` (the run's
        target repository) sharing its objects; a store half made by a run that died is made
        again."""
        path = Path(path)
        if not (path / "HEAD").is_file():
            partial = path.with_name(path.name + ".partial")
            shutil.rmtree(partial, ignore_errors=True)
            partial.parent.mkdir(parents=True, exist_ok=True)
            worktree.git(partial.parent, *NO_HOOKS, "clone", "--bare", "--shared", "--quiet",
                         str(source), str(partial))
            worktree.git(partial, "config", "core.hooksPath", "/dev/null")
            # A clone fetches the commits it is made from by name (`clone`).
            worktree.git(partial, "config", "uploadpack.allowAnySHA1InWant", "true")
            os.rename(partial, path)
        return cls(path)

    def resolve(self, rev: str) -> str:
        """The commit ``rev`` names in the store (the run's target holds every attempt)."""
        return worktree.git(self.path, "rev-parse", "--verify", f"{rev}^{{commit}}").strip()

    def tree(self, commit: str) -> str:
        return worktree.git(self.path, "rev-parse", f"{commit}^{{tree}}").strip()

    def commit(self, parent: str, changed: Mapping[str, str | None], message: str, *,
               others: Sequence[str] = ()) -> tuple[str, str]:
        """A commit on ``parent`` whose files are the parent's with ``changed`` applied --
        each path to its new text (UTF-8), or ``None`` to delete it -- and its tree; its
        further parents are ``others`` (a crossover's second), which give it no file. A
        ``ValueError`` in git's words when git cannot make it (a path the parent holds as
        a folder, say)."""
        with tempfile.TemporaryDirectory(prefix=PREFIX) as scratch:
            work = Path(scratch) / "work"
            work.mkdir()
            env = {**os.environ, **worktree.COMMITTER, "GIT_AUTHOR_DATE": DATE,
                   "GIT_COMMITTER_DATE": DATE, "GIT_INDEX_FILE": str(Path(scratch) / "index"),
                   # An empty work tree of its own: the store is bare, and nothing here
                   # reads or writes a file of one.
                   "GIT_WORK_TREE": str(work)}
            worktree.git(self.path, "read-tree", parent, env=env)
            modes = self._modes(parent, list(changed))
            written = sorted(name for name, text in changed.items() if text is not None)
            blobs: list[str] = []
            for index, name in enumerate(written):
                (Path(scratch) / f"blob-{index}").write_bytes(str(changed[name]).encode("utf-8"))
            if written:
                blobs = worktree.git(self.path, "hash-object", "-w", "--no-filters", "--",
                                     *(str(Path(scratch) / f"blob-{index}")
                                       for index in range(len(written))), env=env).split()
            for name, blob in zip(written, blobs):
                worktree.git(self.path, "update-index", "--add", "--cacheinfo",
                             f"{modes.get(name, '100644')},{blob},{name}", env=env)
            for name in sorted(name for name, text in changed.items() if text is None):
                worktree.git(self.path, "update-index", "--force-remove", "--", name, env=env)
            tree = worktree.git(self.path, "write-tree", env=env).strip()
            further = [flag for other in others for flag in ("-p", other)]
            commit = worktree.git(self.path, "commit-tree", tree, "-p", parent, *further,
                                  "-m", message, env=env).strip()
        return commit, tree

    def _modes(self, commit: str, names: Sequence[str]) -> dict[str, str]:
        """The mode of each of ``names`` that ``commit`` holds as a file."""
        if not names:
            return {}
        listing = worktree.git(self.path, "ls-tree", "-z", commit, "--", *names)
        modes: dict[str, str] = {}
        for entry in listing.split("\0"):
            meta, _, name = entry.partition("\t")
            if name and meta.split(" ")[1:2] == ["blob"]:
                modes[name] = meta.split(" ")[0]
        return modes

    def keep(self, candidate: str, commit: str) -> None:
        """``commit`` kept as candidate ``candidate``'s (``refs/team/<id>``)."""
        worktree.git(self.path, "update-ref", REF + candidate, commit)

    def diff(self, base: str, commit: str, *, stat: bool = False) -> str:
        """How ``commit``'s files differ from ``base``'s: the diff, or its stat."""
        return worktree.git(self.path, "diff", "--no-color", "--no-ext-diff",
                            *(("--stat=100",) if stat else ()), base, commit)

    def show(self, commit: str, path: str) -> str:
        """The text of the file ``path`` in ``commit``; a ``ValueError`` in git's words when
        it holds none."""
        return worktree.git(self.path, "show", f"{commit}:{path}")

    def files(self, commit: str) -> list[str]:
        """Every file ``commit`` holds, by path."""
        return [name for name in worktree.git(self.path, "ls-tree", "-r", "--name-only", "-z",
                                              commit).split("\0") if name]


@contextmanager
def clone(store: Store, commit: str, *, outside: Path, other: str | None = None,
          refs: Mapping[str, str] | None = None, notes: Mapping[str, str] | None = None
          ) -> Iterator[Path]:
    """A fresh folder outside the run (``outside``) holding a repository of its own at
    ``commit``, fetched from ``store``, with ``other``'s files and ref beside it (a
    crossover's second parent), each of ``refs`` (ref name to commit) fetched and named, and
    ``notes`` (file name to text) under ``SIDE``; removed when the block ends, however it
    ends. An ``OSError`` when it cannot be made (git's own words)."""
    root = Path(tempfile.mkdtemp(prefix=PREFIX)).resolve()
    try:
        if root.is_relative_to(Path(outside).resolve()):
            raise OSError(f"a clone is made outside the run, and the temporary folder {root} is "
                          "inside it")
        try:
            _fill(store, root, commit, other=other, refs=dict(refs or {}))
        except ValueError as exc:
            raise OSError(str(exc)) from exc
        for name, text in (notes or {}).items():
            target = root / SIDE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _fill(store: Store, root: Path, commit: str, *, other: str | None,
          refs: dict[str, str]) -> None:
    worktree.git(root, *NO_HOOKS, "init", "--quiet")
    worktree.git(root, "config", "core.hooksPath", "/dev/null")
    # Only the repository's own ignore rules decide what a change is (`clones.clone_shared`).
    worktree.git(root, "config", "core.excludesFile", "/dev/null")
    worktree.git(root, "config", "advice.detachedHead", "false")
    wanted = list(dict.fromkeys([commit, *([other] if other else []), *refs.values()]))
    worktree.git(root, *NO_HOOKS, "fetch", "--quiet", "--no-tags", "--depth", "1",
                 str(store.path), *wanted)
    # It names the store, a path into the run: the folder holds none.
    (root / ".git" / "FETCH_HEAD").unlink(missing_ok=True)
    worktree.git(root, *NO_HOOKS, "checkout", "--quiet", "--detach", commit)
    exclude = root / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    with exclude.open("a") as stream:
        stream.write(f"\n/{OWN}/\n/{SIDE}/\n")
    for name, named in refs.items():
        worktree.git(root, "update-ref", name, named)
    if other:
        worktree.git(root, "update-ref", OTHER_REF, other)
        # Its files beside the tree, through an index of their own: the clone's own index
        # and HEAD stay the first parent's.
        env = {**os.environ, "GIT_INDEX_FILE": str(root / ".git" / "parent-b.index")}
        worktree.git(root, "read-tree", other, env=env)
        worktree.git(root, "checkout-index", "--all", "--force", f"--prefix={OTHER}/", env=env)
        (root / ".git" / "parent-b.index").unlink(missing_ok=True)
