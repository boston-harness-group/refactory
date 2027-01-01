"""The team's workspace for a design run: each candidate a commit, each build a clone.

``GitWorkspace`` is the team engine's ``seams.Workspace`` (akashgit/refactory#13) over
git (akashgit/refactory#14). It reaches no ``Run``: the design-run op (``ops.py``) gives
it the run's store of commits (``store.py``), the problem (the brief, the test command, the
seed's files), the grader's train-side output and the run's intent ledger.

- **Candidates.** A candidate is a commit in the store, named ``c<n>``: ``c0`` the seed
  (the run's last attempt, which a first emit builds on), then each new one in the order
  made, which is task order, so a resumed run names every candidate as it did
  (``state_dict`` journals each id's commit and tree, and how many were made).
- **What a stage is shown** (the requests are ``requests.py``'s): the problem, the
  candidate's change from the seed (its stat and diff, from the store), its train evidence
  (the grader's records and the test command's output) and the board's view. Every
  request -- a stage's and a build's -- carries the run's intent ledger as it is when the
  request is made (``steering.prompt_with_ledger``, ``tools=False``: neither a text call nor
  a sealed session can open the ledger file).
- **A build** (``build``, on the coordinator) is its request and a plan naming the commits
  its clone is made from: its first parent's, the seed's and, for a crossover, the second
  parent's -- immutable objects in the store, so the plan is all an agent reads -- and the
  notes its clone shows beside the tree (its task, and its first parent's whole test
  output). On the agent: ``opened`` makes the clone outside the run (``store.clone``),
  with the approved new tests laid over it (``ApprovedTests.overlay``), so the builder can
  run what the grader runs; ``session`` seals the session to it (``seal.runner_command``
  for the clone, its one tool the shell, ``clone`` so its shell cannot set the working
  tree aside), with its HOME and TMPDIR in the clone's ``.refactory/``, so the temporary
  folders, caches and dotfiles its tools leave there are never read back
  (``team/sealed_shell.py``); ``read_back`` takes what it left as the clone's change from
  its parent, exactly as a single-agent emit collects a clone
  (``workspace.derive_emission``), once every process the session left in its seal is
  ended and the clone is moved off the path its seal may write, as core collects a sealed
  step's folder (``_sealed_off``): each
  changed text file's whole new text (with the emission's normal ends of lines), each
  deleted file, and every refusal it names (a binary file, a symbolic link, a mode change,
  a line an emission would read as a header) -- refused, never repaired, and a clone git
  cannot read is refused too. Git reads the clone through the state the op copied before
  the session: ``opened`` copies the clone's git dir to a folder of the op's outside it
  (``Place.git``), and ``read_back`` puts a copy of it back as the clone's git dir, a
  folder, before it reads the files, so nothing the session wrote in its own git dir is
  read (its commits, its index, or a stash, whose work is then not in the folder and not
  read back); ``derive_emission`` runs git there as core runs it on every clone after a
  session (``clone_git``, #1090). The work it leaves only in git, which is not carried, is
  named (``Left.dropped``, which the engine puts on the board and the op counts in its
  summary): each file in a stash it left (``_stashed``), and each file it added to git
  though the repository's ignore rules leave it out (``_ignored_added``) -- read from its
  git dir, moved aside first, as data only, through the op's, with core's overrides and
  environment (``clone_git.OVERRIDES``, ``clone_git.isolated``). The first read-back of a
  place records what it named (``DROPPED``, beside ``Place.git``), and a later read-back of
  the same place -- whose clone's git dir is then the op's copy, not the session's -- names
  the same from that record, never the copy as the session's. What it changed of the
  grader's test files and the test runner's configuration
  (``Problem.tests``, ``approved_tests.py``) is set aside, named as ignored but for the
  approved new tests ``opened`` laid there and the session left as they were: every
  candidate holds the seed's tests.
- **A new candidate** (``make``, on the coordinator) is a commit on its first parent's
  (a crossover's second is the commit's second parent, so the store's history holds both) with
  exactly those files (``Store.commit``), so what is graded is what the emission would
  carry; refused when it changes nothing of the parent or makes the files of a candidate
  kept already. ``keep`` names it in the journal; its ref is the store's from ``make``, so
  the grader can clone it.
- **The emission** (``emission``): the winner's change from the seed in the single-agent
  emit's own format -- ``derive_emission`` of a clone at the winner with the approved new
  tests laid over it, against the seed, so it carries those tests -- which materialise
  applies as it applies a builder's. ``start`` takes the seed's own emission the same way
  before any build, so an approved new test no emission could carry -- refused by the
  emission's rules (a path with whitespace, ``=`` or a quote in it, ...), or left out of
  it (under ``node_modules``, ``.venv``, ``.refactory`` or another folder an emission never
  carries, or ignored by the repository's ``.gitignore``) -- stops the op before any model
  is asked, never after every build has run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from refactory_dsh import clone_git, seal_reaper, worktree
from refactory_dsh.create_ops import parse_emission
from refactory_dsh.seal import SEALED_TOOLS
from refactory_dsh.steering import Ledger, prompt_with_ledger
from refactory_dsh.workspace import derive_emission

from refactory_packages.team import sealed_shell
from refactory_packages.team.seams import Build, Left, Parent
from refactory_packages.team_design import requests
from refactory_packages.team_design.approved_tests import Unplaced
from refactory_packages.team_design.requests import Problem, Shown
from refactory_packages.team_design.store import PREFIX, SEED_REF, Store, clone

#: The seed's id.
SEED = "c0"
#: Where, in the op's folder beside its copy of a clone's git dir, the session's own git
#: dir is moved to be read; what the first read-back found there that it does not carry
#: (``read_back``); and the most of one of its files read.
LEFT = "left"
DROPPED = "dropped.json"
STASH_BYTES = 1 << 20
#: What a build's clone is renamed to while it is read back (``_sealed_off``): its own
#: name with this after it, beside it, off the one path its session's seal may write.
READING = ".reading"


@dataclass(frozen=True)
class Candidate:
    """A candidate: its ``id``, its commit (``sha``) and its ``tree``."""

    id: str
    sha: str
    tree: str


@dataclass(frozen=True)
class Plan:
    """What a build's clone is made from: its first parent's commit (``base``), the seed's,
    a crossover's second parent's (``other``), and the ``notes`` beside the tree."""

    base: str
    seed: str
    other: str | None
    notes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Place:
    """A build's clone: its ``path``, the commit it was made at (``base``) and the op's
    copy of its git dir, made before the session (``git``)."""

    path: Path
    base: str
    git: Path


class GitWorkspace:
    """Where a design run's candidates live: commits in ``store`` (see the module
    docstring), for the brief and test command of ``problem``, the grader's test output
    (``output_of``) shown with them, every request carrying ``ledger``, every clone made
    outside the run (``outside``)."""

    system = requests.SYSTEM
    build_system = requests.BUILD_SYSTEM
    unchanged = ("the session left the clone's files as they were (but for the test files "
                 "and the test runner's configuration, whose changes are set aside), so the "
                 "build made nothing")

    def __init__(self, store: Store, problem: Problem, *, outside: Path,
                 output_of: Callable[[str], str], ledger: Ledger | None = None) -> None:
        self.store = store
        self.problem = problem
        self.outside = Path(outside)
        self.output_of = output_of
        self.ledger = ledger
        #: Each kept candidate's commit and tree, by id; and candidates made so far.
        self.commits: dict[str, str] = {}
        self.trees: dict[str, str] = {}
        self.made = 0
        #: Candidates made and not kept yet (being graded): each one's commit.
        self._pending: dict[str, str] = {}
        self._shown: dict[str, Shown] = {}

    # ── candidates ────────────────────────────────────────────────────────

    def start(self, commit: str) -> Candidate:
        """The seed, ``c0``: ``commit`` (the run's last attempt), kept; a ``ValueError``
        when an emission could not carry every approved new test (see the module
        docstring)."""
        seed = Candidate(SEED, commit, self.store.tree(commit))
        self.store.keep(SEED, commit)
        self.keep(seed)
        self._carried()
        return seed

    def _carried(self) -> None:
        """Refuse approved new tests the seed's own emission -- the seed with them laid
        over it, against the seed -- does not carry: refused by its rules, or left out
        of it though they change the seed's files."""
        added = self.problem.tests.added
        if not added:
            return
        with clone(self.store, self.seed, outside=self.outside,
                   refs={SEED_REF: self.seed}) as path:
            held = {name for name, text in added.items()
                    if (path / name).is_file() and not (path / name).is_symlink()
                    and _same((path / name).read_text(errors="replace"), text)}
            try:
                self.problem.tests.overlay(path)
            except Unplaced as exc:
                raise ValueError(f"team_build: the approved new tests cannot be laid over the "
                                 f"seed, so the team does not start: {exc}") from exc
            emission, refused, _ = derive_emission(path, self.seed)
        files, _ = parse_emission(emission)
        problems = [*refused, *(
            f"{name} is left out of every emission (under a folder an emission never "
            "carries, such as node_modules, .venv or .refactory, or ignored by the "
            "repository's .gitignore)" for name in added if name not in files and name not in held)]
        if problems:
            raise ValueError("team_build: the winner's change could not carry every approved new "
                             f"test, so the team does not start: {'; '.join(problems)}")

    @property
    def seed(self) -> str:
        return self.commits[SEED]

    def _commit(self, candidate: str) -> str:
        found = self.commits.get(candidate) or self._pending.get(candidate)
        if found is None:
            raise ValueError(f"team_build: the board names candidate {candidate}, which the "
                             "store does not keep")
        return found

    def show(self, candidate: str) -> Shown:
        """``candidate`` as a request shows it: its change from the seed (immutable, so
        read once)."""
        if candidate not in self._shown:
            commit = self._commit(candidate)
            self._shown[candidate] = (
                Shown(candidate, True) if candidate == SEED else
                Shown(candidate, False, stat=self.store.diff(self.seed, commit, stat=True),
                      diff=self.store.diff(self.seed, commit)))
        return self._shown[candidate]

    def change(self, candidate: str) -> str:
        """``candidate``'s change from the seed as a diff (empty for the seed): what the
        judge compares."""
        return self.show(candidate).diff

    # ── what a stage is shown, on the coordinator ─────────────────────────

    def _steered(self, request: str) -> str:
        """``request`` with the intent ledger as it is now (``prompt_with_ledger``); a run
        with no ledger, as it is."""
        if self.ledger is None:
            return request
        return prompt_with_ledger(request, self.ledger, tools=False)

    def research_request(self, candidate: str, records: Sequence[Mapping[str, Any]],
                         board: str, *, framing: str) -> str:
        return self._steered(requests.research_request(
            self.problem, self.show(candidate), _score(records), records,
            self.output_of(candidate), board, framing=framing))

    def strategize_request(self, candidate: str, board: str, *, framing: str) -> str:
        return self._steered(requests.strategize_request(self.problem, self.show(candidate),
                                                         board, framing=framing))

    def review_request(self, candidate: str, board: str, *, framing: str) -> str:
        return self._steered(requests.review_request(self.problem, self.show(candidate), board,
                                                     framing=framing))

    def frame_request(self, seed: str, records: Sequence[Mapping[str, Any]],
                      islands: int) -> str:
        return self._steered(requests.frame_request(self.problem, self.show(seed),
                                                    _score(records), records,
                                                    self.output_of(seed), islands))

    def assess_request(self, seed: str, records: Sequence[Mapping[str, Any]]) -> str:
        return self._steered(requests.assess_request(self.problem, self.show(seed),
                                                     _score(records), records,
                                                     self.output_of(seed)))

    # ── a build ───────────────────────────────────────────────────────────

    def build(self, mode: str, parents: Sequence[Parent], board: str, *, best: Any,
              strategy: str | None, framing: str) -> Build:
        """The build's request and its clone's plan: the commits it is made from and the
        notes beside the tree, its task and its first parent's whole test output."""
        outputs = [self.output_of(parent.id) for parent in parents]
        request = self._steered(requests.build_request(
            mode, self.problem, parents, [self.show(parent.id) for parent in parents], outputs,
            board, best=best, strategy=strategy, framing=framing))
        other = self._commit(parents[1].id) if mode == "crossover" else None
        return Build(request, Plan(self._commit(parents[0].id), self.seed, other,
                                   {requests.TASK_FILE: request,
                                    requests.OUTPUT_FILE: outputs[0]}))

    @contextmanager
    def opened(self, plan: Plan) -> Iterator[Place]:
        """On an agent: the build's clone outside the run, from ``plan`` only, with the
        approved new tests laid over it, and the op's copy of its git dir in a folder of its
        own beside it; both removed when the block ends."""
        with clone(self.store, plan.base, outside=self.outside, other=plan.other,
                   refs={SEED_REF: plan.seed}, notes=plan.notes) as path:
            self.problem.tests.overlay(path)
            own = Path(tempfile.mkdtemp(prefix=f"{PREFIX}git-")).resolve()
            try:
                shutil.copytree(path / ".git", own / "git", symlinks=True)
                yield Place(path, plan.base, own / "git")
            finally:
                shutil.rmtree(own, ignore_errors=True)

    def session(self, place: Place) -> Mapping[str, Any]:
        """The session's keywords: the clone its working directory, confined to it, its one
        tool the shell, each command under ``seal.runner_command`` for the clone with its
        HOME and TMPDIR in the clone's ``.refactory/``, which no read-back carries
        (``sealed_shell.runner``), and the clone's working tree its answer (``clone``)."""
        runner = sealed_shell.runner(place.path)
        return {"cwd": place.path, "confine": True, "clone": True,
                "seal": {"tools": list(SEALED_TOOLS), "runner": list(runner)}}

    def read_back(self, place: Place) -> Left:
        """On an agent: the clone's change from its parent, as a single-agent emit collects
        it (see the module docstring)."""
        try:
            with _sealed_off(place.path) as clone:
                dropped = _set_aside(place, clone)
                emission, refused, approximate = derive_emission(clone, place.base)
                files, deletes = parse_emission(emission)
        except (OSError, ValueError) as exc:
            return Left(changed={}, refusals=[f"the clone could not be read back: {exc}"])
        changed: dict[str, str | None] = {**files, **dict.fromkeys(deletes)}
        aside = sorted(name for name in changed if name in self.problem.tests)
        placed = self.problem.tests.added
        named = [name for name in aside if not _same(changed[name], placed.get(name))]
        for name in aside:
            del changed[name]
        # Only a file the candidate carries can stand where an approved test goes.
        refused = [*refused, *(
            f"{why}: the grader lays the approved new tests over every candidate, and could "
            "not over this one" for why in self.problem.tests.in_the_way(
                sorted(name for name, text in changed.items() if text is not None)))]
        receipt = [{"file": name, "deleted": True} if text is None else
                   {"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                    **({"normalised": True} if name in approximate else {})}
                   for name, text in sorted(changed.items())
                   for data in ((text or "").encode("utf-8"),)]
        return Left(changed=changed, refusals=list(refused), receipt=receipt,
                    ignored=[f"{name} (a test file or the test runner's configuration: the "
                             "grader runs the seed's and the approved new tests)"
                             for name in named], dropped=dropped)

    def make(self, left: Left, parents: Sequence[str], rationale: str
             ) -> Candidate | list[str]:
        """On the coordinator: the commit on the first of ``parents``' with exactly the files
        ``left`` changed -- the next candidate -- or why it is refused. A crossover's second
        parent is the commit's second parent, so the store's history holds both."""
        parent, *others = parents
        base = self._commit(parent)
        number = self.made + 1
        message = f"team: candidate c{number}\n\n{rationale}".strip()
        try:
            commit, tree = self.store.commit(base, left.changed, message,
                                             others=[self._commit(other) for other in others])
        except ValueError as exc:
            return [f"git could not make the candidate's commit: {exc}"]
        if tree == self.trees.get(parent):
            return [f"the change leaves the files of candidate {parent} as they were"]
        same = next((cid for cid, kept in self.trees.items() if kept == tree), None)
        if same is not None:
            return [f"the change makes exactly the files of candidate {same}, which the team "
                    "has graded already"]
        self.made = number
        candidate = Candidate(f"c{number}", commit, tree)
        self.store.keep(candidate.id, commit)
        self._pending[candidate.id] = commit
        return candidate

    def keep(self, candidate: Candidate) -> None:
        self._pending.pop(candidate.id, None)
        self.commits[candidate.id] = candidate.sha
        self.trees[candidate.id] = candidate.tree

    # ── the emission ──────────────────────────────────────────────────────

    def emission(self, candidate: str) -> str:
        """``candidate``'s change from the seed, with the approved new tests, in the
        single-agent emit's format (``derive_emission`` of a clone at it with those tests
        laid over it, against the seed); a ``ValueError`` naming what it could not carry,
        never a part of it."""
        with clone(self.store, self._commit(candidate), outside=self.outside,
                   refs={SEED_REF: self.seed}) as path:
            self.problem.tests.overlay(path)
            emission, refused, _ = derive_emission(path, self.seed)
        if refused:
            raise ValueError(f"team_build: candidate {candidate}'s change cannot be carried as "
                             f"an emission: {'; '.join(refused)}")
        return emission

    # ── the journal ───────────────────────────────────────────────────────

    def state_dict(self) -> dict[str, Any]:
        return {"commits": dict(self.commits), "trees": dict(self.trees), "made": self.made}

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        commits, trees = data.get("commits"), data.get("trees")
        if (not isinstance(commits, dict) or not isinstance(trees, dict) or SEED not in commits
                or set(commits) != set(trees)):
            raise ValueError(f"team_build: the workspace's state holds no seed and a tree for "
                             f"each commit: {data!r}"[:500])
        self.commits = {str(k): str(v) for k, v in commits.items()}
        self.trees = {str(k): str(v) for k, v in trees.items()}
        self.made = int(data.get("made", 0))
        self._pending = {}
        self._shown = {}


def _set_aside(place: Place, clone: Path) -> list[str]:
    """``place``'s clone, at ``clone`` while it is read (``_sealed_off``), read through a
    fresh copy of the op's git dir (``_restore``), and what the session left only in git
    that the read-back does not carry (``_dropped``): on the first read-back of the place,
    read from the session's git dir, moved aside, and recorded (``DROPPED``); on a later
    one, whose clone's git dir is the op's copy the first put there, from that record."""
    record = place.git.parent / DROPPED
    if record.is_file():
        _restore(clone, place.git, None)
        found = json.loads(record.read_text())
        if not isinstance(found, list) or not all(isinstance(name, str) for name in found):
            raise ValueError(f"{DROPPED} holds no list of names: {found!r}"[:300])
        return found
    left = place.git.parent / LEFT
    _restore(clone, place.git, left)
    dropped = _dropped(clone, left)
    record.write_text(json.dumps(dropped))
    return dropped


@contextmanager
def _sealed_off(clone: Path) -> Iterator[Path]:
    """``clone``, the folder a build session's commands were sealed to, ready to be read:
    every process still sealed in it ended (``seal_reaper.reap``: a runner killed outright,
    by a timeout, cannot end what it started), then the folder renamed off the one path its
    seal may write, as core collects a sealed step's folder (``workspace.collect``), so
    nothing sealed changes it, or swaps a link in, while it is read; renamed back after, so
    the place is whole for whoever removes it, or reads it again."""
    sealed = os.path.realpath(clone)
    seal_reaper.reap(sealed)
    off = sealed + READING
    os.rename(sealed, off)
    try:
        yield Path(off)
    finally:
        try:
            os.rename(off, sealed)
        except OSError:
            shutil.rmtree(off, ignore_errors=True)
            raise


def _restore(clone: Path, git: Path, left: Path | None) -> None:
    """``clone``'s git dir, whatever is there, replaced by a copy of ``git`` (the op's, made
    before the session): a folder, as core reads a clone (``clone_git.held``), so git in the
    clone reads that state alone; the session's own git dir, when it is a folder, moved to
    ``left`` (the op's), to be read as data, or removed without one. A copy, so ``git`` stays
    as it was made for a later read-back of the same place."""
    own = clone / ".git"
    if own.is_dir() and not own.is_symlink():
        if left is None:
            shutil.rmtree(own)
        else:
            shutil.rmtree(left, ignore_errors=True)
            shutil.move(str(own), str(left))
    elif own.exists() or own.is_symlink():
        own.unlink()
    shutil.copytree(git, own, symlinks=True)


def _dropped(clone: Path, left: Path) -> list[str]:
    """What the session left in its git dir (moved to ``left``) that the read-back does not
    carry, each file named with why: in a stash, or added though git ignores it."""
    found = {name: "in a git stash the session left, not in the folder"
             for name in _stashed(clone, left)}
    for name in _ignored_added(clone, left):
        found.setdefault(name, "added to git, though the repository's ignore rules leave it "
                               "out of a change")
    return [f"{name} ({why})" for name, why in sorted(found.items())]


def _stashed(clone: Path, left: Path) -> list[str]:
    """The files of each stash entry in ``left`` (the session's git dir), read through the
    op's git dir in ``clone`` with ``left``'s objects borrowed; a stash whose files cannot
    be listed is named by its entries."""
    entries = _stash_entries(left)
    if not entries:
        return []
    objects = _plain(left, "objects")
    env = {"GIT_ALTERNATE_OBJECT_DIRECTORIES": str(objects)} if objects else {}
    names: set[str] = set()
    try:
        for sha in entries:
            names.update(_lines(_git(clone, "diff-tree", "-r", "-z", "--name-only",
                                     "--no-commit-id", f"{sha}^1", sha, env=env)))
            if _has(clone, f"{sha}^3", env):
                names.update(_lines(_git(clone, "ls-tree", "-r", "-z", "--name-only",
                                         f"{sha}^3", env=env)))
    except ValueError:
        count = len(entries)
        return [f"{count} stash entr{'y' if count == 1 else 'ies'} (whose files could not be "
                "listed)"]
    return sorted(names)


def _stash_entries(left: Path) -> list[str]:
    """The commits of the stash entries the session's git dir ``left`` names: its stash
    log's, or its stash ref's alone; none for a part of it that is a link."""
    sha = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
    log = _plain(left, "logs", "refs", "stash")
    if log is not None:
        found = [fields[1] for fields in (line.split() for line in _read(log).splitlines())
                 if len(fields) > 1 and sha.match(fields[1])]
        if found:
            return list(dict.fromkeys(found))
    ref = _plain(left, "refs", "stash")
    if ref is not None and sha.match(_read(ref).strip()):
        return [_read(ref).strip()]
    packed = _plain(left, "packed-refs")
    for line in _read(packed).splitlines() if packed is not None else ():
        fields = line.split()
        if len(fields) == 2 and fields[1] == "refs/stash" and sha.match(fields[0]):
            return [fields[0]]
    return []


def _ignored_added(clone: Path, left: Path) -> list[str]:
    """The files the session's index (in ``left``) holds that the repository's ignore rules
    leave out, and the op's index does not hold so -- each still in the folder: read with
    the op's git dir in ``clone``, the session's index as data only."""
    index = _plain(left, "index")
    if index is None:
        return []
    command = ("ls-files", "-z", "--cached", "--ignored", "--exclude-standard")
    try:
        theirs = set(_lines(_git(clone, *command, env={"GIT_INDEX_FILE": str(index)})))
        ours = set(_lines(_git(clone, *command)))
    except ValueError:
        return []
    return sorted(name for name in theirs - ours
                  if (clone / name).is_file() and not (clone / name).is_symlink())


def _plain(root: Path, *parts: str) -> Path | None:
    """``root``/``parts`` when it and every folder on its way are what they seem, none a
    link; ``None`` otherwise, or when it is not there."""
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink() or not path.exists():
            return None
    return path


def _read(path: Path) -> str:
    """``path``'s text, its first ``STASH_BYTES``."""
    with path.open("rb") as stream:
        return stream.read(STASH_BYTES).decode("utf-8", "replace")


def _has(clone: Path, rev: str, env: Mapping[str, str]) -> bool:
    try:
        _git(clone, "rev-parse", "--verify", "--quiet", rev, env=env)
    except ValueError:
        return False
    return True


def _git(clone: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    """What ``git *args`` prints in ``clone``, whose git dir is the op's copy, with ``env``
    (the session's index, or its objects borrowed) over this process's: given core's
    overrides and run in its isolated environment (``clone_git.OVERRIDES``,
    ``clone_git.isolated``). Not ``clone_git.git``, which drops borrowed objects. No read
    here compares a file's content, so no line-ending or LFS setting is carried."""
    return worktree.git(clone, *clone_git.OVERRIDES, *args,
                        env=clone_git.isolated({**os.environ, **(env or {})}))


def _lines(output: str) -> list[str]:
    return [name for name in output.split("\0") if name]


def _same(left: str | None, placed: str | None) -> bool:
    """Whether a file a session left (``None``: deleted) is the approved new test the op
    laid there (``placed``), as an emission writes it (its ends of lines normal)."""
    if left is None or placed is None:
        return False
    return left.replace("\r\n", "\n").rstrip("\n") == placed.replace("\r\n", "\n").rstrip("\n")


def _score(records: Sequence[Mapping[str, Any]]) -> Any:
    """A candidate's train score, as its records' command summary holds it (the first)."""
    return records[0].get("score") if records else None
