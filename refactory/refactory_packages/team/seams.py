"""The team engine's two seams: where its candidates live, and how they are graded.

The engine (``engine.py``: the scheduler, the boards, the stages) names a candidate by its
id only, and reaches one through two objects it is given (akashgit/refactory#13):

- a ``Workspace``, where candidates live: what a stage is shown of one (each request's
  text), how a build gets a place to work from its parents, what the build session left
  there, how that becomes a new candidate, and keeping it;
- a ``Grader``, how candidates get scores: the **selection side** -- each graded
  candidate's score, the current and the best -- which the engine chooses by (the
  elites, the review targets, a build's reward) and never shows a model; and the **train
  side** -- a candidate's train score and train records -- which is all a request and the
  board's renderings show (V17).

Two pairs implement them:

- **Mode state** (``mode_state.py``, this pack): a candidate is a mode state the run
  holds. A build's place is a folder of knob files outside the run (``workdir.py``), the
  files it changed are a ``set_knob`` proposal ``Run.attempt`` validates, and the grader is
  ``Run.evaluate_many`` on train and val with ``ValidationGate``. ``TeamLoop`` (``loop.py``)
  drives the engine over them as an outer-loop strategy.
- **A git clone** (akashgit/refactory#14, in the product pack ``team_design``, since it
  imports product modules: ``clones``, ``build_loop``, ``repo_change``): a candidate is a
  commit in a clone, a build works in a clone at its first parent's commit and its result
  is a new commit, and the grader runs the run's test command in the sealed sandbox,
  optionally followed by the pairwise judge (#10). A design-run op drives the engine over
  them, with no ``OuterLoop`` and no ``Run``: the shared budget ledger, a run folder and a
  model client.

**What the engine relies on**, which every implementation keeps:

- **Ids.** A candidate's id is a text that names it for good: the board, the tickets and
  the strategy state hold ids, and a resumed run hands them back, so ``Workspace`` and
  ``Grader`` must find every id they gave or took after a resume.
- **Threads.** The engine calls every method on its own thread (the coordinator), except
  ``Workspace.opened``, ``Workspace.session`` and ``Workspace.read_back``, which run on an
  agent's thread, several at once, with only the plan ``Workspace.build`` made: they read
  no run, board, grader or ledger, so nothing grader-derived reaches a build session.
- **Train only.** A request, the build's place and the board's views show train evidence
  only (``Grader.train_score``, ``Grader.records``); ``Grader.scores`` is never rendered.
- **Refuse, never repair.** ``Workspace.read_back`` and ``Workspace.make`` say why a build
  cannot be a candidate; the engine puts the reasons on the board as a refusal note for
  later builds, and a refused build costs no grading.

This module has one job: those two contracts and the small values that cross them. It
imports nothing of the run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ContextManager, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class Parent:
    """A build's parent as its request shows it: its ``id``, its train ``score`` and its
    train ``records`` (``Grader.train_score``, ``Grader.records``)."""

    id: str
    score: Any
    records: Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class Build:
    """A build ``Workspace.build`` made on the coordinator: its ``request`` (the build
    session's prompt) and its ``plan``, everything its place is made from on an agent
    (``Workspace.opened``), read from where the parents live when the task was chosen."""

    request: str
    plan: Any


@dataclass(frozen=True)
class Left:
    """What a build session left in its place, read back on its agent
    (``Workspace.read_back``): ``changed``, each thing it changed by name (empty: it built
    nothing), with what ``Workspace.make`` needs of it; ``refusals``, why it cannot be a
    candidate (none when it can); ``ignored``, what else it wrote, named; ``receipt``,
    each change as the build's decision records it; and ``dropped``, work it left that the
    read-back does not carry, named with why, which the engine puts on the board so a
    person can see it."""

    changed: Mapping[str, Any]
    refusals: Sequence[str] = ()
    ignored: Sequence[str] = ()
    receipt: Sequence[Mapping[str, Any]] = ()
    dropped: Sequence[str] = ()


@dataclass(frozen=True)
class Graded:
    """What grading a candidate found: its ``train`` score (shown), its selection-side
    ``score`` (never shown), and, for a child ``Grader.judge`` decided on, the
    ``incumbent``'s score it had to beat, whether it was ``accepted`` and whether it
    became the ``best``."""

    train: Any
    score: float
    incumbent: float | None = None
    accepted: bool = False
    best: bool = False


class Refused(Exception):
    """The grader refused to grade a build (``Grader.judge``): the search ends on it, and
    the build is not counted."""


class Unfit(Exception):
    """The grader refused one build, not the search (``Grader.judge``): its candidate is
    never graded; the build is refused with this reason, a refusal note on the board as for
    a candidate the workspace refused, and the search goes on."""


class Workspace(Protocol):
    """Where the team's candidates live (see the module docstring)."""

    #: The system prompt of the research, strategize, review, frame and assess calls.
    system: str
    #: The system prompt of a build session.
    build_system: str
    #: What a build's decision says when its session changed nothing (``build_unchanged``).
    unchanged: str

    # ── what a stage is shown, on the coordinator ─────────────────────────

    def research_request(self, candidate: str, records: Sequence[Mapping[str, Any]],
                         board: str, *, framing: str) -> str:
        """A research call's prompt: what the team can change of ``candidate``, its train
        ``records``, ``board`` (``Board.research_view``) and the island's ``framing``
        (``problem.framing_lines``; empty on a flat team). The reply the engine reads is
        ``stages.read_research``'s, so the prompt asks for that JSON."""
        ...

    def strategize_request(self, candidate: str, board: str, *, framing: str) -> str:
        """A strategize call's prompt, from ``candidate`` and ``board``
        (``Board.strategize_view``); its reply is ``stages.read_strategy``'s."""
        ...

    def review_request(self, candidate: str, board: str, *, framing: str) -> str:
        """A review call's prompt for ``candidate``, with ``board`` (``Board.review_view``,
        which already holds its train feedback); its reply is ``stages.read_review``'s."""
        ...

    def frame_request(self, seed: str, records: Sequence[Mapping[str, Any]],
                      islands: int) -> str:
        """The frame call's prompt (the islands layout): ``islands`` angles of attack, from
        the seed and its train ``records``; its reply is ``stages.read_frame``'s."""
        ...

    def assess_request(self, seed: str, records: Sequence[Mapping[str, Any]]) -> str:
        """The assess call's prompt (the adaptive policy): each stage's need rated, from the
        seed and its train ``records``; its reply is ``stages.read_assess``'s."""
        ...

    # ── a build ───────────────────────────────────────────────────────────

    def build(self, mode: str, parents: Sequence[Parent], board: str, *, best: Any,
              strategy: str | None, framing: str) -> Build:
        """On the coordinator, when the build is chosen (and again, the same, when a
        resumed run makes it again): its request and its plan. ``mode`` is the bandit's
        (``fresh``, ``refine``, ``crossover``), ``parents`` one or two (a crossover's
        second is shown beside the first), ``board`` the board's build view, ``best`` the
        board's best train score, ``strategy`` the strategy a fresh build follows and
        ``framing`` the island's angle. The plan holds everything the place is made from,
        read now (the parents' contents, the request and train records the place shows),
        so making the place reads nothing but it."""
        ...

    def opened(self, plan: Any) -> ContextManager[Any]:
        """On an agent: the build's place, made from ``plan`` and removed when the block
        ends, however it ends. ``OSError`` or ``UnicodeError`` when it cannot be made or
        read is a failed build. A git workspace (#14) makes a clone at the first parent's
        commit (its second parent's tree beside it for a crossover), outside the run."""
        ...

    def session(self, place: Any) -> Mapping[str, Any]:
        """On an agent: the build session's keywords for its client's ``complete`` (as
        ``strategy_trace.ask`` passes them), which confine it to ``place``: today ``cwd``,
        ``confine`` and ``seal`` (``sealed_shell.runner`` for the place: the seal's runner,
        with HOME and TMPDIR in the place's ``.refactory/``; ``SEALED_TOOLS``); a git
        workspace adds ``clone``. ``ValueError`` or ``seal.SealError`` when it cannot
        be confined is a failed build: a session never runs unsealed. Whoever drives the
        engine refuses, before anything is spent, a run whose machine or route cannot seal
        one (``workspace.sealed_steps``), as ``TeamLoop`` does."""
        ...

    def read_back(self, place: Any) -> Left:
        """On an agent, after the session, before the place is removed: what it left
        (``Left``), read as it is and never repaired. A git workspace commits the clone's
        changes here, or carries them in ``Left.changed`` for ``make``."""
        ...

    def make(self, left: Left, parents: Sequence[str], rationale: str) -> Any:
        """On the coordinator: the new candidate from ``left`` (which changed something and
        has no refusals), built on the first of the build's ``parents`` (the others, a
        crossover's second, are its further parents), with the session's ``rationale``
        -- an object with its ``id``, which this workspace's grader takes -- or a list of
        why it is refused (nothing is spent on it). Nothing is graded or kept yet."""
        ...

    def keep(self, candidate: Any) -> None:
        """On the coordinator, after its grading, accepted or not: ``candidate`` (from
        ``make``) stays where candidates live, so the board can name it and a resumed run
        finds it by id."""
        ...


class Grader(Protocol):
    """How the team's candidates get scores (see the module docstring)."""

    def start(self, seed: Any) -> Graded:
        """Grade the seed (an object with its ``id``): it becomes the current and the best
        candidate."""
        ...

    def judge(self, child: Any) -> Graded:
        """Grade a child ``Workspace.make`` returned and decide on it: accepted only on a
        strictly higher selection score than the current candidate's (it then becomes
        current, and best when above the best). ``Refused`` when it cannot be graded (the
        search ends on it); ``Unfit`` when this build is not fit to grade (the build is
        refused, and the search goes on); a spent budget's own stop (``BudgetStopped``,
        ``BudgetExhausted``) goes on as it is, and ends the search at once."""
        ...

    # ── the selection side, never shown ───────────────────────────────────

    @property
    def scores(self) -> Mapping[str, float]:
        """Each graded candidate's selection score, by id: the elites, a board's best and a
        build's reward come from here."""
        ...

    @property
    def current(self) -> str | None:
        """The current candidate's id: what research and strategize show on a flat team."""
        ...

    @property
    def best_score(self) -> float:
        """The best selection score so far: a flat team's bar for a build's reward."""
        ...

    # ── the train side, shown ─────────────────────────────────────────────

    def train_score(self, candidate: str) -> Any:
        """``candidate``'s train score (``None`` before it has one): what the board's views
        and a build's request show."""
        ...

    def records(self, candidate: str) -> Sequence[Mapping[str, Any]]:
        """``candidate``'s train records, each with its ``id``, ``score`` and grader's text
        (``fail_reason`` or ``error_text``), as ``problem.result_lines`` and ``item_traces``
        render them: train only, never a held-out item."""
        ...
