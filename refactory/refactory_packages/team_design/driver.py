"""The team engine as a design-run op drives it: its room, its time, a person's steering
and its journal.

``TeamDriver`` is an ``Engine`` (``team/engine.py``, akashgit/refactory#13) over the git
workspace and the test-command grader, driven by the ``team_build`` op (``ops.py``,
akashgit/refactory#14) with no ``OuterLoop`` and no ``Run``. It implements the hooks that
are a driver's:

- **Room** (``_room``, ``_spent``). A task starts only while the team's build cap
  (``cap``: children graded, beside every build in flight) and its time have room for one
  more build: what a build session starting now would be given (``_build_wall``: the time
  left -- ``Envelope.left``, the op's own envelope, under the op's timeout, within the run's
  shared time budget -- less a grading for each agent's build, the longest grading so far
  plus ``GRADE_SLACK_S`` each, and ``FINISH_S`` for the op's end) must be ``MIN_BUILD_S``
  at least. Every agent may be building at once, so that wall is what any build of them
  gets; a grading is bounded by the grader's wall (``team_grade_s``) or what is left
  (``grade_timeout``). The model calls themselves are charged to the run's shared
  ledger by the model client the op binds to it, and a spent budget's stop ends the search
  at once, as the engine says.
- **Steering** (``_control``). At each task boundary -- before choosing, and after each
  task applied -- what was added to the run's intent ledger since the team started (or since
  the last boundary) goes on every board as a ``steering`` note, the person's (author
  ``person``) or the CEO's (``ceo``), which every stage's board view shows first; every
  request carries the whole ledger anyway (``GitWorkspace``). It never stops the search: a
  person stops a run through the runtime.
- **The journal** (``_save``). The engine's state (``engine_state.state_dict``), the
  workspace's and the grader's, the ledger entries seen, the spent budget's stop that
  ended the search (if one did), and the ``key`` the state is for -- the seed, the brief,
  the test command, the rubric and the test paths -- in the op's own state file, written
  whole after the seed and every task applied. ``run`` resumes from it: a search that
  ended on a spent budget ends the op on that stop again. A state file that cannot be
  read, is another version's, or does not load back is never trusted: the op sets it
  aside and starts a fresh team (``saved``, ``unusable``). A fresh team puts on its boards
  every steering entry recorded since the approval it builds under (``begin``), so what
  a person said to a team whose work was set aside reaches the next.
- **The stop and the log** (``_halt``, ``_log``): kept, and said on the op's output.
- **Idle builds** (``PROGRESS``). A build graded but not accepted makes no progress here:
  a grader whose seed already passes can only see builds tie, so ``IDLE_BUILDS`` builds in
  a row the grader does not accept end the search, as builds that make no candidate do.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from refactory_dsh.budgets import BudgetExhausted
from refactory_dsh.outerloop import BudgetStopped
from refactory_dsh.steering import BOOKKEEPING_KINDS, Ledger
from refactory_dsh.workspace import sealed_steps

from refactory_packages.team import engine_state
from refactory_packages.team.engine import Engine, Shape

#: The least a build session is given (seconds): with less left, no task starts.
MIN_BUILD_S = 120
#: Kept for the op's own end (seconds): the winner's clone and its emission.
FINISH_S = 120
#: Kept for each grading beyond the longest so far (seconds).
GRADE_SLACK_S = 30
#: The least a grading is given (seconds).
MIN_GRADE_S = 10
#: The version of the state file this code writes and reads.
STATE_VERSION = 1


def _gate_of(entry: Mapping[str, Any]) -> str:
    """The gate a bookkeeping entry of the ledger names (its ``gate:`` line)."""
    for line in str(entry.get("text") or "").splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() == "gate":
            return value.strip()
    return ""


class Envelope:
    """The op's time: ``seconds`` from now (``clock``), and never more than the run's shared
    ``budget`` has left (``RunBudget.remaining_s``)."""

    def __init__(self, seconds: float, budget: Any = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.seconds = float(seconds)
        self.budget = budget
        self.clock = clock
        self.deadline = clock() + self.seconds

    def left(self) -> float:
        left = self.deadline - self.clock()
        remaining = self.budget.remaining_s() if self.budget is not None else None
        return left if remaining is None else min(left, float(remaining))


class TeamDriver(Engine):
    """The team at work for a design-run op (see the module docstring): ``model`` the
    team's client, at most ``cap`` children graded, within ``envelope``, each grading under
    ``grade_s``, steered by ``ledger``, journaled into ``state`` for ``key``."""

    PROGRESS = ("accepted",)
    IDLE = "no better candidate"

    def __init__(self, *, model: Any, state: Path, envelope: Envelope, cap: int,
                 grade_s: float, ledger: Ledger | None, key: Mapping[str, Any],
                 log: Callable[[str], None] | None = None) -> None:
        self.model = model
        self.state = Path(state)
        self.envelope = envelope
        self.cap = int(cap)
        self.grade_s = float(grade_s)
        self.ledger = ledger
        self.key = dict(key)
        self._say = log or (lambda message: print(message, file=sys.stderr, flush=True))
        self.steering_seen = 0
        self.halted = ""
        #: The spent budget's stop that ended the search, as the journal keeps it.
        self.budget_stop: dict[str, Any] | None = None
        #: Where an earlier team's work was set aside when this one started afresh, and why
        #: (the op's, on its ``start`` decision).
        self.restarted: dict[str, Any] | None = None
        #: Why the state file (``saved``) could not be used, when it could not.
        self.unusable = ""
        self._grade_s = float(GRADE_SLACK_S)

    def begin(self, seed: int, shape: Shape, *, after: str = "") -> None:
        """A fresh team: the engine's state, and the ledger's entries now taken as seen
        (every request carries them already) -- but for those recorded after the last visit
        or verdict of the gate ``after`` names, the approval the team builds under: those
        were said about the build, perhaps to an earlier team whose work was set aside, and
        go on every board as steering notes at the team's first boundary (``_control``)."""
        self._fresh(seed, shape)
        self.steering_seen = self._said_before(after)
        self.halted = ""

    def _said_before(self, gate: str) -> int:
        """How many of the ledger's steering entries (``_steering``) were recorded before the
        last visit or verdict of ``gate``; all of them when it names none or the ledger has no
        such entry."""
        entries = self.ledger.entries() if self.ledger is not None else []
        cut = None
        for index, entry in enumerate(entries):
            if gate and entry.get("kind") in BOOKKEEPING_KINDS and _gate_of(entry) == gate:
                cut = index
        if cut is None:
            return len(self._steering())
        return sum(1 for entry in entries[:cut] if entry.get("kind") not in BOOKKEEPING_KINDS)

    # ── the run ───────────────────────────────────────────────────────────

    def run(self, seed: Any) -> BaseException | None:
        """The seed graded, the calls before the first task and the search, each once
        across resumes; the spent budget's stop that ended it, if one did (``None``
        otherwise, and on a run resumed after its search)."""
        stop: BaseException | None = None
        if self.searched:
            return self._stopped_again()
        try:
            if not self.started:
                self._decide("start", agents=self.shape.agents, cap=self.cap,
                             envelope_s=round(self.envelope.seconds), key=self.key,
                             **({"restarted": self.restarted} if self.restarted else {}))
                self.take_seed(seed)
                self.started = True
                self._save()
            if not self.opened:
                self.open()
            self.search()
        except (BudgetStopped, BudgetExhausted) as exc:
            stop = exc
            self.halted = self.halted or str(getattr(exc, "reason", "") or exc)
            self.budget_stop = {"kind": type(exc).__name__, "message": str(exc),
                                "reason": str(getattr(exc, "reason", "") or ""),
                                "limit": getattr(exc, "limit", None)}
        self.searched = True
        self.ending = ""
        self.stopped_by = self.halted
        self._decide("stop", reason=self.stopped_by, tasks=self.task)
        self._save()
        return stop

    def _stopped_again(self) -> BaseException | None:
        """The spent budget's stop that ended the search, made again on a run resumed after
        it (the journal keeps it), so the op ends as it did; ``None`` when none did."""
        stop = self.budget_stop
        if not stop:
            return None
        if stop.get("kind") == "BudgetExhausted":
            return BudgetExhausted(str(stop.get("message")), limit=stop.get("limit"))
        return BudgetStopped(str(stop.get("message")), reason=str(stop.get("reason") or ""))

    def can_seal(self) -> tuple[bool, str]:
        """Whether this machine and the build stage's route can seal a build session
        (``workspace.sealed_steps``), and why not: refused before anything is spent."""
        return sealed_steps(self._routed("build"))

    @property
    def failure(self) -> str:
        """Why the search failed, when the model failed every task of a run of them."""
        return self._run_error

    def decide(self, step: str, **fields: Any) -> None:
        """A decision of the op's, in the team's trace."""
        self._decide(step, **fields)

    # ── the driver's hooks ────────────────────────────────────────────────

    def _children(self) -> int:
        return max(0, len(self.grader.graded) - 1)

    def _room(self, builds: int) -> bool:
        # Read here, on the coordinator: a build's wall reads it on an agent.
        self._grade_s = self.grader.longest + GRADE_SLACK_S
        if self._children() + builds >= self.cap:
            return False
        return self._build_wall() >= MIN_BUILD_S

    def _spent(self) -> str:
        if self._children() >= self.cap:
            return f"the team's build cap: {self.cap} builds graded (team_builds)"
        return (f"the team's time: {max(0, round(self.envelope.left()))} s left of its "
                f"{round(self.envelope.seconds)} s envelope, too little for another build "
                "and its grading")

    def _build_wall(self) -> float:
        """What a build session starting now is given: the time left less a grading for
        each agent's build and the op's end."""
        return self.envelope.left() - self.shape.agents * self._grade_s - FINISH_S

    def grade_timeout(self) -> float:
        """How long the next grading may run: the grader's wall, or what is left."""
        return max(MIN_GRADE_S, min(self.grade_s, self.envelope.left() - FINISH_S))

    def _steering(self) -> list[dict[str, Any]]:
        if self.ledger is None:
            return []
        return [e for e in self.ledger.entries() if e.get("kind") not in BOOKKEEPING_KINDS]

    def _control(self) -> str | None:
        """What the ledger gained since the last boundary, as a steering note on every
        board; never a stop."""
        entries = self._steering()
        for entry in entries[self.steering_seen:]:
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            ceo = entry.get("source") == "ceo"
            who = "The CEO" if ceo else "The person"
            landed = [each.board.add_note(kind="steering", author="ceo" if ceo else "person",
                                          title=f"{who} said ({entry.get('kind')})",
                                          body=text).id
                      for each in self.islands]
            self._decide("steering", kind=entry.get("kind"), source=entry.get("source"),
                         at=entry.get("at"), landed=landed)
        self.steering_seen = max(self.steering_seen, len(entries))
        return None

    def _halt(self, reason: str) -> str:
        self.halted = reason or "stopped"
        self._log(f"team_build: the search stops: {self.halted}")
        return self.halted

    def _log(self, message: str) -> None:
        self._say(message)

    def _save(self) -> None:
        """The state file, written whole (see the module docstring)."""
        payload = {"version": STATE_VERSION, "key": self.key,
                   "engine": engine_state.state_dict(self),
                   "workspace": self.workspace.state_dict(),
                   "grader": self.grader.state_dict(),
                   "steering_seen": self.steering_seen, "halted": self.halted,
                   "budget_stop": self.budget_stop}
        self.state.parent.mkdir(parents=True, exist_ok=True)
        partial = self.state.with_name(self.state.name + ".partial")
        partial.write_text(json.dumps(payload, indent=1, default=str))
        os.replace(partial, self.state)

    # ── a resume ──────────────────────────────────────────────────────────

    def saved(self) -> dict[str, Any] | None:
        """The state file, when it is this code's and for this ``key`` (the same seed,
        brief, test command, rubric and test paths); ``None`` when there is none, when it is
        another team's (a later visit, on a new attempt), and when it cannot be read or is
        another version of this code's: it is written whole, so only damage or other code
        makes those, and ``unusable`` says which. The op then sets it aside and starts a
        fresh team, saying so; ``load`` checks the rest of what it reads back."""
        self.unusable = ""
        if not self.state.is_file():
            return None
        try:
            data = json.loads(self.state.read_text())
        except ValueError as exc:
            self.unusable = f"its state file {self.state.name} could not be read ({exc})"
            return None
        if not isinstance(data, dict) or data.get("key") != self.key:
            return None
        if data.get("version") != STATE_VERSION:
            self.unusable = (f"its state file is version {data.get('version')!r}, and this "
                             f"code reads {STATE_VERSION}")
            return None
        return data

    def load(self, data: Mapping[str, Any]) -> None:
        """``saved``'s state read back: the engine's, then the workspace's and the
        grader's, each checked and refused rather than repaired."""
        engine_state.load_state_dict(self, data.get("engine") or {})
        self.workspace.load_state_dict(data.get("workspace") or {})
        self.grader.load_state_dict(data.get("grader") or {})
        self.steering_seen = int(data.get("steering_seen", 0))
        self.halted = str(data.get("halted") or "")
        self.budget_stop = data.get("budget_stop") or None
