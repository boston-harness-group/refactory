"""The engine's seams for a mode state in a run: knob files and ``Run.attempt`` for the
workspace, ``Run.evaluate_many`` and ``ValidationGate`` for the grader.

``TeamLoop`` (``loop.py``) drives the engine (``engine.py``) over these two
(akashgit/refactory#13; the contracts are ``seams.py``'s). Each reaches the run through
``Run``'s public API only, and each is made over the run ``TeamLoop.strategy`` is given;
the state each acts on -- the knobs a build may edit, the gate, the final evaluation --
is ``TeamLoop``'s, journaled with its strategy state.

- ``KnobWorkspace``: a candidate is a mode state the run holds (``Run.candidate``). A
  stage is shown its open text and code knobs (the requests are ``stages.py``'s and
  ``build.py``'s); a build's place is a fresh folder outside the run holding one file per
  knob the team may edit, with the first parent's value, and for a crossover the second
  parent's beside them (``workdir.opened``), with the build's task, the first parent's
  train items in full and, read only, the files the run's Task gives a build
  (``problem.task_files``); its session is sealed to that folder
  (``seal.runner_command``, with HOME and TMPDIR in the folder's ``.refactory/``:
  ``sealed_shell.runner``); the files it changed are read back byte-exact
  (``workdir.read_back``) and become one ``set_knob`` per knob, one compound proposal
  that ``Run.attempt`` validates before anything is spent; and ``Run.keep`` keeps the
  child.
- ``RunGrader``: the seed and each child are rolled out on train (the evidence the next
  tasks see) and val (the selection score) in one batch (``Run.evaluate_many``), with the
  run's seed, and ``ValidationGate`` decides; the train side is ``Candidate.score`` and
  ``Run.item_records`` (train records only). After the search, ``FinalEvaluation`` scores
  the seed, the best and the final candidate on test (``final_evaluation``, called by
  ``TeamLoop``, not the engine).

This module has one job: those two adapters over a run. What a build's folder holds is
``workdir.py``'s, what a request says is ``stages.py``'s and ``build.py``'s.
"""

from __future__ import annotations

import hashlib
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from refactory_dsh.optim import Candidate, Proposal
from refactory_dsh.outerloop import (
    BudgetStopped, EvalRequest, FinalEvaluation, OuterLoopError, Run, ValidationGate,
)
from refactory_dsh.seal import SEALED_TOOLS

from refactory_packages.team import build, sealed_shell, stages, workdir
from refactory_packages.team.problem import item_traces
from refactory_packages.team.seams import Build, Graded, Left, Parent, Refused


@dataclass(frozen=True)
class _Plan:
    """What a build's folder is made from (``workdir.opened``): the first parent's
    ``state``, the ``knobs`` it holds files for, the ``notes`` beside them, for a
    crossover the second parent's state (``other``), and the Task's files
    (``task_files``)."""

    state: Mapping[str, Any]
    knobs: tuple[str, ...]
    notes: Mapping[str, str]
    other: Mapping[str, Any] | None
    task_files: Mapping[str, bytes]


class KnobWorkspace:
    """Where a mode state's candidates live: the run (see the module docstring), the team
    editing ``knobs``, each build's folder holding ``task_files`` (file name to bytes) read
    only."""

    system = stages.SYSTEM
    build_system = build.SYSTEM
    unchanged = "the session changed none of the knob files, so the build made nothing"

    def __init__(self, run: Run, knobs: Sequence[str], *,
                 task_files: Mapping[str, bytes] | None = None) -> None:
        self.run = run
        self.knobs = list(knobs)
        self.task_files = dict(task_files or {})

    def _state(self, candidate: str) -> Mapping[str, Any]:
        return _held(self.run, candidate).state

    def research_request(self, candidate: str, records: Sequence[Mapping[str, Any]],
                         board: str, *, framing: str) -> str:
        return stages.research_request(self._state(candidate), self.knobs, records, board,
                                       framing=framing)

    def strategize_request(self, candidate: str, board: str, *, framing: str) -> str:
        return stages.strategize_request(self._state(candidate), self.knobs, board,
                                         framing=framing)

    def review_request(self, candidate: str, board: str, *, framing: str) -> str:
        return stages.review_request(self._state(candidate), self.knobs, board,
                                     framing=framing)

    def frame_request(self, seed: str, records: Sequence[Mapping[str, Any]],
                      islands: int) -> str:
        return stages.frame_request(self._state(seed), self.knobs, records, islands)

    def assess_request(self, seed: str, records: Sequence[Mapping[str, Any]]) -> str:
        return stages.assess_request(self._state(seed), self.knobs, records)

    def build(self, mode: str, parents: Sequence[Parent], board: str, *, best: Any,
              strategy: str | None, framing: str) -> Build:
        """The build's request (``build.request``) and its folder's plan: the first
        parent's knob files, the task and the first parent's train items in full
        (``item_traces``), for a crossover the second parent's knob files, and the Task's
        files."""
        first = self._state(parents[0].id)
        request = build.request(mode, first, workdir.file_names(first, self.knobs), parents,
                                board, best=best, strategy=strategy, framing=framing,
                                task_files=sorted(self.task_files))
        notes = {workdir.TASK_FILE: request, workdir.ITEMS_FILE: item_traces(parents[0].records)}
        other = self._state(parents[1].id) if mode == "crossover" else None
        return Build(request, _Plan(first, tuple(self.knobs), notes, other, self.task_files))

    def opened(self, plan: _Plan) -> AbstractContextManager[workdir.Workdir]:
        return workdir.opened(plan.state, plan.knobs, notes=plan.notes, other=plan.other,
                              task_files=plan.task_files)

    def session(self, place: workdir.Workdir) -> Mapping[str, Any]:
        """The session's keywords: its folder as its working directory, confined to it,
        its one tool the shell, each command under ``seal.runner_command`` for the
        folder with its HOME and TMPDIR in the folder's ``.refactory/``, which the
        read-back leaves out (``sealed_shell.runner``)."""
        runner = sealed_shell.runner(place.path)
        return {"cwd": place.path, "confine": True,
                "seal": {"tools": list(SEALED_TOOLS), "runner": list(runner)}}

    def read_back(self, place: workdir.Workdir) -> Left:
        """The folder read back (``workdir.read_back``): each changed knob with its whole
        new value, and its receipt -- the knob, its file, the size and sha256 of the new
        value."""
        back = workdir.read_back(place)
        receipt = [{"knob": knob, "file": place.files[knob], "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest()}
                   for knob, value in back.changed.items()
                   for data in (value.encode("utf-8"),)]
        return Left(changed=back.changed, refusals=back.refusals, ignored=back.ignored,
                    receipt=receipt)

    def make(self, left: Left, parents: Sequence[str], rationale: str
             ) -> Candidate | list[str]:
        """Each changed knob a ``set_knob`` with its whole new value, several one compound
        proposal (``Proposal.edits``, refused beyond the core's edit limit) on the first
        parent, naming the others (a crossover's second) as ``Proposal.parents``, validated
        by ``Run.attempt``: the child, or the reasons it is refused."""
        first = _held(self.run, parents[0])
        proposal = Proposal(edits=tuple({"op": "set_knob", "name": knob, "value": value}
                                        for knob, value in left.changed.items()),
                            parent=first.id, parents=tuple(parents[1:]), rationale=rationale)
        return self.run.attempt(proposal, first)

    def keep(self, candidate: Candidate) -> None:
        self.run.keep(candidate)


class RunGrader:
    """How a mode state's candidates get scores: rolled out on train and val in the run,
    with ``seed``, and decided by ``gate`` (see the module docstring)."""

    def __init__(self, run: Run, gate: ValidationGate, final: FinalEvaluation, *,
                 seed: int) -> None:
        self.run = run
        self.gate = gate
        self.final = final
        self.seed = seed

    def start(self, seed: Candidate) -> Graded:
        self._roll_out(seed)
        score = self.gate.start(self.run, seed)
        return Graded(train=seed.score, score=score)

    def judge(self, child: Candidate) -> Graded:
        """The child rolled out (``Refused`` when the harness refuses its rollouts, a
        rollout budget too small for them) and the gate's verdict."""
        try:
            self._roll_out(child)
        except BudgetStopped:
            raise
        except OuterLoopError as exc:
            raise Refused(str(exc)) from exc
        verdict = self.gate.judge(self.run, child)
        return Graded(train=child.score, score=verdict.score, incumbent=verdict.incumbent,
                      accepted=verdict.accepted, best=verdict.best)

    @property
    def scores(self) -> Mapping[str, float]:
        """The gate's val scores (its cache)."""
        return self.gate.cache

    @property
    def current(self) -> str | None:
        return self.gate.current_id

    @property
    def best_score(self) -> float:
        return self.gate.best_score

    def train_score(self, candidate: str) -> Any:
        return _held(self.run, candidate).score

    def records(self, candidate: str) -> list[dict[str, Any]]:
        return self.run.item_records(_held(self.run, candidate))

    def final_evaluation(self, *, skip: str, save: Callable[[], None]) -> None:
        """After the search: ``FinalEvaluation`` scores the seed, the best and the final
        candidate on test with the run's seed, or records why it does not (``skip``)."""
        if skip:
            self.final.skip(self.run, skip, save)
            return
        self.final.run(self.run, self.gate, seed=self.seed, save=save)

    def _roll_out(self, candidate: Candidate) -> None:
        """The candidate on train and val in one batch; its val score cached for the gate."""
        self.run.evaluate_many([EvalRequest(candidate=candidate, part="train", seed=self.seed),
                                EvalRequest(candidate=candidate, part="val", seed=self.seed)])
        self.gate.cache[candidate.id] = ValidationGate.val_score(self.run, candidate)


def _held(run: Run, candidate_id: str) -> Candidate:
    """The candidate the run holds under ``candidate_id``; an error when it holds none (a
    board names only candidates the run kept)."""
    held = run.candidate(candidate_id)
    if held is None:
        raise OuterLoopError(f"team: the board names candidate {candidate_id}, which the run "
                             "does not hold")
    return held
