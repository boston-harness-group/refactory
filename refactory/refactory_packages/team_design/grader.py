"""The team's grader for a design run: the run's test command on each candidate, sealed,
and, when the grader has a rubric, the pairwise judge to break its ties.

``CommandGrader`` is the team engine's ``seams.Grader`` (akashgit/refactory#13) for a
candidate that is a commit (``git_workspace.py``, akashgit/refactory#14). It reaches no
``Run``: the design-run op (``ops.py``) gives it the store, the test command, the model
for its judge and the op's trace.

**A grading.** Each candidate -- the seed first -- gets a fresh clone at its commit outside
the run (``store.clone``), holding the seed's own test files and runner configuration (no
candidate changes them, ``approved_tests.py``) with the approved new tests laid over them
(``ApprovedTests.overlay``), and the test command runs in it sealed (``sealed_check.run``),
under the time the op leaves it (``timeout_s``), asked for a report at a path of that
grading's own (``reports.asked``: a unittest or pytest command writes one). Its **test
score** is the pass fraction of the tests the report counts -- or, for a command that
writes none, its output's final summary -- never over fewer tests than the seed's run
counted (``pass_fraction.score``). A command the seal or git cannot run is a refused
grading (``seams.Refused``: the search ends on it; the seed's is the op's error).

**The seed's grading** must show the command can grade anything (``unrunnable``), or the op
fails before any model is asked: a command that ran over its time, that the shell could not
find or execute (exit 127 or 126), that ran no test (a report that counts none or was
never written, a final summary that counts none), or that wrote no summary and failed on an
import. So does a seed that passes every test when there is no rubric (``aimless``): no
build's tests can do better than its, nothing ranks builds that pass as it does, and the
first build that still passes -- one that only edits a README -- would win. New tests the
person approved (``team/tests/``) that the seed fails, or a rubric, give the team something
to aim at. The command runs on the seal's own ``PATH`` (``seal.PATH``), so a ``python3`` that
cannot run sealed -- macOS's developer-tools shim in ``/usr/bin`` when no other is on that
PATH -- fails the seed's grading and is refused here.

The report is written by the test runner in the same process as the code under test, which
could rewrite it; the judge and design's own check of the emitted attempt bound what that
can do, but a grading is not proof against it.

**The train side**, all a request or a board view shows (``train_score``, ``records``,
``output``): the test score; the records -- the command's own summary first (``test
command``: the score, how it was counted), then each failing test ``check_digest`` reads
from the output, with its assertion; and the command's output itself, kept in the op's
folder (``<folder>/<id>.txt``). That is the test command's output and nothing else.

**The selection side**, never shown (``scores``, ``current``, ``best_score``,
``winner``): a candidate's selection score is its test score first. Without a rubric that
is all it is. The seed is never the op's winner: a build can be (``eligible``) when its
tests did strictly better than the seed's, or passed when the seed's passed too -- so a
seed that already passes (which the op takes only with a rubric) is beaten by any build
that still passes, the judge choosing among them. With a rubric, an
eligible child whose test score ties the best build's is ranked by the pairwise judge
(``pairwise_judge.PairwiseJudge``, #10) among the builds at that score -- itself and the
``JUDGED`` - 1 best of the others by selection score, never the seed -- each shown as its
change from the seed: the judge runs on its held-out route (``judge_client(model,
"val")``, node ``judge_val``) with the rubric hidden (``hidden=True``: the trace holds its
digest, never its text), every call charged to the budget its client is bound to and
traced in the op's trace through ``strategy_trace.ask``, as every judge call is. Each
candidate's latest win share then breaks the tie: its selection score is ``test +
TIE_WEIGHT * (share - 0.5)``, an unjudged candidate's share counting 0.5 (so its selection
score is its test score), and ``TIE_WEIGHT`` is below any difference two test scores can
have. So a judge never lifts a candidate over one with a higher test score; it only orders
those the tests cannot tell apart. A child is accepted only when it is eligible and, unless
the current candidate is still the seed, on a strictly higher selection score than the
current's. The winner is the eligible build with the highest selection score, the earliest
graded on a tie (so, without a rubric, the first build to pass a seed that passes); the
best (``best``, what the team's board measures builds by) is any candidate's, the seed's
too.
"""

from __future__ import annotations

import re
import secrets
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from refactory_dsh import seal
from refactory_dsh.check_digest import digest_check_output
from refactory_dsh.optim.evidence import clip
from refactory_dsh.pairwise_judge import VAL_JUDGE_NODE, PairwiseJudge, judge_client

from refactory_packages.team.seams import Graded, Refused
from refactory_packages.team_design import pass_fraction, reports, sealed_check
from refactory_packages.team_design.approved_tests import ApprovedTests
from refactory_packages.team_design.store import SIDE, Store, clone

#: The weight of a judge's win share in a selection score: below any difference two test
#: scores can have (a pass fraction of up to a million tests).
TIE_WEIGHT = 1e-6
#: The candidates one judging ranks, at most (the child among them).
JUDGED = 4
#: The records one grading keeps, and the characters of each one's text.
RECORDS = 40
RECORD_CHARS = 1200
#: The characters of a candidate's change the judge is shown, and of the brief above it.
JUDGE_CHARS = 12000
CONTEXT_CHARS = 4000
#: How the judge is shown the seed, which changes nothing.
NO_CHANGE = "(no change: the repository as it was)"
#: Test scores this close are equal.
EQUAL = 1e-12
#: An import that failed, as Python says it.
_IMPORT_FAILED = re.compile(r"\b(?:ModuleNotFoundError|ImportError)\b|No module named ")


class CommandGrader:
    """How a design run's candidates get scores (see the module docstring): ``command``
    run sealed in a clone of each from ``store`` with the approved new tests of ``tests``
    laid over it, outside the run (``outside``), its output kept in ``folder``, under
    ``timeout_s()`` seconds; with a ``rubric``, ties broken by the judge on ``model``,
    shown ``context`` (the brief) and each candidate's change (``change_of``), its calls
    traced in ``trace``."""

    def __init__(self, store: Store, command: str, *, folder: Path, outside: Path,
                 timeout_s: Callable[[], float], change_of: Callable[[str], str],
                 rubric: str = "", model: Any = None, context: str = "",
                 trace: Any = None, tests: ApprovedTests | None = None) -> None:
        self.store = store
        self.command = command
        self.tests = tests if tests is not None else ApprovedTests()
        self.folder = Path(folder)
        self.outside = Path(outside)
        self.timeout_s = timeout_s
        self.change_of = change_of
        self.rubric = rubric
        self.model = model
        self.context = context
        self.trace = trace
        #: Each graded candidate's grading, in the order graded: its test score, how it
        #: was counted, the command's exit status and time, and its records.
        self.graded: dict[str, dict[str, Any]] = {}
        #: Each judged candidate's latest win share.
        self.shares: dict[str, float] = {}
        self._current: str | None = None
        #: Judgings so far (each its own round of call keys).
        self.rounds = 0

    # ── grading ───────────────────────────────────────────────────────────

    def start(self, seed: Any) -> Graded:
        """Grade the seed: it is the current and the best. A command that cannot run on it,
        or a seed no build can beat (``aimless``), is the op's error (``ValueError``),
        before any model is asked."""
        try:
            grading = self._grade(seed)
        except (OSError, seal.SealError) as exc:
            raise ValueError(f"team_build: the test command could not run on the seed: "
                             f"{exc}") from exc
        why = unrunnable(grading, self.output(seed.id))
        if why:
            tail = clip(self.output(seed.id).strip()[-RECORD_CHARS // 2:], RECORD_CHARS)
            raise ValueError(f"team_build: the test command cannot grade the team's builds: on "
                             f"the seed, {why}" + (f"; its output ends: {tail}" if tail else ""))
        why = aimless(grading, rubric=self.rubric, added=bool(self.tests.added))
        if why:
            raise ValueError(f"team_build: the team has nothing to aim at: {why}")
        self._current = seed.id
        return Graded(train=grading["test"], score=self.scores[seed.id])

    def judge(self, child: Any) -> Graded:
        """Grade ``child``, break a tie at the top with the judge (with a rubric), and
        decide: accepted only above the current candidate's selection score."""
        try:
            grading = self._grade(child)
        except (OSError, seal.SealError) as exc:
            raise Refused(f"the test command could not run on candidate {child.id}: "
                          f"{exc}") from exc
        tied = self._tied(child.id)
        if tied:
            started = time.monotonic()
            self._rank(tied)
            grading["judged_s"] = round(time.monotonic() - started, 3)
        scores = self.scores
        incumbent = scores[str(self._current)]
        score = scores[child.id]
        accepted = self.eligible(child.id) and (self._current == self.seed
                                                or score > incumbent)
        if accepted:
            self._current = child.id
        return Graded(train=grading["test"], score=score, incumbent=incumbent,
                      accepted=accepted, best=self.winner == child.id)

    def _grade(self, candidate: Any) -> dict[str, Any]:
        """``candidate``'s test run in a fresh clone, scored, kept and recorded."""
        with clone(self.store, candidate.sha, outside=self.outside) as folder:
            self.tests.overlay(folder)
            (folder / SIDE).mkdir(exist_ok=True)
            asked = reports.asked(self.command,
                                  folder / SIDE / f"report-{secrets.token_hex(8)}")
            timeout = float(self.timeout_s())
            run = sealed_check.run(folder, asked.command, timeout_s=timeout)
            found = reports.read(asked) if asked.kind else pass_fraction.counted(run.output)
        seed = self.graded.get(self.seed or "") or {}
        test, how = pass_fraction.score(found, run.exit, timed_out=run.timed_out,
                                        floor=int(seed.get("counted") or 0),
                                        reported=bool(asked.kind))
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / f"{candidate.id}.txt").write_text(run.output)
        grading = {"test": test, "how": how, "exit": run.exit,
                   "counted": found.passed + found.failed if found is not None else None,
                   "report": asked.kind, "seconds": round(run.seconds, 3),
                   "timeout_s": round(timeout, 3),
                   "records": _records(test, how, run)}
        self.graded[candidate.id] = grading
        return grading

    def _tied(self, child: str) -> list[str]:
        """The builds the judge ranks for ``child``: none without a rubric, when the child
        cannot be the winner or when its test score is below the best build's; else the
        builds at that test score -- the ``JUDGED`` - 1 best of the others by selection
        score, then the child -- when there are two or more. Never the seed."""
        if not self.rubric or not self.eligible(child):
            return []
        tests = {cid: float(g["test"]) for cid, g in self.graded.items() if cid != self.seed}
        top = max(tests.values())
        if top - tests[child] > EQUAL:
            return []
        scores = self.scores
        others = sorted((cid for cid in tests if cid != child and top - tests[cid] <= EQUAL),
                        key=lambda cid: -scores[cid])
        return [*others[:JUDGED - 1], child] if others else []

    def _rank(self, ids: list[str]) -> None:
        """The judge's round robin of ``ids`` (each shown as its change from the seed), and
        each one's win share kept; a spent budget's stop goes on as it is."""
        judge = PairwiseJudge(judge_client(self.model, "val"), self.rubric, trace=self.trace,
                              hidden=True, context=clip(self.context, CONTEXT_CHARS),
                              step_type=VAL_JUDGE_NODE)
        texts = {cid: clip(self.change_of(cid), JUDGE_CHARS) or NO_CHANGE for cid in ids}
        ranking = judge.rank(texts, round=self.rounds)
        self.rounds += 1
        for cid, share in ranking.scores.items():
            if share is not None:
                self.shares[cid] = float(share)

    # ── the selection side, never shown ───────────────────────────────────

    @property
    def scores(self) -> Mapping[str, float]:
        """Each graded candidate's selection score: its test score, and its judge's share
        as a tie-break (see the module docstring)."""
        return {cid: float(g["test"]) + TIE_WEIGHT * (self.shares.get(cid, 0.5) - 0.5)
                for cid, g in self.graded.items()}

    @property
    def current(self) -> str | None:
        return self._current

    @property
    def seed(self) -> str | None:
        """The seed: the first candidate graded."""
        return next(iter(self.graded), None)

    def eligible(self, candidate: str) -> bool:
        """Whether ``candidate`` can be the op's winner: a build, never the seed, whose
        tests did strictly better than the seed's, or passed when the seed's passed too."""
        seed = self.seed
        if seed is None or candidate == seed or candidate not in self.graded:
            return False
        test, bar = float(self.graded[candidate]["test"]), float(self.graded[seed]["test"])
        return test - bar > EQUAL or (bar >= 1.0 - EQUAL and test >= 1.0 - EQUAL)

    @property
    def winner(self) -> str | None:
        """The op's winner: the eligible build with the highest selection score, the
        earliest graded on a tie; ``None`` while no build is eligible."""
        scores = self.scores
        top: str | None = None
        for cid in self.graded:
            if self.eligible(cid) and (top is None or scores[cid] > scores[top]):
                top = cid
        return top

    @property
    def best(self) -> str | None:
        """The best candidate, the seed included: the highest selection score, the earliest
        graded on a tie."""
        scores = self.scores
        top: str | None = None
        for cid, score in scores.items():
            if top is None or score > scores[top]:
                top = cid
        return top

    @property
    def best_score(self) -> float:
        best = self.best
        return self.scores[best] if best is not None else 0.0

    @property
    def longest(self) -> float:
        """The longest a grading has taken (seconds), its judging included: what the op
        keeps for each grading."""
        return max((float(g["seconds"]) + float(g.get("judged_s", 0.0))
                    for g in self.graded.values()), default=0.0)

    # ── the train side, shown ─────────────────────────────────────────────

    def train_score(self, candidate: str) -> Any:
        grading = self.graded.get(candidate)
        return None if grading is None else grading["test"]

    def records(self, candidate: str) -> list[dict[str, Any]]:
        return [dict(record) for record in (self.graded.get(candidate) or {}).get("records", ())]

    def output(self, candidate: str) -> str:
        """The test command's output on ``candidate`` (train evidence); empty before it
        ran."""
        path = self.folder / f"{candidate}.txt"
        return path.read_text() if path.is_file() else ""

    # ── the journal ───────────────────────────────────────────────────────

    def state_dict(self) -> dict[str, Any]:
        return {"graded": self.graded, "shares": dict(self.shares), "current": self._current,
                "rounds": self.rounds}

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        graded = data.get("graded")
        current = data.get("current")
        if not isinstance(graded, dict) or (current is not None and current not in graded):
            raise ValueError(f"team_build: the grader's state holds no gradings with its "
                             f"current candidate: {data!r}"[:500])
        self.graded = {str(cid): dict(g) for cid, g in graded.items()}
        self.shares = {str(cid): float(v) for cid, v in (data.get("shares") or {}).items()}
        self._current = current
        self.rounds = int(data.get("rounds", 0))


def unrunnable(grading: Mapping[str, Any], output: str) -> str:
    """Why a seed's ``grading`` (with the command's ``output``) shows the test command
    cannot grade a build, in a phrase; empty when it can (see the module docstring)."""
    code, counted = grading.get("exit"), grading.get("counted")
    if code is None:
        return f"it ran over its {grading.get('timeout_s', 0):g} s"
    if code in (126, 127):
        return (f"the shell could not {'execute' if code == 126 else 'find'} it "
                f"(it exited {code})")
    if grading.get("report"):
        if counted is None:
            return f"it wrote no test report, so it ran no test (it exited {code})"
        return f"it ran no test (it exited {code})" if counted == 0 else ""
    if counted == 0:
        return f"its summary counts no test (it exited {code})"
    if counted is None and code != 0 and _IMPORT_FAILED.search(output):
        return f"it failed on an import before any test summary (it exited {code})"
    return ""


def aimless(grading: Mapping[str, Any], *, rubric: str, added: bool) -> str:
    """Why the team has nothing to aim at from a seed's ``grading``, in a sentence; empty
    when it has (see the module docstring): the seed passes every test and there is no
    ``rubric``, with or without approved new tests (``added``)."""
    if rubric or float(grading.get("test") or 0.0) < 1.0 - EQUAL:
        return ""
    tests = ("even with the approved new tests laid over it" if added else
             "and there is no approved new test")
    return (f"the seed already passes every test the grader runs ({grading.get('how')}), "
            f"{tests}, and the grader has no rubric, so no build can do better than the seed "
            "and the first build that still passes, whatever it changes, would win; the design "
            "step can write tests the brief's change must pass under team/tests/, or a rubric "
            "in team/grader.json")


def _records(test: float, how: str, run: sealed_check.CheckRun) -> list[dict[str, Any]]:
    """A grading's train records: the command's summary, then each failing test the output
    names (``check_digest``), with its assertion; when it names none and the command did not
    pass, the summary carries the output's last lines."""
    failures = [failure for runner in digest_check_output(run.output).runners
                for failure in runner.failures]
    said = how if run.exit is not None else f"{how} ({run.seconds:.0f} s)"
    if test < 1.0 and not failures:
        tail = run.output.strip()[-RECORD_CHARS // 2:]
        said = f"{said}; its output ends: {tail}" if tail else said
    records = [{"id": "test command", "score": test, "fail_reason": clip(said, RECORD_CHARS)}]
    for failure in failures[:RECORDS - 1]:
        text = "\n".join(part for part in (failure.assertion, failure.traceback) if part)
        records.append({"id": failure.test_id, "score": 0.0,
                        "fail_reason": clip(text or "failed", RECORD_CHARS)})
    return records
