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
score** is, with a report, the fraction of one fixed set of tests that passed
(``pass_fraction.named``, below); for a command that writes none, the pass fraction its
output's final summary counts, over as many tests as the seed's run counted, each test
beyond them taken off the passed ones, so tests a build adds cannot raise it
(``pass_fraction.score``). A command the seal or git cannot run is a refused grading
(``seams.Refused``: the search ends on it; the seed's is the op's error).

**One fixed set of tests** (``expected``), named from the seed's report before any build:
every test the seed's run names, and, for an approved test module the seed's run could not
load (it imports what the brief's change has not written yet), in place of the one failed
import the run makes of it, the tests the approved file declares, read from its source
(``declared_tests``). Every candidate, the seed first, is scored on that set less the tests
the seed's own run skipped or expected to fail (``scored``): the tests of it its run says
passed, over all of them. A test of the set its run does not name -- its module no longer
imports, it was never collected -- counts as failed. So an approved module of six tests
that fails to import on the seed counts six failures there, and a build that passes three
of them scores above the seed. A child's run that names a test outside the set -- a
``TestCase`` a build adds where the runner collects it (a package's ``__init__.py``) --
is refused (``seams.Unfit``: a refusal note on the board says why, and the search goes
on), never graded; a module it could not load is its tests failing, not a test of its
own. So is a child that adds a file Python would import in place of a test module of the
seed's or an approved one (``approved_tests.shadowing``: a package ``test_calc/`` beside
``test_calc.py``), whose tests would run under that module's names, or in place of a module
an approved test imports from outside the repository (``approved_tests.standing_in``: a
``fractions.py`` at the root); this is read from the child's files, before its run. Approved tests whose ids only their run makes (``@pytest.mark.parametrize``, a
``load_tests`` function, ...) cannot be named before they run, so no fixed set holds every
build to them: the judge compares the builds instead (below); the seed's own tests are
named by its run, so theirs may be anything. A command with no report is scored by its
final summary, with no ids to hold it to.

**How builds are compared** (``graded_by``) is settled by the seed's grading, before any
model is asked: by the tests (``"tests"``), or, when they cannot grade the builds, by the
pairwise judge (``"judge"``, below), and never by handing the build to anyone else. The
seed -- the starting project, which may be empty or nearly so -- is graded like any
candidate; the tests cannot grade the builds (``JUDGE_KINDS``, the kind kept as
``because`` and the reason as ``reason``) when its grading shows the command cannot grade
anything (``unrunnable``): a command that ran over its time, that the shell could not find
or execute (exit 127 or 126), that ran no test (a report that counts none or was never
written, a final summary that counts none), or that wrote no summary and failed on an
import; and, with approved new tests laid over the seed, a command that counted no test at
all (it would grade every build by its exit status alone, whatever those tests say: the
approved tests do not run in the sandbox). So do approved tests whose ids cannot be named
before they run (``undeclared``, above), and a seed whose tests import a module that is
not installed where they run, when the repository's dependency files name it
(``dependencies.missing``): builds run sealed, with no network, so none could install it
(a missing module no dependency file names may be one the brief's change writes). So does
a seed that passes every test when there is no rubric (``aimless``): no build's tests can
do better than its, and the first build that still passes -- one that only edits a README
-- would win; there the tests stay a floor (a build that stops passing them is not
eligible) and the judge compares the builds that still pass. The judge's criterion is the
rubric, or, without one, the brief as the design step wrote it (``criterion``). A check
command that counts no tests at all -- no report, no summary, and no approved new test for
it to run, ``test -s index.html``, say -- grades a build by its pass or fail alone
(``graded_by`` ``"pass_fail"``, ``pass_fail``): the judge, on the rubric or the brief, then
ranks the builds that pass, so a passing tie is never decided by build order. Tests are
the stronger signal: new tests the person approved (``team/tests/``) that the seed fails, or
a rubric, give the team an aim the tests can measure. The command runs on the seal's own
``PATH`` (``seal.PATH``), so a ``python3`` that cannot run sealed -- macOS's
developer-tools shim in ``/usr/bin`` when no other is on that PATH -- fails the seed's
grading, and the judge compares the builds. A command the seal or git cannot start at all
on the seed is the op's error.

The report is written by the op's runner (``reports.py``), from the library's own modules,
bound before any of the repository's code is imported, in the process that runs the code
under test: what is left is that code changing the runner's objects as it runs
(monkeypatching at runtime). Only the tests -- the seed's and the approved ones, which no
build changes -- and design's own check of the emitted attempt stand against that; the
judge does not, since it only orders builds whose test scores tie and never puts one above
a higher test score.

**The train side**, all a request or a board view shows (``train_score``, ``records``,
``output``): the test score; the records -- the command's own summary first (``test
command``: the score, how it was counted), then each failing test ``check_digest`` reads
from the output, with its assertion; and the command's output itself, kept in the op's
folder (``<folder>/<id>.txt``). That is the test command's output and nothing else.

**The selection side**, never shown (``scores``, ``current``, ``best_score``,
``winner``, ``attempt``): a candidate's selection score is its test score first. Without
a judge that is all it is. The seed is never the op's winner: a build can be
(``eligible``), graded by the tests, when its tests did strictly better than the seed's,
or passed when the seed's passed too -- so a seed that already passes (which the tests
grade only with a rubric) is beaten by any build that still passes, the judge choosing
among them; graded by the judge, when its tests did no worse than the seed's (the floor:
every build, when the tests count nothing). With a rubric, graded by the judge or by a
check command's pass or fail, an eligible child whose test score ties the best build's is ranked by the pairwise judge
(``pairwise_judge.PairwiseJudge``, #10) on the ``criterion`` among the builds at that
score -- itself and the ``JUDGED`` - 1 best of the others by selection score, never the
seed -- each shown as its change from the seed; so is a child at the top while no build
is eligible, so the best attempt (below) is the judge's choice among the builds the tests
tie. The judge runs on its held-out route (``judge_client(model, "val")``, node
``judge_val``) with a rubric hidden (``hidden=True``: the trace holds its digest, never
its text), every call charged to the budget its client is bound to and traced in the op's
trace through ``strategy_trace.ask``, as every judge call is. Each candidate's latest win
share then breaks the tie: its selection score is ``test + TIE_WEIGHT * (share - 0.5)``,
an unjudged candidate's share counting 0.5 (so its selection score is its test score), and
``TIE_WEIGHT`` is below any difference two test scores can have. So a judge never lifts a
candidate over one with a higher test score; it only orders those the tests cannot tell
apart. A child is accepted only when it is eligible and, unless the current candidate is
still the seed, on a strictly higher selection score than the current's: graded by the
judge, the first build that finishes is the incumbent, and a later one is accepted when
the judge prefers it. The winner is the eligible build with the highest selection score,
the earliest graded on a tie (so, without a rubric, the first build to pass a seed that
passes); with none, the best attempt (``attempt``) is the build with the highest
selection score whatever the seed's, the earliest graded on a tie, which the op keeps in
the winner's place. The best (``best``, what the team's board measures builds by) is any
candidate's, the seed's too.
"""

from __future__ import annotations

import re
import secrets
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, NamedTuple

from refactory_dsh import seal
from refactory_dsh.check_digest import digest_check_output
from refactory_dsh.optim.evidence import clip
from refactory_dsh.pairwise_judge import VAL_JUDGE_NODE, PairwiseJudge, judge_client

from refactory_packages.team.seams import Graded, Refused, Unfit
from refactory_packages.team_design import (declared_tests, dependencies, pass_fraction, reports,
                                            sealed_check)
from refactory_packages.team_design.approved_tests import (ApprovedTests, Unplaced, imported,
                                                           shadowing, standing_in)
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


#: Why the tests cannot grade the builds, by the kind the grader keeps (``because``): the
#: command cannot grade anything on the seed (``unrunnable``), the approved new tests' ids
#: cannot be named before they run (``undeclared``), a module the tests import is not
#: installed where they run (``missing``), or the seed passes every test with no rubric
#: (``aimless``). The judge then compares the builds (see the module docstring).
JUDGE_KINDS = ("unrunnable", "undeclared", "missing", "aimless")
#: How builds are compared (``CommandGrader.graded_by``): by the tests, by the judge, or by
#: a check command's pass or fail when it counts no tests (``pass_fail``).
GRADED_BY = ("tests", "judge", "pass_fail")
#: The judge's criterion without a rubric: the brief, as the design step wrote it.
BRIEF_CRITERION = ("The change that better does what this brief asks -- all of it, correctly, "
                   "and nothing it does not ask:\n\n")


class _Ran(NamedTuple):
    """One test run: the command's ``run``, the tests it counted (``found``), the ``kind``
    of report it was asked for and the time it had (``timeout``)."""

    run: sealed_check.CheckRun
    found: pass_fraction.Counted | None
    kind: str
    timeout: float


class CommandGrader:
    """How a design run's candidates get scores (see the module docstring): ``command``
    run sealed in a clone of each from ``store`` with the approved new tests of ``tests``
    laid over it, outside the run (``outside``), its output kept in ``folder``, under
    ``timeout_s()`` seconds; with a ``rubric``, or when the tests cannot grade the builds
    (``graded_by``), ties broken by the judge on ``model``, shown ``context`` (the brief:
    its criterion without a rubric) and each candidate's change (``change_of``), its calls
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
        #: With a report: the tests every candidate's run is held to, and those scored.
        self.expected: frozenset[str] | None = None
        self.scored: frozenset[str] | None = None
        #: The seed's commit; its files and the test modules no build's file may be imported
        #: in place of (``shadowing``: the seed's and the approved ones), read when needed.
        self._seed_sha: str | None = None
        self._seed_files: frozenset[str] = frozenset()
        self._modules: tuple[str, ...] | None = None
        #: The modules the approved new tests import from outside the repository, which
        #: no build's file may stand in for (``standing_in``), read with ``_modules``.
        self._outside: frozenset[str] = frozenset()
        #: The scored tests of the approved new tests' modules, with a report.
        self._approved: frozenset[str] = frozenset()
        #: How builds are compared, ``"tests"`` or ``"judge"`` (``GRADED_BY``), and, by the
        #: judge, why the tests cannot (one of ``JUDGE_KINDS``, and a phrase): set by
        #: ``start``.
        self.graded_by = "tests"
        self.because = ""
        self.reason = ""

    # ── grading ───────────────────────────────────────────────────────────

    def start(self, seed: Any) -> Graded:
        """Grade the seed: it is the current and the best, and its grading settles how
        builds are compared (``graded_by``: see the module docstring), before any model is
        asked. A command the seal or git cannot start on it is the op's error
        (``ValueError``)."""
        self._seed_sha = seed.sha
        try:
            ran = self._run(seed)
        except (OSError, seal.SealError) as exc:
            raise ValueError(f"team_build: the test command could not run on the seed: "
                             f"{exc}") from exc
        if ran.found is not None and ran.found.ids is not None:
            try:
                self.expected, self.scored = self._expected(ran.found, ran.kind)
                self._approved = self._of_approved(self.scored)
            except declared_tests.Undeclared as exc:
                self._by_judge("undeclared", "the approved new tests' ids cannot be named "
                               "before they run, so no fixed set of tests holds every build "
                               f"to them: {exc}")
        grading = self._grading(seed, ran)
        self.graded[seed.id] = grading
        why = unrunnable(grading, self.output(seed.id), command=self.command,
                         approved=bool(self.tests.added))
        if why and not self.because:
            self._by_judge("unrunnable", why)
        lacking = (dependencies.missing(self.output(seed.id), self._files(seed.sha),
                                        lambda path: self.store.show(seed.sha, path))
                   if not self.because else [])
        if lacking:
            module, where = lacking[0]
            self._by_judge("missing", f"the tests import {module}, which {where} names as a "
                           "dependency, but it is not installed where the tests run, and no "
                           "build can install it (builds run sealed, with no network)")
        if not self.because and pass_fail(grading, added=bool(self.tests.added)):
            self.graded_by = "pass_fail"
        why = aimless(grading, rubric=self.rubric, added=bool(self.tests.added))
        if why and not self.because and self.graded_by == "tests":
            self._by_judge("aimless", why)
        self._current = seed.id
        return Graded(train=grading["test"], score=self.scores[seed.id])

    def _by_judge(self, because: str, reason: str) -> None:
        """Builds compared by the judge, ``because`` the tests cannot grade them (one of
        ``JUDGE_KINDS``), as ``reason`` says."""
        self.graded_by, self.because, self.reason = "judge", because, reason

    @property
    def judging(self) -> bool:
        """Whether the judge ranks builds the tests tie: with a rubric, graded by the judge,
        or by a check command's pass or fail (whose builds that pass all tie)."""
        return bool(self.rubric) or self.graded_by in ("judge", "pass_fail")

    @property
    def criterion(self) -> str:
        """What the judge compares builds on: the rubric, or, without one, the brief
        (``BRIEF_CRITERION``)."""
        return self.rubric or BRIEF_CRITERION + clip(self.context, CONTEXT_CHARS)

    def judge(self, child: Any) -> Graded:
        """Grade ``child``, break a tie at the top with the judge (``judging``), and
        decide: accepted only above the current candidate's selection score. A child whose
        run named a test outside the seed's and the approved ones, or that the approved
        tests cannot be laid over, or that adds a file Python would import in place of a
        test module (``shadowing``, before its run), is refused (``Unfit``: that build, not
        the search), never graded."""
        try:
            shadows = self._shadowing(child)
        except (OSError, ValueError) as exc:
            raise Refused(f"git could not list candidate {child.id}'s files: {exc}") from exc
        if shadows:
            raise Unfit(f"{'; '.join(shadows[:3])}: a build that adds such a file is refused, "
                        "never graded")
        try:
            ran = self._run(child)
        except Unplaced as exc:
            raise Unfit(f"the approved new tests cannot be laid over candidate {child.id}: "
                        f"{exc}") from exc
        except (OSError, seal.SealError) as exc:
            raise Refused(f"the test command could not run on candidate {child.id}: "
                          f"{exc}") from exc
        extra = self._extra(ran.found)
        if extra:
            raise Unfit(extra)
        grading = self._grading(child, ran)
        self.graded[child.id] = grading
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

    def _shadowing(self, child: Any) -> list[str]:
        """Each file ``child`` adds to the seed's that Python would import in place of a
        test module, the seed's or an approved one (``approved_tests.shadowing``), or in
        place of a module an approved test imports from outside the repository
        (``approved_tests.standing_in``)."""
        if self._seed_sha is None:
            return []
        if self._modules is None:
            self._seed_files = frozenset(self._files(self._seed_sha))
            self._modules = tuple(sorted(
                {*(name for name in self._seed_files if name.endswith(".py") and name in
                   self.tests), *(name for name in self.tests.added if name.endswith(".py"))}))
            self._outside = self._imported_from_outside()
        added = [name for name in self.store.files(child.sha) if name not in self._seed_files]
        # Where a test command puts first on the path: the root, and each test's folder.
        roots = {"", *(PurePosixPath(path).parent.as_posix() for path in self.tests.added)}
        roots = {"" if root == "." else root for root in roots}
        return [*shadowing(added, self._modules), *standing_in(added, self._outside, roots)]

    def _imported_from_outside(self) -> frozenset[str]:
        """The top-level modules the approved new tests import that the seed's tree does
        not hold and the seed's run found (so they came from outside the repository: the
        library, or what the machine has installed); a module the seed's run could not find
        may be one the brief's change writes, so it is not among them."""
        lacking = set(dependencies.not_found(self.output(self.seed or "")))
        return frozenset(
            name for path, text in self.tests.added.items() if path.endswith(".py")
            for name in imported(text)
            if name not in lacking and not dependencies.defined(name, self._seed_files))

    def _files(self, commit: str) -> list[str]:
        """Every file ``commit`` holds, the seed's read once."""
        if commit == self._seed_sha and self._seed_files:
            return sorted(self._seed_files)
        return self.store.files(commit)

    def _run(self, candidate: Any) -> _Ran:
        """``candidate``'s test run in a fresh clone, its output kept."""
        with clone(self.store, candidate.sha, outside=self.outside) as folder:
            self.tests.overlay(folder)
            (folder / SIDE).mkdir(exist_ok=True)
            asked = reports.asked(self.command,
                                  folder / SIDE / f"report-{secrets.token_hex(8)}")
            timeout = float(self.timeout_s())
            run = sealed_check.run(folder, asked.command, timeout_s=timeout)
            found = reports.read(asked) if asked.kind else pass_fraction.counted(run.output)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / f"{candidate.id}.txt").write_text(run.output)
        return _Ran(run, found, asked.kind, timeout)

    def _grading(self, candidate: Any, ran: _Ran) -> dict[str, Any]:
        """``ran`` scored: over the fixed set of tests when the seed's run wrote a report,
        else by the final summary, over no fewer tests than the seed's run counted."""
        run, found = ran.run, ran.found
        if self.scored is not None:
            test, how = pass_fraction.named(found if ran.kind else None, run.exit,
                                            self.scored, timed_out=run.timed_out)
        else:
            seed = self.graded.get(self.seed or "") or {}
            test, how = pass_fraction.score(found, run.exit, timed_out=run.timed_out,
                                            floor=int(seed.get("counted") or 0),
                                            reported=bool(ran.kind))
        grading = {"test": test, "how": how, "exit": run.exit,
                   "counted": found.passed + found.failed if found is not None else None,
                   "report": ran.kind, "seconds": round(run.seconds, 3),
                   "timeout_s": round(ran.timeout, 3), "records": _records(test, how, run)}
        if self._approved:
            # The approved new tests alone, counted from the report: what the op's summary
            # says of them (``summary.facts``).
            reported = ran.kind and found is not None and found.ids is not None
            grading["approved"] = {
                "passed": len(self._approved & found.passing) if reported else 0,
                "total": len(self._approved)}
        return grading

    def _of_approved(self, tests: frozenset[str]) -> frozenset[str]:
        """Of ``tests`` (ids, ``module.Class.test``), those of an approved new test's
        module, named from the repository's root or from a folder below it."""
        modules = {".".join(parts[start:]) for path in self.tests.added if path.endswith(".py")
                   for parts in [PurePosixPath(path).with_suffix("").parts]
                   for start in range(len(parts))}
        modules.discard("")
        return frozenset(test for test in tests
                         if any(test.startswith(module + ".") for module in modules))

    def _expected(self, found: pass_fraction.Counted, kind: str
                  ) -> tuple[frozenset[str], frozenset[str]]:
        """The tests every candidate's run is held to, from the seed's report ``found``
        (see the module docstring), and those of them scored: all but the ones the seed's
        run skipped."""
        approved = {path: text for path, text in self.tests.added.items()
                    if path.endswith(".py")}
        expected = set(found.ids or ())
        for module in sorted(found.broken):
            path = declared_tests.file_of(module, approved)
            if path is not None:
                expected.discard(module)
                expected |= {f"{module}.{test}" for test in
                             declared_tests.declared(path, approved[path], kind)}
        return frozenset(expected), frozenset(expected - found.idle)

    def _extra(self, found: pass_fraction.Counted | None) -> str:
        """Why a child's run, which counted ``found``, named tests outside the fixed set, in
        a sentence; empty when it named none, or when there is no report to tell (a module
        that could not be loaded is its tests failing, never a test of its own)."""
        if self.expected is None or found is None or found.ids is None:
            return ""
        extra = sorted(found.ids - found.broken - self.expected)
        if not extra:
            return ""
        shown = ", ".join(extra[:3]) + (", ..." if len(extra) > 3 else "")
        return (f"its test run named {len(extra)} tests outside the seed's and the approved "
                f"ones ({shown}); every build is graded on exactly those tests, so a build "
                "that adds tests where the runner collects them is refused")

    def _tied(self, child: str) -> list[str]:
        """The builds the judge ranks for ``child``: none when nothing is judged
        (``judging``), when the child cannot be the winner while another build can, or when
        its test score is below the best build's; else the builds at that test score -- the
        ``JUDGED`` - 1 best of the others by selection score, then the child -- when there
        are two or more. Never the seed."""
        if not self.judging or (not self.eligible(child) and self.winner is not None):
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
        judge = PairwiseJudge(judge_client(self.model, "val"), self.criterion,
                              trace=self.trace, hidden=bool(self.rubric),
                              context=clip(self.context, CONTEXT_CHARS) if self.rubric else "",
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
        tests did strictly better than the seed's, or passed when the seed's passed too;
        graded by the judge, whose tests did no worse than the seed's (the floor)."""
        seed = self.seed
        if seed is None or candidate == seed or candidate not in self.graded:
            return False
        test, bar = float(self.graded[candidate]["test"]), float(self.graded[seed]["test"])
        if self.graded_by == "judge":
            return test >= bar - EQUAL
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
    def attempt(self) -> str | None:
        """The team's best attempt, kept when no build is eligible: the build (never the
        seed) with the highest selection score, the earliest graded on a tie; ``None``
        while no build is graded."""
        scores = self.scores
        top: str | None = None
        for cid in self.graded:
            if cid != self.seed and (top is None or scores[cid] > scores[top]):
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
                "rounds": self.rounds,
                "expected": None if self.expected is None else sorted(self.expected),
                "scored": None if self.scored is None else sorted(self.scored),
                "seed_commit": self._seed_sha, "graded_by": self.graded_by,
                "because": self.because, "reason": self.reason}

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        graded = data.get("graded")
        current = data.get("current")
        if not isinstance(graded, dict) or (current is not None and current not in graded):
            raise ValueError(f"team_build: the grader's state holds no gradings with its "
                             f"current candidate: {data!r}"[:500])
        graded_by, because = data.get("graded_by", "tests"), data.get("because", "")
        if graded_by not in GRADED_BY or (because or "") not in ("", *JUDGE_KINDS) \
                or (graded_by == "judge") != bool(because):
            raise ValueError((f"team_build: the grader's state says builds are compared by "
                              f"{graded_by!r} because {because!r}, which this code does not "
                              "read")[:500])
        self.graded_by, self.because = str(graded_by), str(because or "")
        self.reason = str(data.get("reason") or "")
        self.graded = {str(cid): dict(g) for cid, g in graded.items()}
        self.shares = {str(cid): float(v) for cid, v in (data.get("shares") or {}).items()}
        self._current = current
        self.rounds = int(data.get("rounds", 0))
        expected, scored = data.get("expected"), data.get("scored")
        self.expected = None if expected is None else frozenset(map(str, expected))
        self.scored = None if scored is None else frozenset(map(str, scored))
        self._approved = frozenset() if self.scored is None else self._of_approved(self.scored)
        seed = data.get("seed_commit")
        self._seed_sha, self._modules = (str(seed) if seed else None), None


def unrunnable(grading: Mapping[str, Any], output: str, *, command: str = "",
               approved: bool = False) -> str:
    """Why a seed's ``grading`` (with the command's ``output``) shows the test command
    cannot grade a build, in a phrase; empty when it can (see the module docstring). With
    ``approved`` new tests laid over the seed, a ``command`` that counted no test is named."""
    found = _unrunnable(grading, output, command=command, approved=approved)
    if not found or found.startswith("the approved new tests"):
        return found
    return f"the test command cannot grade builds: on the starting project, {found}"


def _unrunnable(grading: Mapping[str, Any], output: str, *, command: str,
                approved: bool) -> str:
    code, counted = grading.get("exit"), grading.get("counted")
    if code is None:
        return f"it ran over its {grading.get('timeout_s', 0):g} s"
    if code in (126, 127):
        return (f"the shell could not {'execute' if code == 126 else 'find'} it "
                f"(it exited {code})")
    if approved and not counted:
        return (f"the approved new tests cannot run in the sandbox: `{command}` counted zero "
                f"tests there (it exited {code})")
    if grading.get("report"):
        if counted is None:
            return f"it wrote no test report, so it ran no test (it exited {code})"
        return f"it ran no test (it exited {code})" if counted == 0 else ""
    if counted == 0:
        return f"its summary counts no test (it exited {code})"
    if counted is None and code != 0 and _IMPORT_FAILED.search(output):
        return f"it failed on an import before any test summary (it exited {code})"
    return ""


def pass_fail(grading: Mapping[str, Any], *, added: bool) -> bool:
    """Whether a seed's ``grading`` shows a check command that counts no tests -- no report,
    no summary, with no approved new tests (``added``) for it to run -- whose pass or fail
    (its exit status) is all a build's test score can be; the judge then ranks the builds
    that pass (see the module docstring)."""
    return not added and not grading.get("report") and grading.get("counted") is None \
        and grading.get("exit") is not None


def aimless(grading: Mapping[str, Any], *, rubric: str, added: bool) -> str:
    """Why the tests cannot tell a better build from a seed's ``grading``, in a phrase;
    empty when they can (see the module docstring): the seed passes every test and there is
    no ``rubric``, with or without approved new tests (``added``)."""
    if rubric or float(grading.get("test") or 0.0) < 1.0 - EQUAL:
        return ""
    tests = ("even with the approved new tests laid over it" if added else
             "and there is no approved new test")
    return (f"the starting project already passes every test the grader runs "
            f"({grading.get('how')}), {tests}, and there is no rubric, so the tests cannot "
            "tell a better build from it: they only keep every build passing")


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
