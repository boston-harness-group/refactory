"""The ``team_build`` op: a team of agents builds a design run's first attempt, where a
single builder's ``emit`` would.

A design run's build loop starts with its builder, the ``emit`` agent node, which changes a
clone of the run's last attempt and whose diff the runtime writes into ``emit.txt``
(``build_loop.wire_build_loop``; ``materialise`` then applies and commits it). The
``team_build`` op (akashgit/refactory#14) stands in for that first ``emit``: it runs the
team engine (``team/engine.py``) over a git workspace (``git_workspace.py``) and a
test-command grader (``grader.py``), driven by ``driver.TeamDriver``, with no ``OuterLoop``
and no ``Run``, and writes the winner's change into ``emit.txt`` in exactly the format the
single builder's is written in. The mode that wires it in is ``team_design/design``
(``design.py``, akashgit/refactory#15), from what this module declares such a node needs
(``READS``, ``WRITES``, ``PRODUCES``, ``KNOBS``).

**Inputs** (``inputs``). The brief is ``team/brief.md``, the grader ``team/grader.json``
(``{"command": ..., "rubric": ..., "tests": [...]}``, the rubric and the test paths
optional) and the approved new tests the files under ``team/tests/`` (optional), which
``team_design/design``'s design step writes and its strategy gate binds the person's
verdict to (#15). Without the first two the op falls back to the run's own: the brief from
``brief.json`` (with ``design.md``, the approved design, when there is one) and the
grader's command from the run's check (``--check``: the ``check`` fact, or
``brief.json``'s). The grader's tests (``approved_tests.py``) are the files named like
tests, the test runner's configuration and the paths the grader names, which no build
changes, with the approved new tests laid over every graded tree; each new test's path
under ``team/tests/`` is its path in the repository, and it must be a test file.
The run must work in a worktree (``worktree.recorded``): the seed is its recorded attempt,
the starting project, which may be empty or nearly so (a repository holding only a README):
building from scratch is a case like any other.

**Knobs.** ``team_agents`` (default 4, the strategy's ``scheduler.DEFAULT_AGENTS``)
agents work at once on one board; ``team_builds``
(default 6) children are graded at most; ``team_time_s`` (default 3000) is the op's time
envelope, at most ``MOST_TIME_S`` (3300: the op's own timeout, an unclassified op's
``lowering.DEFAULT_COMMAND_TIMEOUT_S``, less ``OP_MARGIN_S``), the knob's own bound, and
never more than the run's time budget has left;
``team_grade_s`` (default 180) is the wall of each grading, the test command ended when
it runs longer (design's ``check_timeout_s`` is an inactivity limit, and a node that
declares it is lowered as a delivery, with a delivery's timeout); ``team_seed`` seeds the
team's draws. The op's node declares only these, so its timeout is an unclassified op's,
which the envelope is computed from.

**Before anything is spent** the op refuses a run with no worktree, no brief or no test
command, an approved new test that is not a test file, team files that are not the ones
the strategy gate showed (``as_shown``), a team its knobs cannot ask for, or a machine or
route that cannot seal a build session (``preflight.seal_refusal``); approved new tests
no emission could carry (``GitWorkspace.start``) fail it before any model is asked. The
run's start refuses the worktree and the seal earlier still
(``TeamDesignMode.start_refusal``).

**How builds are compared.** The seed's grading settles it before any model is asked
(``CommandGrader.graded_by``): by the tests, or, when they cannot grade the builds -- the
command cannot grade anything on the seed, the approved new tests' ids cannot be named
before they run, a module the tests import is not installed where they run, or the seed
passes every test with no rubric -- by the pairwise judge, on the rubric or, without one,
on the brief. The team builds either way; it never hands the first attempt to design's
builder. The strategy gate's card grades the seed the same way (``preflight.plan``) and
says how builds will be compared before anyone approves.

**What the person approved.** The strategy gate's verdict is bound to the hash of what it
reads -- the team's brief, grader and new tests among them, and ``APPROVED``, the digests
of those the card showed (``shown``). The op holds the files it builds from to that record
(``as_shown``): a brief, test command, rubric or new test that changed after the card
showed it, or a record gone once the gate has answered, is refused. An upfront approval
(``--approve`` given with the run) is bound to no hash: it was given before any card, so
the op holds the files to the card ``show_team`` wrote, which no person saw.

**Limits.** Every model call -- each stage's, each build session, each judge call -- goes
through the client the op is given: the run's own (``DshModelClient``, which takes the
run's route, route maps, DSH home and budget ledger from the run's model context the
runtime hands the op, ``op_model``: the op declares it calls the run's model,
``uses_run_model``, and refuses to run without that context rather than read the
person's default DSH home) bound to the run's shared ``RunBudget`` (``ctx.budget``), so
each is charged where every other call of the run is, and each keeps its worker receipt in
the run (``.refactory/workers/``, ``with_receipts``) beside the run's other workers', never
in the shared model scratch: a build session works in a clone outside the run, which is
deleted, and its receipt stays. A spent budget's stop ends the search at once: the op then
writes the winner so far, or the best attempt, if a build was graded, and returns (the
runtime stops the run on its next check of the budget); with none, the stop goes on as it
is.

**The output.** The winner is the grader's (``CommandGrader.winner``): never the seed, but
the build with the highest selection score among the eligible ones (the first to pass, or
the one the judge prefers). With none -- no build beat the seed's tests -- the team's best
attempt (``CommandGrader.attempt``: the highest test score, the judge breaking ties) is
kept in its place, and a run warning says no build passed more tests than the starting
project: design's checks, reviews and send-backs then work on it as on any first attempt.
Its change from the seed, with the approved new tests, is written to ``emit.txt``
(``GitWorkspace.emission``). When no build made a usable change at all (every build empty
or refused), no change is made up: the emission is empty (``unchanged``), the facts and a
run warning say so, and design's build loop goes on from the project as it was --
materialise refuses an emission that changes nothing and design's check sends it back, as
it does any empty emission. The facts: ``emit``, a line saying what was built, and ``team_build``,
the build kept and its scores, how builds were compared (``graded_by``: ``"tests"``,
``"judge"``, with the kind of reason the tests could not, ``judge_because``, and the reason
itself, ``tests_could_not_grade``, or ``"pass_fail"`` for a check command that counts no
tests; by the judge or pass or fail, what the judge compared on, ``judged_on``) and
whether it beat the starting project (``beat_seed``); both say how many files the builds
left that were not carried (``not_carried``: in a git stash, or added though git ignores
them -- each build's named on the board and in its decision). Two more, made from counts,
ids and fixed sentences alone (``summary``), are what the pull request and the run's ending
say of the team (``refactory_dsh.build_facts``): ``build_summary``, one line on how the
change was built, and whether the team went on after a stop (``team_build``'s
``resume``); and ``new_tests_on_base``, how many of the approved new tests the seed passed,
when its grading counted them. Everything else is the op's folder, ``team_build/``: what
the visit runs with
(``inputs.json``), the store of commits, each grading's output (``checks/``), the trace of
every model call and decision (``trace.jsonl``), the state file (``state.json``) and the
lock the op holds while it runs (``.lock``, naming its process; ``sole``).

**Resume.** The op's folder is its journal: the package declares it in its code
(``Package.journals``), so when a run stopped in the middle of the op is acknowledged
(``refactory graph-control acknowledge``, or a walked run's ``--acknowledge-failure``) core
leaves the folder in place, where it sets aside every other output the checkpoint cannot
vouch for, and a resume does not hold it to the checkpoint's fingerprint
(``recovery.kept_journals``). The op's node is dispatched again on the resumed run (or
retried): it reads its state file back when it is for the same seed, brief, test command
and rubric, and loads back whole, and the team goes on as the engine resumes -- each task
in flight made again first, as the same task; nothing graded is graded again, and the
board keeps what it had, the person's steering notes among them. A search that had ended
only writes its emission again, or ends on the spent budget's stop it ended on. A state
file for anything else (a later visit to the node, on a new attempt), or one that cannot
be read, is another version's or does not load back, is never trusted: it is set aside
with its trace and gradings (``earlier/<n>/``) and a fresh team starts, saying where the
earlier work is and what the run had spent (on its output, its ``start`` decision and its
facts). A fresh team puts on its boards every steering note the run's ledger recorded
since the approval it builds under (``TeamDriver.begin``), so what a person said to the
earlier team reaches the new one's builds. An earlier dispatch of the op that is still
running -- a stop that did not end its process -- holds the folder's lock, and the op
refuses, naming that process, rather than write the journal beside it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from refactory_dsh import worktree
from refactory_dsh.lowering import DEFAULT_COMMAND_TIMEOUT_S
from refactory_dsh.op_model import require_home, uses_run_model
from refactory_dsh.optim.evidence import clip
from refactory_dsh.repo_change import EMIT_FILE
from refactory_dsh.steering import Ledger
from refactory_dsh.strategy_trace import TraceRecorder

from refactory_packages.team.engine_state import team_shape, whole
from refactory_packages.team.scheduler import DEFAULT_AGENTS, MAX_AGENTS
from refactory_packages.team_design import summary
from refactory_packages.team_design.approved_tests import ApprovedTests
from refactory_packages.team_design.driver import Envelope, TeamDriver
from refactory_packages.team_design.git_workspace import SEED, GitWorkspace
from refactory_packages.team_design.grader import CommandGrader
from refactory_packages.team_design.preflight import seal_refusal
from refactory_packages.team_design.requests import Problem
from refactory_packages.team_design.store import Store

#: The op's folder in the run, and what it holds.
FOLDER = "team_build"
STATE = "state.json"
TRACE = "trace.jsonl"
STORE = "store.git"
CHECKS = "checks"
INPUTS = "inputs.json"
EARLIER = "earlier"
LOCK = ".lock"
#: The inputs the design-run's design step writes (#15): the brief, the grader, and the
#: folder of approved new tests, each at its repository path beneath it.
BRIEF = "team/brief.md"
GRADER = "team/grader.json"
NEW_TESTS = "team/tests/"
#: What the strategy gate's card showed of them (``gate_ops.show_team``): their digests
#: (``shown``), among the gate's reads, so the person's verdict is bound to it.
APPROVED = "team/approved.json"
#: What the new tests' folder may hold that is not a test: Python's caches, Finder's notes.
SKIPPED = frozenset({"__pycache__", ".DS_Store"})
#: What the op's node declares: what it may read (each optional but the run's brief),
#: write and produce, and its knobs with their defaults.
READS = ("brief.json", "design.md", BRIEF, GRADER, NEW_TESTS, APPROVED)
WRITES = (EMIT_FILE, f"{FOLDER}/")
PRODUCES = ("emit", "team_build", "build_summary", "new_tests_on_base")
KNOBS = {"team_agents": DEFAULT_AGENTS, "team_builds": 6, "team_time_s": 3000,
         "team_grade_s": 180, "team_seed": 0}
#: Kept below the op's own timeout (seconds): the end of a grading or a call in flight.
OP_MARGIN_S = 300
#: The longest time envelope the op takes (seconds): its own timeout less the margin; the
#: ``team_time_s`` knob's upper bound.
MOST_TIME_S = DEFAULT_COMMAND_TIMEOUT_S - OP_MARGIN_S
#: The characters of the approved design a fallback brief carries.
DESIGN_CHARS = 8000


@uses_run_model
def team_build(ctx: Any) -> dict[str, Any]:
    """The op (see the module docstring), on the run's own model client bound to its
    shared budget, its calls' receipts kept in the run."""
    from refactory_dsh.model import DshModelClient

    require_home("team_build")
    model = DshModelClient().with_receipts(ctx.workdir)
    if ctx.budget is not None:
        model = model.with_budget(ctx.budget)
    return run(ctx, model)


def run(ctx: Any, model: Any) -> dict[str, Any]:
    """The team over ``ctx``'s run on ``model`` (the op, with its client given), its
    folder held by this op alone while it runs (``sole``)."""
    with sole(ctx.path(FOLDER)):
        return _team(ctx, model)


@contextmanager
def sole(folder: Path) -> Iterator[None]:
    """``folder``, the op's journal, held by this op alone for as long as it runs: an
    exclusive lock on its ``LOCK`` file, which names the op's process. Another op on the
    folder -- an earlier dispatch a stop did not end, still running -- is refused by its
    process, so two teams never write one journal; the lock goes with the process that
    held it, however it ends."""
    try:
        import fcntl
    except ImportError:  # not POSIX: no other process to keep out
        yield
        return
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder / LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            held = os.pread(fd, 32, 0).decode(errors="replace").strip()
            holder = f"process {held}" if held.isdigit() else "another process"
            raise ValueError(f"team_build: an earlier team_build of this run, {holder}, is still "
                             f"running and holds the team's journal ({FOLDER}/): the stop did not "
                             f"end it. End it{f' (kill {held})' if held.isdigit() else ''} and "
                             "resume again; two teams never write one journal") from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, str(os.getpid()).encode(), 0)
        yield
    finally:
        os.close(fd)


def _team(ctx: Any, model: Any) -> dict[str, Any]:
    """``run``'s team, its folder held."""
    found = worktree.recorded(ctx.workdir)
    if found is None:
        raise ValueError("team_build: the team builds on a run's worktree (a design run on a "
                         "target repository), and this run has none")
    brief, command, rubric, tests = found_inputs = inputs(ctx)
    as_shown(ctx, found_inputs)
    try:
        knob = {name: whole(ctx.knob(name, default), name, 0 if name == "team_seed" else 1,
                            MAX_AGENTS if name == "team_agents" else None, kind="knob")
                for name, default in KNOBS.items()}
    except ValueError as exc:
        raise ValueError(f"team_build: {exc}") from exc
    shape = team_shape({"agents": knob["team_agents"]})
    # What this visit runs with, in the op's folder (which this write makes).
    ctx.write_json(f"{FOLDER}/{INPUTS}", {**shown(found_inputs),
                                          "new_tests": list(tests.added), "knobs": knob})
    folder = ctx.path(FOLDER)
    store = Store.opened(folder / STORE, Path(found.target))
    seed = store.resolve(found.head)
    key = {"seed": seed, **shown(found_inputs)}
    ledger = Ledger(ctx.workdir)
    envelope = Envelope(min(knob["team_time_s"], MOST_TIME_S),
                        ctx.budget)

    def team(attached: bool = True) -> TeamDriver:
        """The team over the op's folder as it is, its workspace and grader attached."""
        driver = TeamDriver(model=model, state=folder / STATE, envelope=envelope,
                            cap=knob["team_builds"], grade_s=knob["team_grade_s"],
                            ledger=ledger, key=key)
        if not attached:
            return driver
        trace = TraceRecorder(folder / TRACE)
        workspace: GitWorkspace
        grader = CommandGrader(store, command, folder=folder / CHECKS, outside=ctx.workdir,
                               timeout_s=driver.grade_timeout,
                               change_of=lambda candidate: workspace.change(candidate),
                               rubric=rubric, model=model, context=brief, trace=trace,
                               tests=tests)
        workspace = GitWorkspace(store, Problem(brief, command, store.files(seed), tests),
                                 outside=ctx.workdir, output_of=grader.output, ledger=ledger)
        driver.attach(workspace, grader, trace)
        return driver

    why = seal_refusal(model)
    if why:
        raise ValueError(f"team_build: {why}")
    driver = team(attached=False)
    # The state file is read back only when it is this team's, and loads back whole; any
    # other is set aside, never trusted, and a fresh team starts, saying so.
    saved, unusable = driver.saved(), driver.unusable
    if saved is not None:
        driver = team()
        try:
            driver.load(saved)
        except ValueError as exc:
            saved, unusable = None, f"its state file did not load back: {exc}"
    # What a stop did to the team, for the op's summary (``summary.RESUMED``).
    resume = "resumed" if saved is not None else ""
    if saved is None:
        from refactory_dsh.front_end import APPROVAL

        place = _set_aside(folder)
        driver = team()
        driver.begin(knob["team_seed"], shape, after=APPROVAL)
        if place is not None:
            driver.restarted = restarted(ctx, place, unusable)
            driver._log(f"team_build: {driver.restarted['said']}")
            resume = "restarted"
    stop = driver.run(driver.workspace.start(seed) if not driver.started else None)
    return deliver(ctx, driver, stop, resume=resume)


def restarted(ctx: Any, place: Path, why: str) -> dict[str, Any]:
    """What a team that starts afresh says of the earlier team's work, set aside in
    ``place`` (the op's ``earlier/<n>/``) because of ``why`` (empty for an earlier team's
    other key: a later visit, on a new attempt): where it is, and what the run had spent
    when the new team started, as its ledger has it."""
    where = place.relative_to(ctx.workdir).as_posix() if place.is_relative_to(ctx.workdir) \
        else str(place)
    cost = None
    if ctx.budget is not None:
        try:
            cost = ctx.budget.snapshot().get("estimated_cost_usd")
        except (OSError, ValueError):
            cost = None
    spent = (f"about ${cost:.2f} already spent on this run" if isinstance(cost, (int, float))
             else "what it spent is in the run's ledger")
    said = (f"the team's earlier work was set aside under {where}"
            f"{f' ({why})' if why else ''}; the team restarts ({spent})")
    return {"set_aside": where, "why": why, "spent_usd": cost, "said": said}


class Inputs(NamedTuple):
    """What the team builds from: the ``brief``, the test ``command``, the judge's
    ``rubric`` (empty without one) and the grader's ``tests``, the approved new ones
    among them."""

    brief: str
    command: str
    rubric: str
    tests: ApprovedTests


def run_request(ctx: Any) -> dict[str, Any]:
    """The run's ``brief.json`` -- the person's request (``brief``) and its ``check`` -- or
    an empty one when the run has none."""
    found = ctx.read_json("brief.json", {}) if ctx.exists("brief.json") else {}
    return found if isinstance(found, dict) else {}


def inputs(ctx: Any) -> Inputs:
    """The team's inputs: the design step's (``BRIEF``, ``GRADER``, ``NEW_TESTS``), or the
    run's own (see the module docstring). A ``ValueError`` when the brief or the command is
    missing, or the grader's file or an approved new test is not what it should be."""
    run_brief = run_request(ctx)
    if ctx.exists(BRIEF):
        brief = ctx.read_text(BRIEF).strip()
    else:
        brief = str(run_brief.get("brief") or "").strip()
        if brief and ctx.exists("design.md"):
            design = ctx.read_text("design.md").strip()
            brief += f"\n\nThe approved design:\n\n{clip(design, DESIGN_CHARS)}" if design else ""
    grader: Any = {}
    if ctx.exists(GRADER):
        try:
            grader = json.loads(ctx.read_text(GRADER))
        except ValueError as exc:
            raise ValueError(f"team_build: {GRADER} is not JSON: {exc}") from exc
        named = grader.get("tests", []) if isinstance(grader, dict) else None
        if not isinstance(grader, dict) or not isinstance(grader.get("command", ""), str) or \
                not isinstance(grader.get("rubric", ""), str) or not isinstance(named, list) \
                or not all(isinstance(path, str) for path in named):
            raise ValueError(f"team_build: {GRADER} is an object with a \"command\" (a text) "
                             f"and, optionally, a \"rubric\" (a text) and \"tests\" (a list of "
                             f"paths); not {grader!r}"[:500])
    command = str(grader.get("command") or ctx.facts.get("check") or run_brief.get("check")
                  or "").strip()
    rubric = str(grader.get("rubric") or "").strip()
    try:
        tests = ApprovedTests(grader.get("tests") or ())
    except ValueError as exc:
        raise ValueError(f"team_build: {GRADER}: {exc}") from exc
    try:
        tests = ApprovedTests(tests.named, new_tests(ctx))
    except ValueError as exc:
        raise ValueError(f"team_build: {NEW_TESTS}: {exc}") from exc
    if not brief:
        raise ValueError(f"team_build: the team needs a brief ({BRIEF}, or the run's "
                         "brief.json), and the run has none")
    if not command:
        raise ValueError(f"team_build: the team's grader runs a test command ({GRADER}, or the "
                         "run's --check), and the run has none")
    return Inputs(brief, command, rubric, tests)


def new_tests(ctx: Any) -> dict[str, str]:
    """The approved new tests: each file under ``NEW_TESTS``, by its path beneath it (its
    path in the repository), with its text; Python's caches and Finder's ``.DS_Store``
    left out. A ``ValueError`` for a link or a file that is not UTF-8 text."""
    folder = ctx.path(NEW_TESTS)
    if not folder.exists() and not folder.is_symlink():
        return {}
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("it is a folder of test files, not a link or a file")
    found: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.is_symlink():
            raise ValueError(f"{name} is a symbolic link; an approved test is a text file")
        if not path.is_file() or path.name in SKIPPED or SKIPPED & set(path.parts):
            continue
        try:
            found[name] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{name} is not UTF-8 text; an approved test is a text "
                             "file") from None
    return found


def deliver(ctx: Any, driver: TeamDriver, stop: BaseException | None, *,
            resume: str = "") -> dict[str, Any]:
    """The winner's change into ``emit.txt`` -- or, with none, the best attempt's -- and the
    facts (see the module docstring); with no build graded, an empty emission
    (``unchanged``), or the budget's stop as it is. ``resume``: what a stop did to the team,
    when one did (``summary.RESUMED``); a restarted team's facts and line also carry what
    it set aside (``restarted``)."""
    resumed = {**({"resume": resume} if resume else {}),
               **({"restarted": driver.restarted} if driver.restarted else {})}
    grader, workspace = driver.grader, driver.workspace
    winner = grader.winner
    kept = winner or grader.attempt
    seed = grader.graded.get(SEED) or {}
    dropped = not_carried(ctx.path(FOLDER) / TRACE)
    lost = (f"; {dropped} file{'' if dropped == 1 else 's'} the builds left not carried "
            "(stashed, or ignored by git: see the board)" if dropped else "")
    on = {"judged_on": "rubric" if grader.rubric else "brief"}
    graded = {"graded_by": grader.graded_by,
              **({"judge_because": grader.because, "tests_could_not_grade": grader.reason, **on}
                 if grader.graded_by == "judge" else on if grader.graded_by == "pass_fail"
                 else {})}
    if kept is None:
        if stop is not None:
            raise stop
        return unchanged(ctx, driver, why=driver.failure or driver.halted, lost=lost,
                         not_carried=dropped, **graded, **resumed)
    ctx.write_text(EMIT_FILE, workspace.emission(kept))
    won = grader.graded[kept]
    result = {"winner": kept, "beat_seed": winner is not None, **graded,
              "commit": workspace.commits[kept], "test": won["test"], "how": won["how"],
              "seed_test": seed.get("test"), "graded": len(grader.graded) - 1,
              "judged": grader.rounds, "stopped_by": driver.halted, "tasks": driver.task,
              "not_carried": dropped, **resumed}
    driver.decide("emitted", **result)
    scores = (f"test score {won['test']:.3g} against the starting project's "
              f"{float(seed.get('test') or 0):.3g}")
    if winner is None:
        floor = "as many" if grader.graded_by == "judge" else "more"
        print(f"refactory: run warning: no build passed {floor} tests than the starting "
              f"project; the team's best attempt, candidate {kept} ({scores}), goes on to "
              "design's checks and reviews", file=sys.stderr, flush=True)
    said = (f"team: {'candidate' if winner else 'best attempt, candidate'} {kept} ({scores}"
            f"{', chosen by the judge' if grader.graded_by != 'tests' and winner else ''}) "
            f"after {result['graded']} builds graded; stopped by "
            f"{driver.halted or 'nothing'}{lost}{_earlier(driver)}")
    return {"emit": said, "team_build": result, **summary.facts(result, seed=seed, winner=won)}


def unchanged(ctx: Any, driver: TeamDriver, *, why: str, lost: str,
              **more: Any) -> dict[str, Any]:
    """No build of the team made a usable change (every one empty or refused): an empty
    emission, so design's build loop goes on from the project as it was (see the module
    docstring); the facts say so, the team's trace records it, and a run warning -- fixed
    phrases and the count of builds alone (``summary.unchanged``) -- puts it in the run's
    end. The search stopped on ``why``."""
    ctx.write_text(EMIT_FILE, "")
    result = {"winner": None, "unchanged": True, "graded": 0,
              "builds": builds_tried(ctx.path(FOLDER) / TRACE), "stopped_by": driver.halted,
              "tasks": driver.task, **more}
    driver.decide("unchanged", **result)
    said = summary.unchanged(result["builds"])
    print(f"refactory: run warning: {said}", file=sys.stderr, flush=True)
    return {"emit": f"team: {said}; the search stopped on {why or 'nothing'}{lost}"
                    f"{_earlier(driver)}",
            "team_build": result, **summary.facts(result, seed=driver.grader.graded.get(SEED))}


def _earlier(driver: TeamDriver) -> str:
    """What a restarted team says of the earlier team's work it set aside
    (``restarted``), for the end of the op's line; empty for a team that did not restart."""
    return f"; {driver.restarted['said']}" if driver.restarted else ""


def builds_tried(trace: Path) -> int:
    """How many build tasks of this visit ``trace`` records a decision for, whatever came of
    them."""
    return sum(1 for entry in _decisions(trace) if entry.get("stage") == "build")


def _decisions(trace: Path) -> list[dict[str, Any]]:
    """The decisions in ``trace``, a line a killed run left half written skipped."""
    found = []
    for line in trace.read_text().splitlines() if trace.is_file() else ():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("type") == "decision":
            found.append(entry)
    return found


def not_carried(trace: Path) -> int:
    """How many files the builds of this visit left that their read-backs did not carry:
    the ``dropped`` its build decisions in ``trace`` name."""
    return sum(len(entry.get("dropped") or ()) for entry in _decisions(trace))


def _set_aside(folder: Path) -> Path | None:
    """An earlier visit's state, trace and gradings moved under ``EARLIER/<n>/``, so a
    fresh team's trace numbers its tasks alone; where they went, or None when there were
    none."""
    kept = [folder / name for name in (STATE, TRACE, CHECKS) if (folder / name).exists()]
    if not kept:
        return None
    number = 1
    while (folder / EARLIER / str(number)).exists():
        number += 1
    place = folder / EARLIER / str(number)
    place.mkdir(parents=True)
    for path in kept:
        os.replace(path, place / path.name)
    return place


def shown(found: Inputs) -> dict[str, Any]:
    """What the team builds from, by digest: what the strategy gate's card records
    (``APPROVED``), what the op's ``inputs.json`` and its state's key carry, and what
    every later attempt's approved new tests are held to (``new_test_sha256``, each one's
    digest by its path in the repository; ``held_tests``)."""
    brief, command, rubric, tests = found
    return {"brief_sha256": digest(brief), "command": command,
            "rubric_sha256": digest(rubric) if rubric else "", "tests": list(tests.named),
            "new_tests_sha256": _added_digest(tests),
            "new_test_sha256": {path: digest(text) for path, text in tests.added.items()}}


#: What each of ``shown``'s entries is, to a person.
SHOWN = {"brief_sha256": "the team's brief", "command": "the test command",
         "rubric_sha256": "the rubric", "tests": "the grader's test paths",
         "new_tests_sha256": f"the approved new tests ({NEW_TESTS})"}


def as_shown(ctx: Any, found: Inputs) -> None:
    """Refuse ``found`` -- the files the op builds from -- unless they are what the
    strategy gate's card recorded it showed (see the module docstring); with no record and
    no answer at the gate (the op run outside the mode's graph), there is nothing to hold
    them to."""
    from refactory_dsh.front_end import APPROVAL

    if not ctx.exists(APPROVED):
        if APPROVAL in Ledger(ctx.workdir).verdicts():
            raise ValueError(f"team_build: the strategy gate has answered, but its record of the "
                             f"team's files it showed ({APPROVED}) is gone, so what the person "
                             "approved cannot be told from what the team would build from")
        return
    try:
        recorded = json.loads(ctx.read_text(APPROVED))
    except ValueError as exc:
        raise ValueError(f"team_build: {APPROVED} cannot be read: {exc}") from exc
    now = shown(found)
    changed = [SHOWN[name] for name in SHOWN if not isinstance(recorded, dict)
               or recorded.get(name) != now[name]]
    if changed:
        raise ValueError(f"team_build: {', '.join(changed)} changed since the strategy gate "
                         "showed them, and the person's verdict covers what it showed, so the "
                         "team does not build from anything else; ask for the design again "
                         "to have the gate show these")


def digest(text: str) -> str:
    """An approved file's digest, as ``shown`` records it: its text's, as UTF-8."""
    return hashlib.sha256(text.encode()).hexdigest()



def _added_digest(tests: ApprovedTests) -> str:
    """The approved new tests' digest, their paths and texts; empty without any."""
    return digest(json.dumps(tests.added, sort_keys=True)) if tests.added else ""
