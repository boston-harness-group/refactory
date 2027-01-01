"""``team_design/design``: design, with a team building the first attempt from a brief and
a grader the person approves (akashgit/refactory#15).

The mode is design (``refactory_dsh.design.DesignMode``), its graph changed in four places
and nowhere else, so its front end, its gates, its build loop after the first attempt and
its delivery are design's:

- **The team's files, approved with the design.** The design step (``front_end
  .DESIGN_STEP``), the last step before the strategy gate on every path to it (the
  strategy's, a refine's and a document-only change's), also writes the team's brief
  (``team/brief.md``), its grader (``team/grader.json``: ``{"command", "rubric",
  "tests"}``) and, when the repository's tests cannot show the brief's change, new tests
  under ``team/tests/`` (the names the ``team_build`` op reads, ``ops.BRIEF``,
  ``ops.GRADER`` and ``ops.NEW_TESTS``). All three are among the strategy gate's reads, so
  a verdict is bound to their hash as to the design's (``steering.Ledger.review``, a
  folder by each file in it): a file changed after the person answered asks again.
  ``show_team`` (``gate_ops.py``) puts them on the gate's card, as the op will read them.
  The tests' folder is not among the design step's declared writes, since it is optional
  and a declared write is an output the step must deliver: ``show_team`` declares it, and
  makes it empty when the step wrote none.
- **The first attempt is the team's.** ``route_build`` (``gate_ops.py``) sends the first
  arrival at the builder to the ``team_build`` op (``ops.py``), which writes into
  ``emit.txt``, as the builder would, the change of the build it keeps -- its winner, by
  the tests or by the judge when the tests cannot grade the builds, or its best attempt
  when no build beat the starting project -- or an empty emission when no build made a
  usable change; ``materialise`` takes it from there as it takes the builder's. The
  starting project may be empty or nearly so: the team builds from scratch as readily.
  Every later arrival -- a send-back, a fix-up -- goes to design's builder, as in design.
- **The approved tests stay approved.** ``hold_approved_tests`` (``held_tests.py``), after
  every materialise, puts back, byte for byte, any approved new test a later round's
  attempt changed or deleted, amends it into that attempt, saves that round's version in
  the run and names it (``approved_tests_restored``), so the check, the reviews and the
  delivery carry the tests the person approved; the new tests a round wrote into one are
  moved to a new file beside it, amended into the same attempt, when they pass on their
  own and change no approved test's outcome (``added_tests.py``); an attempt that leaves
  them as approved is untouched. The design step is asked to write in design.md, which the
  builder reads, that the approved test files are fixed and new tests go in new files
  (``FIXED_TESTS_LINE``).
- **The team's knobs**, which only the op and the card read (``build()`` is the same
  graph whatever their values): ``team_agents``, ``team_builds``, ``team_time_s``, ``team_grade_s`` (the
  wall of one grading, where design's ``check_timeout_s`` is an inactivity limit) and
  ``team_seed``. The op's node declares none of design's, so lowering gives it the default
  timeout of an op (``lowering.DEFAULT_COMMAND_TIMEOUT_S``), which the op's envelope stays
  under.

A person runs it as design with the mode named: ``refactory design "<brief>" --check
"<command>" --mode team_design/design`` (``cli.py``), with design's flags. It builds only
in a worktree (``needs_worktree``), so ``--no-worktree`` and ``--source-project`` are
refused at once, and a machine or route that cannot seal a build session is refused
before the run directory exists (``start_refusal``). An up-front ``--approve
gate_strategy=...`` is taken, with a warning that it approves the team's grader and tests
unseen (``approved_unseen``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from refactory_dsh.design import DesignMode
from refactory_dsh.front_end import APPROVAL, DESIGN_STEP
from refactory_dsh.nn import Edge, Graph, Knob, Node

from refactory_packages.team.scheduler import MAX_AGENTS
from refactory_packages.team_design import held_tests, ops
from refactory_packages.team_design.preflight import seal_refusal

GATE_OPS = "refactory_packages.team_design.gate_ops"
#: The node that puts the team's files on the strategy gate's card.
SHOW = "show_team"
#: The gate that sends the first attempt to the team and every later one to the builder.
ROUTE = "route_build"
#: The team's node.
TEAM = "team_build"
#: The builder, design's.
BUILDER = "emit"
#: Design's node that commits each attempt, the team's emission as the builder's, and the
#: node after it that holds the approved new tests to what the person approved.
MATERIALISE = "materialise"
HOLD = "hold_approved_tests"

#: The line the design step writes in design.md's Tests section when it writes approved
#: new tests, each named by its path in the repository: design's builder, which makes every
#: attempt after the team's, reads design.md, and the hold puts back any change to an
#: approved test file (``held_tests``).
FIXED_TESTS_LINE = "Approved tests at {paths} are fixed; add any new tests in new files."

#: What the design step is also asked for: the team's files.
TEAM_FILES = (
    "\n\n## The team's brief, grader and tests\n"
    "A team of agents builds the first attempt, from files you write beside the design; the "
    "person approves them with it.\n"
    f"- `{ops.BRIEF}`: what the team builds, in a few short paragraphs: the brief, the "
    "decisions of the design a builder needs and what is out of scope. The builders read "
    "it and the code, never design.md. The brief must not tell the team to add, change or "
    "delete a test file: builders cannot.\n"
    f"- `{ops.GRADER}`: `{{\"command\": \"...\", \"rubric\": \"...\", \"tests\": [...]}}`. "
    "`command` grades a build: a shell command run from the repository's root in a clone of "
    "the build, with no network, whose tests' pass fraction is the build's score; it runs "
    "the tests the brief needs (the check, `{{check}}`, unless that cannot grade a build). "
    "Every build is graded with the repository's own test files and test runner "
    "configuration, whatever it changes in them: files named like tests (test*.py, "
    "*_test.py, *_spec.rb, ...), files under a test, tests, spec or testdata folder, "
    "conftest.py, and what a test runner reads (pytest.ini, tox.ini, setup.cfg, "
    "pyproject.toml, package.json, a Makefile, jest.config.*, ...); `tests`, optional, lists "
    "more of them, files or folders from the repository's root. `rubric`, optional, is how a "
    "judge ranks builds whose tests tie: "
    "what a better build does that the tests cannot show. The builders never see the "
    "rubric.\n"
    f"- `{ops.NEW_TESTS}`, optional: new tests the brief's change must pass, each at its "
    f"path in the repository beneath that folder (`{ops.NEW_TESTS}tests/test_feature.py` is "
    "`tests/test_feature.py`), each a test file by the rule above. Every build is graded "
    "with them laid over the repository's tests, and the winner's change carries them. "
    "Builders cannot add or change test files: a build's changes to them are set aside from "
    "its grading and from the delivered change. So every test the person's request asks for "
    f"is written here, under `{ops.NEW_TESTS}`, as an approved new test, or no build will "
    "write it and the delivery will carry none. "
    "Write them too when the repository's tests already pass, or do not test what the brief "
    "asks for: a build is scored only by what the tests show, so tests that fail now and "
    "pass once the brief is met give the team its aim. Without them or a rubric, when the "
    "repository's tests already pass or there are none, a judge compares the builds on the "
    "brief instead, a weaker signal than tests. The repository may be empty or nearly so: "
    "the team builds from scratch as readily, graded by the new tests you write here. "
    "Write each new test as a "
    "`def test_...` function or a `test...` method of a test class at the top level of its "
    "file, never parametrized or generated (no `@pytest.mark.parametrize`, fixture `params`, "
    "`pytest_generate_tests`, `load_tests`, or `subTest` under pytest): the team names every "
    "test from the file before any build runs, and tests it cannot name leave the builds to "
    "a judge.\n"
    "- When you write approved new tests, end design.md's `## Tests` section with this line, "
    "naming each one by its path in the repository: `"
    + FIXED_TESTS_LINE.format(paths="<path>, <path>") + "` Every later attempt is built "
    "from design.md, and an approved test file is put back as approved whatever an attempt "
    "changes in it: a test added to one is not delivered, a new test file beside it is.\n"
)


class TeamDesignMode(DesignMode):
    """Design, with the first attempt built by a team (see the module docstring)."""

    description = ("design, emit and check a software artifact from a brief, with a team "
                   "building the first attempt from a brief and a grader the person approves")
    #: The team builds on the run's worktree: its seed is the worktree's attempt.
    needs_worktree = True

    def start_refusal(self, model: Any) -> str:
        """A run with its worktree turned off, or on a machine or route that cannot seal a
        build session (``preflight.seal_refusal``), is refused before it starts: the team
        would refuse it only after the paid research and design and the person's
        approval."""
        if self.values().get("worktree") in (False, 0, "0", "false"):
            return (f"team_design/{self.name} builds in a worktree of the "
                    "target repository, so it takes no --no-worktree (worktree=0)")
        why = seal_refusal(model)
        if why:
            return (f"team_design/{self.name} cannot run here: {why}. Run "
                    "plain `refactory design` (without --mode) instead, or fix the seal or "
                    "route first")
        return ""

    def approved_unseen(self) -> str:
        return (f"--approve gate_strategy=... approves the team's grader and tests "
                f"({ops.GRADER}, {ops.NEW_TESTS}) before anyone has seen them, and they "
                "decide which build wins. To read them first, start without it: the run "
                "stops at the strategy gate's card (with --headless, `refactory steer --run "
                "<run> --gates` prints the card; answer with --verdict gate_strategy=proceed)")

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        return {
            **super().declare(),
            "team_agents": Knob(ops.KNOBS["team_agents"], "int", lo=1, hi=MAX_AGENTS,
                                description="how many agents of the team work at once"),
            "team_builds": Knob(ops.KNOBS["team_builds"], "int", lo=1, hi=100,
                                description="the most builds the team's grader scores"),
            "team_time_s": Knob(ops.KNOBS["team_time_s"], "int", lo=60, hi=ops.MOST_TIME_S,
                                description="the team's time envelope, in seconds, at most "
                                            "its op's timeout less a margin for the work "
                                            "in flight"),
            "team_grade_s": Knob(ops.KNOBS["team_grade_s"], "int", lo=10, hi=1800,
                                 description="the most one grading runs, in seconds: the "
                                             "test command on one candidate, ended at this "
                                             "wall whatever it prints"),
            # Frozen, as loop_mode's seed is, and with no upper bound: the search lists an
            # int knob's alternatives one by one, so a bound of 2**31 - 1 made that list two
            # billion values long. A person still sets it with --knob team_seed=N.
            "team_seed": Knob(ops.KNOBS["team_seed"], "int", lo=0, frozen=True,
                              description="the seed of the team's draws; frozen, so a score "
                                          "measures the team rather than the draw"),
        }

    def build(self) -> Graph:
        graph = super().build()
        design = graph.nodes[DESIGN_STEP]
        graph.nodes[DESIGN_STEP] = replace(
            design, prompt_template=design.prompt_template + TEAM_FILES,
            writes=(*design.writes, ops.BRIEF, ops.GRADER))
        gate = graph.nodes[APPROVAL]
        graph.nodes[APPROVAL] = replace(
            gate, reads=(*gate.reads, ops.BRIEF, ops.GRADER, ops.NEW_TESTS, ops.APPROVED),
            notes=gate.notes.replace("{{design_card}}\n\n",
                                     "{{design_card}}\n\n{{team_card}}\n\n", 1))
        graph.add(Node(
            SHOW, "op", call=f"{GATE_OPS}:show_team",
            reads=("brief.json", "design.md", ops.BRIEF, ops.GRADER, ops.NEW_TESTS),
            writes=(ops.NEW_TESTS, ops.APPROVED), produces=("team_card",),
            knobs=("team_grade_s",),
            notes="put the team's brief, grader and new tests on the strategy gate's card, "
                  "as the team will read them, and how its builds will be compared",
        ))
        graph.add(Node(
            ROUTE, "gate", evaluator=f"{GATE_OPS}:route_build",
            notes="send the first attempt to the team and every later one to the builder",
        ))
        graph.add(Node(
            TEAM, "op", call=f"{ops.__name__}:team_build",
            reads=ops.READS, writes=ops.WRITES, produces=ops.PRODUCES,
            knobs=tuple(ops.KNOBS),
            notes="a team of agents builds the first attempt, each build sealed in a clone of "
                  "its own, graded by the approved test command, or by a judge when the tests "
                  "cannot grade the builds; the kept build's change is the emission",
        ))
        graph.add(Node(
            HOLD, "op", call=f"{held_tests.__name__}:hold_approved_tests",
            reads=(ops.NEW_TESTS, ops.APPROVED), writes=held_tests.WRITES,
            produces=held_tests.PRODUCES,
            notes="put back, byte for byte, any approved new test this attempt changed or "
                  "deleted, amended into the attempt, and name it",
        ))
        # The strategy gate is reached through the card; the builder through the route;
        # every attempt materialise commits goes on through the approved tests' hold.
        graph.edges = [
            Edge(e.source, SHOW, e.condition) if e.target == APPROVAL
            else Edge(e.source, ROUTE, e.condition)
            if e.target == BUILDER and e.source != "prepare_check"
            else Edge(HOLD, e.target, e.condition) if e.source == MATERIALISE else e
            for e in graph.edges]
        graph.connect(SHOW, APPROVAL)
        graph.connect(ROUTE, TEAM, condition="team")
        graph.connect(ROUTE, BUILDER, condition="proceed")
        graph.connect(TEAM, MATERIALISE)
        graph.connect(MATERIALISE, HOLD)
        return graph
