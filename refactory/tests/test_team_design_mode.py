"""``team_design/design`` (akashgit/refactory#15): design, with a team building the first
attempt from a brief and a grader the person approves at the strategy gate.

No model is reached: design's own agents answer from ``tests_support``'s script, in the
walker's process; the team's calls, which the ``team_build`` op makes from a child process
on its own client, reach ``team_design_dsh.py`` as that client's DSH (``DSH_CLI``), and the
support's ``no_real_model`` guard removes the route's credentials and checks no real worker
ran.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import steering
from refactory_dsh.design import DesignMode
from refactory_dsh.front_end import APPROVAL, DESIGN_STEP
from refactory_dsh.nn import validate_state
from refactory_dsh.nn.knob import Knob
from refactory_packages.team_design import gate_ops, ops
from refactory_packages.team_design import held_tests
from refactory_packages.team_design.design import (BUILDER, FIXED_TESTS_LINE, HOLD, MATERIALISE,
                                                   ROUTE, SHOW, TEAM, TEAM_FILES, TeamDesignMode)
from tests_support import DESIGN_DOC_ANSWER, RESEARCH_ANSWER, REVIEW_ANSWERS, FakeModel, render

from _team_design_support import *  # noqa: F403
from _team_design_support import COMMAND, FIXED, SEED_CALC, SUB, SUB_TEST, TESTS, git, make_run

#: A design run plans its delivery by asking gh for its login, so it asks the fake.
pytestmark = pytest.mark.usefixtures("fake_gh")

TEAM_BRIEF = "Make add and mul in calc.py add and multiply; leave test_calc.py as it is."
GRADER = {"command": COMMAND, "rubric": "PRIVATE-RUBRIC: prefer the smaller change."}
NOTE = "STEER-NOTE: keep calc.py free of imports."


@pytest.fixture
def target(tmp_path: Path) -> Path:
    """A person's checkout: a calculator whose two tests fail."""
    repo = tmp_path / "target"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "calc.py").write_text(SEED_CALC)
    (repo / "test_calc.py").write_text(TESTS)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "a calculator")
    return repo


class Designer(FakeModel):
    """Design's agents, scripted: its design step also writes the team's two files, as the
    prompt asks (``TEAM_FILES``)."""

    def __init__(self, answers: list[str], grader: dict[str, str] | None = None,
                 tests: dict[str, str] | None = None) -> None:
        super().__init__(answers)
        self.grader = dict(grader or GRADER)
        self.tests = dict(tests or {})

    def complete(self, prompt: str, *, workdir: object = None, **kwargs: Any) -> str:
        if TEAM_FILES.strip().splitlines()[0] in prompt and workdir is not None:
            team = Path(str(workdir)) / "team"
            team.mkdir(parents=True, exist_ok=True)
            (team / "brief.md").write_text(TEAM_BRIEF + "\n")
            (team / "grader.json").write_text(json.dumps(self.grader))
            for path, text in self.tests.items():
                (team / "tests" / path).parent.mkdir(parents=True, exist_ok=True)
                (team / "tests" / path).write_text(text)
        return super().complete(prompt, workdir=workdir, **kwargs)


#: The team's model, scripted, as the op's own client starts it (``DSH_CLI``).
FAKE_DSH = Path(__file__).resolve().parent / "team_design_dsh.py"


@pytest.fixture
def fake_dsh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the op's model client at ``team_design_dsh.py`` (``DSH_CLI``, which the
    walker's op child inherits); returns a function that does so, given the steering note
    the first build adds to ``run``'s ledger, and gives the log of the team's calls."""
    folder = tmp_path / "fake-dsh"
    folder.mkdir()
    log = folder / "calls.jsonl"

    def point(note: str = "", run: Path | None = None, *, idle: bool = False) -> Path:
        exports = [f'export FAKE_TEAM_LOG="{log}"', *(["export FAKE_TEAM_IDLE=1"] if idle else [])]
        if note and run is not None:
            exports += [f'export FAKE_TEAM_NOTE="{note}"', f'export FAKE_TEAM_RUN="{run}"']
        launcher = folder / "dsh"
        launcher.write_text("#!/bin/sh\n" + "\n".join(exports)
                            + f'\nexec "{sys.executable}" "{FAKE_DSH}" "$@"\n')
        launcher.chmod(0o755)
        monkeypatch.setenv("DSH_CLI", str(launcher))
        return log
    return point


def _calls(log: Path, node: str = "") -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [row for row in rows if not node or row["node"] == node]


def _task(target: Path, **more: str) -> dict[str, str]:
    return {"name": "calc", "brief": "Make the calculator add and multiply.", "check": COMMAND,
            "target": str(target), "pr": "0", **more}


AFTER_GATE = [*REVIEW_ANSWERS[:2], REVIEW_ANSWERS[2]]


def _mode(**knobs: int) -> TeamDesignMode:
    """The mode with some of its knobs set, as a person sets them for a run (``--knob``)."""
    mode = TeamDesignMode()
    state = mode.state_dict()
    for name, value in knobs.items():
        state["knobs"][name]["value"] = value
    mode.load_state_dict(state)
    return mode


# ── the graph ─────────────────────────────────────────────────────────────


def test_the_design_step_is_told_builders_cannot_write_tests_so_it_must():
    """A build's changes to test files are set aside from its grading and from the
    delivered change, so the design step's prompt says so plainly: every test the
    person's request asks for is written under team/tests/ as an approved test, and the
    brief never tells the team to edit a test file."""
    graph = TeamDesignMode().graph()
    prompt = graph.nodes[DESIGN_STEP].prompt_template
    for said in (
            "The brief must not tell the team to add, change or delete a test file: builders "
            "cannot.",
            "Builders cannot add or change test files: a build's changes to them are set aside "
            "from its grading and from the delivered change.",
            f"So every test the person's request asks for is written here, under "
            f"`{ops.NEW_TESTS}`, as an approved new test"):
        assert said in TEAM_FILES and said in prompt, said


def test_the_design_step_is_asked_to_say_in_design_md_that_the_approved_tests_are_fixed():
    """Design's builder makes every attempt after the team's and reads design.md, so the
    design step is asked to end its Tests section with the line naming the approved test
    files as fixed and sending new tests to new files; the builder's node reads design.md."""
    graph = TeamDesignMode().graph()
    line = FIXED_TESTS_LINE.format(paths="<path>, <path>")
    asked = f"end design.md's `## Tests` section with this line, naming each one by its path"
    assert asked in TEAM_FILES and f"`{line}`" in TEAM_FILES
    assert TEAM_FILES in graph.nodes[DESIGN_STEP].prompt_template
    assert "design.md" in graph.nodes[BUILDER].reads


def test_the_design_step_writes_new_tests_whose_ids_their_file_shows():
    """The team names every approved test from its file before any build
    (``declared_tests``), so the design step is told to write tests that way, never
    parametrized or generated."""
    tail = TEAM_FILES.split(f"`{ops.NEW_TESTS}`, optional", 1)[1]
    assert "the team names every test from the file before any build runs" in tail
    assert all(construct in tail for construct in (
        "@pytest.mark.parametrize", "params", "pytest_generate_tests", "load_tests",
        "subTest"))


def test_the_mode_is_design_s_graph_with_the_team_s_files_gate_reads_and_first_build():
    """The variant's graph is valid and design's but for: the design step's prompt and
    writes, the gate's reads and card, the card's node before the gate, the route before
    the builder, the team's node, on to materialise as the builder is -- never to the
    builder -- the approved tests' hold after materialise, and the team's knobs. Design's
    own graph is unchanged (its lowering snapshot, ``test_lowering_smoke``, holds it byte
    for byte)."""
    mode, design = TeamDesignMode(), DesignMode()
    assert validate_state(mode.state_dict()) == []
    graph, base = mode.graph(), design.graph()
    assert set(graph.nodes) - set(base.nodes) == {SHOW, ROUTE, TEAM, HOLD}
    assert [(e.target, e.condition) for e in graph.out_edges(MATERIALISE)] == [(HOLD, None)]
    assert [(e.target, e.condition) for e in graph.out_edges(HOLD)] == [
        (e.target, e.condition) for e in base.out_edges(MATERIALISE)]
    hold = graph.nodes[HOLD]
    assert (hold.reads, hold.writes, hold.produces) == (
        (ops.NEW_TESTS, ops.APPROVED), held_tests.WRITES, held_tests.PRODUCES)
    changed = {name for name in base.nodes if graph.nodes[name] != base.nodes[name]}
    assert changed == {DESIGN_STEP, APPROVAL}
    prompt = base.nodes[DESIGN_STEP].prompt_template
    assert graph.nodes[DESIGN_STEP].prompt_template == prompt + TEAM_FILES
    assert graph.nodes[DESIGN_STEP].writes[-2:] == (ops.BRIEF, ops.GRADER)
    assert graph.nodes[APPROVAL].reads == (*base.nodes[APPROVAL].reads, ops.BRIEF, ops.GRADER,
                                           ops.NEW_TESTS, ops.APPROVED)
    assert ops.NEW_TESTS not in graph.nodes[DESIGN_STEP].writes, "optional for the step"
    assert graph.nodes[SHOW].writes == (ops.NEW_TESTS, ops.APPROVED)
    assert graph.nodes[SHOW].knobs == ("team_grade_s",), "the card grades the seed"
    assert ops.NEW_TESTS in ops.READS and ops.APPROVED in ops.READS
    assert "{{team_card}}" in graph.nodes[APPROVAL].notes
    assert [(e.source, e.condition) for e in graph.in_edges(APPROVAL)] == [(SHOW, None)]
    assert sorted((e.source, e.condition) for e in graph.in_edges(ROUTE)) == [
        ("pick_corrections", "skip"), ("show_corrections", None)]
    assert sorted((e.target, e.condition) for e in graph.out_edges(ROUTE)) == [
        (BUILDER, "proceed"), (TEAM, "team")]
    assert sorted((e.source, e.condition) for e in graph.in_edges(BUILDER)) == [
        ("prepare_check", "fixup"), (ROUTE, "proceed")]
    assert [(e.target, e.condition) for e in graph.out_edges(TEAM)] == [("materialise", None)]
    node = graph.nodes[TEAM]
    assert (node.reads, node.writes, node.produces, node.knobs) == (
        ops.READS, ops.WRITES, ops.PRODUCES, tuple(ops.KNOBS))
    knobs = mode.parameters()
    assert set(knobs) - set(design.parameters()) == {"team_agents", "team_builds", "team_time_s",
                                                    "team_grade_s", "team_seed"}
    assert {name: knobs[name].default for name in ops.KNOBS} == ops.KNOBS
    # build() is pure: the team's knobs change no part of the graph.
    other = TeamDesignMode()
    state = other.state_dict()
    state["knobs"]["team_agents"]["value"] = 2
    other.load_state_dict(state)
    assert other.graph().to_state() == graph.to_state()


def test_the_team_s_int_knobs_have_ranges_the_search_can_list():
    """The search lists an int knob's alternatives one value at a time (``Knob.alternatives``),
    so a bound of 2**31 - 1 made ``team_seed``'s list two billion values long. The seed is
    frozen, as loop_mode's is, with no upper bound; the other team knobs have short ranges."""
    specs = {name: entry["spec"] for name, entry in TeamDesignMode().state_dict()["knobs"].items()}
    for name in ops.KNOBS:
        spec = specs[name]
        assert spec["kind"] == "int", name
        assert spec["hi"] is None or spec["hi"] - (spec["lo"] or 0) <= 100_000, (name, spec)
    assert specs["team_seed"]["frozen"] and specs["team_seed"]["hi"] is None
    assert len(Knob.from_spec(specs["team_seed"]).alternatives(0)) <= 100


def test_the_team_s_op_is_lowered_with_the_timeout_its_envelope_is_computed_under():
    """The op's node declares only the team's knobs, none of design's check knobs, so it is
    lowered as an unclassified op (``DEFAULT_COMMAND_TIMEOUT_S``), not as a delivery (a
    node that declares ``check_timeout_s``, with a timeout of hours); the op's envelope is
    that timeout less its margin, and ``team_time_s`` can ask for no more: its bound is
    that envelope, so a value the op would cut is refused when it is set."""
    from refactory_dsh.lowering import DEFAULT_COMMAND_TIMEOUT_S, command_timeout_s, to_workflow

    mode = TeamDesignMode()
    state = mode.state_dict()
    node = mode.graph().nodes[TEAM]
    assert "check_timeout_s" not in node.knobs
    assert command_timeout_s(node, state) == DEFAULT_COMMAND_TIMEOUT_S
    lowered = to_workflow(state, name="team_design-design").to_dict()
    assert lowered["nodes"][TEAM]["command_timeout_s"] == DEFAULT_COMMAND_TIMEOUT_S
    longest = mode.parameters()["team_time_s"].hi
    assert longest == DEFAULT_COMMAND_TIMEOUT_S - ops.OP_MARGIN_S == 3300
    assert longest + ops.OP_MARGIN_S <= lowered["nodes"][TEAM]["command_timeout_s"]
    with pytest.raises(ValueError):
        _mode(team_time_s=longest + 1)


def test_the_route_sends_the_first_attempt_to_the_team_and_every_later_one_to_the_builder():
    class Ctx:
        facts: dict[str, Any] = {}
    assert gate_ops.route_build(Ctx()) == "team"
    Ctx.facts = {"team_build": {"winner": "c1"}}
    assert gate_ops.route_build(Ctx()) == "proceed"
    Ctx.facts = {"team_build": {"winner": None, "unchanged": True}}
    assert gate_ops.route_build(Ctx()) == "proceed"


def test_the_card_shows_the_team_s_new_tests_or_what_is_wrong_with_them(tmp_path):
    """The card's node makes the new tests' folder when the design step wrote none, and
    says so; it shows each approved new test, its repository path and its text; and one
    that is not a test file is what the card says is wrong, for the person to ask for a
    change."""
    from refactory_dsh.nn.executor.context import RunContext

    (tmp_path / "team").mkdir()
    (tmp_path / ops.BRIEF).write_text(TEAM_BRIEF)
    (tmp_path / ops.GRADER).write_text(json.dumps(GRADER))
    card = gate_ops.show_team(RunContext(tmp_path))["team_card"]
    assert (tmp_path / ops.NEW_TESTS).is_dir() and "with no new tests" in card
    (tmp_path / ops.NEW_TESTS / "tests").mkdir()
    (tmp_path / ops.NEW_TESTS / "tests" / "test_sub.py").write_text(SUB_TEST)
    card = gate_ops.show_team(RunContext(tmp_path))["team_card"]
    assert "laid over every build, and carried in the winner's change" in card
    assert "  tests/test_sub.py:" in card and "        self.assertEqual(sub(5, 3), 2)" in card
    (tmp_path / ops.NEW_TESTS / "calc.py").write_text(FIXED)
    card = gate_ops.show_team(RunContext(tmp_path))["team_card"]
    assert card.startswith("The team cannot build from these files: team_build: team/tests/: "
                           "an approved new test is a test file, and calc.py is not one")


#: The request of the history scenario: it asks for unit tests.
HISTORY_REQUEST = ("Keep the last 10 calculations in calc.py, newest first, with clear(). Add "
                   "unit tests for the 10-item cap, the newest-first order, clear(), and that a "
                   "failed calculation records nothing.")
HISTORY_TESTS = ("import unittest\n\nfrom calc import History\n\n\n"
                 "class HistoryTest(unittest.TestCase):\n    def test_cap(self):\n"
                 "        self.assertEqual(len(History().items), 0)\n")


def _history_card(tmp_path: Path, brief: str, tests: dict[str, str]) -> tuple[str, Any]:
    """The card for the history scenario's request, with ``brief`` as the team's brief
    and ``tests`` (each repository path to its text) approved, and its context."""
    from refactory_dsh.nn.executor.context import RunContext

    (tmp_path / "brief.json").write_text(json.dumps(
        {"name": "calc", "brief": HISTORY_REQUEST, "check": COMMAND}))
    (tmp_path / "team").mkdir()
    (tmp_path / ops.BRIEF).write_text(brief)
    (tmp_path / ops.GRADER).write_text(json.dumps(GRADER))
    for path, text in tests.items():
        (tmp_path / ops.NEW_TESTS / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / ops.NEW_TESTS / path).write_text(text)
    ctx = RunContext(tmp_path)
    return gate_ops.show_team(ctx)["team_card"], ctx


def test_the_card_warns_when_the_brief_names_a_test_file_builds_cannot_change(tmp_path):
    """The first card of the real run: a brief that tells the team to edit
    tests/test_calc.py, which the set-aside rule covers. The card warns under the brief,
    and is still a card the person can approve; what the gate is bound to is unchanged."""
    card, ctx = _history_card(
        tmp_path, "Edit calc.py and tests/test_calc.py only: add CalcTest methods for the "
                  "cap and the order, next to tests/test_history.py.",
        {"tests/test_history.py": HISTORY_TESTS})
    assert ("WARNING: the brief names tests/test_calc.py, a test file: a build's changes to "
            "test files are set aside, never graded or delivered, so if the brief asks the "
            "team to change it, no build can.") in card
    assert card.count("WARNING") == 1  # not calc.py, nor the approved test it names
    assert card.index("WARNING") < card.index("The team's grader")
    assert json.loads((tmp_path / ops.APPROVED).read_text()) == ops.shown(ops.inputs(ctx))


def test_the_card_warns_when_the_request_asks_for_tests_and_none_are_approved(tmp_path):
    """The request asks for unit tests and team/tests/ holds none: the card warns, under
    the files it shows, of what that means -- builds cannot be told apart by tests, and
    the delivery carries no new tests."""
    card, ctx = _history_card(tmp_path, "Edit calc.py only: keep the last 10 results.", {})
    warning = ("WARNING: the request asks for tests to be written, but team/tests/ holds "
               "none, and no build can write them (a build's changes to test files are set "
               "aside): builds cannot be told apart by tests, and the delivered change will "
               "carry no new tests. Ask for a change: the design step writes them under "
               "team/tests/.")
    assert warning in card and card.count("WARNING") == 1
    assert card.index("with no new tests") < card.index("ranked by a judge") < card.index(
        warning)
    assert json.loads((tmp_path / ops.APPROVED).read_text()) == ops.shown(ops.inputs(ctx))


def test_a_brief_limited_to_code_with_approved_tests_warns_of_nothing(tmp_path):
    """The second, right card: a brief limited to calc.py -- naming the approved test it
    must pass, which no build changes -- and ten approved tests under team/tests/."""
    card, _ = _history_card(
        tmp_path, "Edit calc.py only. The approved tests in tests/test_history.py must pass.",
        {"tests/test_history.py": HISTORY_TESTS})
    assert "WARNING" not in card and "  tests/test_history.py:" in card


@pytest.mark.parametrize(("request_text", "asks"), [
    (HISTORY_REQUEST, True),
    ("Write tests for the parser.", True),
    ("Fix the overflow and add a regression test.", True),
    ("Please include unit tests.", True),
    ("Make add and multiply work; the tests call add and mul.", False),
    ("The tests already pass; tidy the code.", False),
    ("Add a cache to fetch().", False),
])
def test_a_request_asks_for_tests_when_a_verb_of_writing_comes_just_before_test(
        request_text, asks):
    assert gate_ops.asks_for_tests(request_text) is asks


def test_the_card_records_what_it_showed_and_says_where_a_cut_test_is_whole(tmp_path):
    """The card's node records the digests of the team's files it showed
    (``team/approved.json``), which the op holds the files to; a test too long for the card
    is shown cut, the card saying so and where the whole file is."""
    from refactory_dsh.nn.executor.context import RunContext

    (tmp_path / "team").mkdir()
    (tmp_path / ops.BRIEF).write_text(TEAM_BRIEF)
    (tmp_path / ops.GRADER).write_text(json.dumps(GRADER))
    (tmp_path / ops.NEW_TESTS / "tests").mkdir(parents=True)
    long = SUB_TEST + "".join(f"\n    def test_{n}(self):\n        pass\n" for n in range(200))
    (tmp_path / ops.NEW_TESTS / "tests" / "test_sub.py").write_text(long)
    card = gate_ops.show_team(RunContext(tmp_path))["team_card"]
    whole = tmp_path / ops.NEW_TESTS / "tests" / "test_sub.py"
    assert (f"  tests/test_sub.py, cut at its first {gate_ops.CARD_TEST_CHARS} of {len(long)} "
            f"characters (the whole file is {whole}):") in card
    assert "    def test_199(self):" not in card
    shown = json.loads((tmp_path / ops.APPROVED).read_text())
    assert shown == ops.shown(ops.inputs(RunContext(tmp_path)))
    assert shown["new_tests_sha256"] and shown["command"] == GRADER["command"]


def test_the_card_says_first_how_builds_will_be_compared(tmp_path, sealed):
    """The card grades the seed as the op will, sealed and with no model, and says first
    how builds will be compared: on a worktree whose tests already pass, with no rubric and
    no approved new test, by a judge on the brief, why, that tests are the stronger signal
    and how to have them decide; with a rubric, by the tests, the judge ranking ties; with
    approved new tests the command cannot run in the sandbox, in one plain line, by a judge
    instead. Nothing on it says the team would refuse or skip."""
    from refactory_dsh.nn.executor.context import RunContext

    run = make_run(tmp_path, calc=FIXED)
    (run / "team").mkdir()
    (run / ops.BRIEF).write_text(TEAM_BRIEF)
    (run / ops.GRADER).write_text(json.dumps({"command": COMMAND}))
    card = gate_ops.show_team(RunContext(run, knobs={"team_grade_s": 60}))["team_card"]
    first = card.splitlines()[0]
    assert first == (
        "How builds are compared: by a judge on the brief, because the starting project "
        "already passes every test the grader runs (unittest: 2 of 2 tests passed, 0 "
        "failed), and there is no approved new test, and there is no rubric, so the tests "
        "cannot tell a better build from it: they only keep every build passing. Tests are "
        "the stronger signal: a judge's comparison is a model's opinion. To have tests "
        f"decide, answer reloop with a note asking the design step to change {ops.GRADER} or "
        f"{ops.NEW_TESTS}."), card
    assert card.splitlines()[1] == (
        "The starting point already passes every test, so builds can at best tie it on the "
        "tests; among builds the judge on the brief decides, and the best attempt is kept "
        "even if it scores below the starting point.")
    assert "refuse" not in card and "skip" not in card
    assert not (run / ops.FOLDER).exists(), "the card grades in a store of its own"
    (run / ops.GRADER).write_text(json.dumps(GRADER))
    card = gate_ops.show_team(RunContext(run))["team_card"]
    assert card.splitlines()[0] == ("How builds are compared: tests: 0 approved, with the "
                                    "project's own tests, and a judge on the rubric among "
                                    "builds whose tests tie.")
    (run / ops.GRADER).write_text(json.dumps({"command": "true"}))
    (run / ops.NEW_TESTS / "test_sub.py").write_text(SUB_TEST)
    card = gate_ops.show_team(RunContext(run))["team_card"]
    assert card.splitlines()[0].startswith(
        "How builds are compared: by a judge on the brief, because the approved new tests "
        "cannot run in the sandbox: `true` counted zero tests there (it exited 0). "), card


def test_the_card_says_a_check_that_counts_no_tests_grades_pass_or_fail(tmp_path, sealed):
    """A check command that counts no tests, with no approved new test: the card does not
    say tests decide; it says the check's pass or fail does, then a judge on the brief among
    the builds that pass -- and so does its line on ties."""
    from refactory_dsh.nn.executor.context import RunContext

    run = make_run(tmp_path)
    (run / "team").mkdir()
    (run / ops.BRIEF).write_text(TEAM_BRIEF)
    (run / ops.GRADER).write_text(json.dumps({"command": "test -s calc.py && test -s notes.txt"}))
    card = gate_ops.show_team(RunContext(run))["team_card"]
    assert card.splitlines()[0].startswith(
        "How builds are compared: the check command's pass or fail (it counts no tests), then "
        "a judge on the brief among the builds that pass. "), card
    assert "with no rubric: builds whose tests tie are ranked by a judge on the brief." in card
    assert "tests: 0 approved" not in card and "not ranked further" not in card


def test_the_grader_paragraph_of_a_check_that_counts_no_tests_says_pass_or_fail(tmp_path,
                                                                               sealed):
    """For a check command that counts no tests, the grader's paragraph says a build's score
    is whether the command passes or fails, never its pass fraction, which it has none of."""
    from refactory_dsh.nn.executor.context import RunContext

    run = make_run(tmp_path)
    (run / "team").mkdir()
    (run / ops.BRIEF).write_text(TEAM_BRIEF)
    command = "test -s calc.py && test -s notes.txt"
    (run / ops.GRADER).write_text(json.dumps({"command": command}))
    card = gate_ops.show_team(RunContext(run))["team_card"]
    assert (f"The team's grader ({ops.GRADER}): each build's score is whether\n    {command}\n"
            "passes or fails (it counts no tests), run\non the starting project's own test "
            "files") in card, card
    assert "pass fraction" not in card
    (run / ops.GRADER).write_text(json.dumps({"command": COMMAND}))
    card = gate_ops.show_team(RunContext(run))["team_card"]
    assert "each build's score is the pass fraction of\n" in card and "passes or fails" not in card


def test_the_card_sums_up_the_set_aside_rule_in_a_line_and_points_at_its_patterns(tmp_path):
    """The rule a build's test and runner files are set aside by is about 30 patterns: the
    card gives it in one line, with how many and where they are defined, not the list; a
    path the grader names is still said. The file it points at defines every pattern it
    counts."""
    from refactory_packages.team_design import approved_tests

    card, _ = _history_card(tmp_path, "Edit calc.py only.",
                            {"tests/test_history.py": HISTORY_TESTS})
    count = (len(approved_tests.FOLDERS) + len(approved_tests.NAMES)
             + len(approved_tests.ALWAYS) + len(approved_tests.RUNNER)
             + len(approved_tests.RUNNER_NAMES) + len(approved_tests.METADATA))
    assert approved_tests.PATTERNS == count == 31
    line = ("which no build changes: test files, test-runner configuration and plugin metadata "
            f"({count} patterns, whatever their case; the full list is FOLDERS, NAMES, ALWAYS, "
            "RUNNER, RUNNER_NAMES and METADATA in "
            "refactory/refactory_packages/team_design/approved_tests.py);")
    assert line in card, card
    assert "spec_helper.rb" not in card and "karma.conf" not in card
    where = Path(__file__).resolve().parents[2] / approved_tests.WHERE.rsplit(" in ", 1)[1]
    assert where.resolve() == Path(approved_tests.__file__).resolve()
    defined = where.read_text()
    for name in ("FOLDERS", "NAMES", "ALWAYS", "RUNNER", "RUNNER_NAMES", "METADATA"):
        assert f"\n{name} = " in defined, name
    named = approved_tests.ApprovedTests(["checks/"]).summary()
    assert named.endswith("approved_tests.py), and everything under checks")


@pytest.mark.parametrize(("rubric", "by", "decides"), [
    ("Prefer the smaller change.", "tests", "judge on the rubric"),
    ("", "judge", "judge on the brief"),
    ("", "tests", "tests"),
])
def test_the_card_says_a_starting_point_that_passes_every_test_can_at_best_be_tied(
        rubric, by, decides):
    """When the seed already passes every test the grader runs, the card says builds can at
    best tie it, who decides among them, and that the best attempt is kept even below it;
    it says nothing of it otherwise."""
    from refactory_packages.team_design.preflight import Plan

    said = (f"The starting point already passes every test, so builds can at best tie it on "
            f"the tests; among builds the {decides} decides, and the best attempt is kept even "
            f"if it scores below the starting point.")
    lines = gate_ops.comparison(Plan(by, "the starting project already passes every test",
                                     passes_all=True), rubric=rubric, added=0)
    assert lines[1:] == [said, ""], lines
    lines = gate_ops.comparison(Plan(by, "a reason"), rubric=rubric, added=0)
    assert said not in lines and len(lines) == 2


def test_the_card_counts_the_approved_new_tests_the_tests_grade_by(tmp_path, sealed):
    """Approved new tests the seed fails give the tests an aim: the card says the tests
    compare the builds, with how many approved tests the seed's run counted."""
    from refactory_dsh.nn.executor.context import RunContext

    run = make_run(tmp_path, calc=FIXED)
    (run / ops.NEW_TESTS).mkdir(parents=True)
    (run / ops.BRIEF).write_text(TEAM_BRIEF)
    (run / ops.GRADER).write_text(json.dumps({"command": COMMAND}))
    (run / ops.NEW_TESTS / "test_sub.py").write_text(SUB_TEST)
    card = gate_ops.show_team(RunContext(run))["team_card"]
    assert card.splitlines()[0] == ("How builds are compared: tests: 1 approved, with the "
                                    "project's own tests.")


# ── a scripted design run through the walker ─────────────────────────────


def _gate_visits(run: Path) -> list[dict[str, Any]]:
    """The strategy gate's visits the run's ledger records."""
    return [entry for entry in steering.Ledger(run).entries()
            if entry["kind"] == "gate-visit" and f"gate: {APPROVAL}" in entry["text"]]


def test_a_design_run_s_first_attempt_is_the_team_s_and_the_rest_is_design_s(
        target, tmp_path, fake_dsh, sealed):
    """The design step writes the team's files and the strategy gate's card shows them (the
    gate's reads, which bind its verdict, are the next test's); the team builds the first
    attempt in clones outside the run, graded by the approved command run sealed; its
    winner is ``emit.txt``, which materialise commits; then design's check, reviews and
    delivery run as in any design run, and design's builder is never asked."""
    log = fake_dsh()
    run = tmp_path / "run"
    model = Designer([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER, *AFTER_GATE])
    result = _mode(team_builds=2).run(run, model=model, verdicts={APPROVAL: "proceed"},
                                      task=_task(target))
    assert result.exit_ok, result.error

    assert json.loads((run / ops.GRADER).read_text()) == GRADER
    card = result.facts["team_card"]
    assert TEAM_BRIEF in card and COMMAND in card and GRADER["rubric"] in card
    built = result.facts["team_build"]
    assert built["winner"] != "c0" and (built["seed_test"], built["test"]) == (0.0, 1.0)
    assert FIXED in (run / "emit.txt").read_text()
    assert FIXED in git(target, "show", f"{result.facts['commit']}:calc.py")
    assert not [prompt for prompt in model.prompts if "Write the artifact `" in prompt]
    builds = _calls(log, "team_build")
    assert len(builds) == 2 and all(TEAM_BRIEF in call["prompt"] for call in builds)
    assert not any(Path(call["cwd"]).resolve().is_relative_to(run.resolve()) for call in builds)
    assert not any(GRADER["rubric"] in call["prompt"] for call in _calls(log)
                   if call["node"] != "judge_val")


def test_a_seed_whose_tests_already_pass_is_built_on_by_the_team_with_the_judge_comparing(
        tmp_path, fake_dsh, sealed):
    """The repository's tests already pass and the grader has no rubric: the card says a
    judge will compare the builds on the brief; approved as it is, the team builds, the
    judge on its held-out route compares the builds, and the build kept is the first
    attempt, which design's check, reviews and delivery take as in any design run.
    Design's builder is never asked."""
    log = fake_dsh()
    repo = tmp_path / "target"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "calc.py").write_text(FIXED)
    (repo / "test_calc.py").write_text(TESTS)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "a calculator that works")
    run = tmp_path / "run"
    model = Designer([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER, *AFTER_GATE],
                     grader={"command": COMMAND})
    result = _mode(team_builds=2).run(run, model=model, verdicts={APPROVAL: "proceed"},
                                      task=_task(repo))
    assert result.exit_ok, result.error
    assert result.facts["team_card"].startswith("How builds are compared: by a judge on the "
                                                "brief, because the starting project already "
                                                "passes every test")
    built = result.facts["team_build"]
    assert (built["graded_by"], built["judge_because"]) == ("judge", "aimless")
    assert built["winner"] == "c1" and built["beat_seed"] is True
    assert len(_calls(log, "team_build")) == 2 and _calls(log, "judge_val")
    assert not [prompt for prompt in model.prompts if "Write the artifact `" in prompt]
    assert "# built by build 1" in git(repo, "show", f"{result.facts['commit']}:calc.py")


def test_a_team_whose_builds_change_nothing_leaves_design_s_loop_to_go_on_and_end(
        target, tmp_path, fake_dsh, sealed):
    """No build of the team made a usable change: nothing is made up -- its emission is
    empty -- and the graph does not dead-end: materialise refuses the empty emission and
    design's check sends it back, as it does any; design's builder makes the next attempt,
    whose check and reviews pass, and the run ends delivered. The facts, the summary and
    the run's warnings say what the team did."""
    from refactory_dsh import interactive

    log = fake_dsh(idle=True)
    run = tmp_path / "run"
    model = Designer([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER,
                      render({"calc.py": FIXED}), *AFTER_GATE])
    result = _mode(team_builds=2).run(run, model=model, verdicts={APPROVAL: "proceed"},
                                      task=_task(target))
    assert result.exit_ok, result.error
    built = result.facts["team_build"]
    assert (built["winner"], built["unchanged"], built["graded"]) == (None, True, 0)
    assert not _calls(log, "judge_val")
    builds = built["builds"]
    # The builds the team applied; one still in flight when the search stopped is not.
    assert 1 <= builds <= len(_calls(log, "team_build"))
    said = (f"he team made no usable change ({builds} builds, none usable); design's loop "
            "makes the next attempt")
    assert result.facts["build_summary"] == f"T{said}."
    assert any("code reviewer" in prompt for prompt in model.prompts), "the reviews ran"
    # The team was idle, so the committed attempt is design's builder's, sent back to it.
    assert git(target, "show", f"{result.facts['commit']}:calc.py") == FIXED
    assert f"  Warning: T{said}\n" in interactive.run_warnings(run) + "\n"


@pytest.mark.parametrize("person", ["no DSH home", "another model chosen"])
def test_the_team_s_calls_run_on_the_run_s_dsh_home_and_keep_their_receipts_in_the_run(
        target, tmp_path, fake_dsh, sealed, monkeypatch, person):
    """The op's client is the run's: with ``HOME`` pointed at a folder with no DSH home, or
    one whose own home chose another model, every call of the team -- each stage's, each
    build session's, each judge call's -- runs on the run's DSH home (the sealed one, its
    model choice) and keeps its worker receipt in the run, none in the shared model scratch.
    A package op runs with the DSH homes dropped, so before the walker handed the op the
    run's model context its client read ``~/.dsh``: ``No model chosen``, or the other one.

    Mutation: drop the op's ``with_receipts`` -> the receipts are in the scratch."""
    from tests_support import TEST_MODEL_CHOICE, store_model_choice

    elsewhere = tmp_path / "person-home"
    elsewhere.mkdir()
    if person == "another model chosen":
        store_model_choice(elsewhere / ".dsh", "decoyprov", "decoy-model")
    monkeypatch.setenv("HOME", str(elsewhere))
    scratch = tmp_path / "model-scratch"
    monkeypatch.setenv("REFACTORY_MODEL_SCRATCH", str(scratch))
    log = fake_dsh()
    run = tmp_path / "run"
    model = Designer([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER, *AFTER_GATE])
    result = _mode(team_builds=2).run(run, model=model, verdicts={APPROVAL: "proceed"},
                                      task=_task(target))
    assert result.exit_ok, result.error
    calls = _calls(log)
    assert {call["node"] for call in calls} >= {"team_research", "team_build"}
    workers = (run / ".refactory" / "workers").resolve()
    for call in calls:
        receipt = Path(call["receipt"])
        assert receipt.resolve().parent == workers, call["node"]
        route = json.loads(receipt.read_text())["requested_route"]
        assert {key: route[key] for key in TEST_MODEL_CHOICE} == TEST_MODEL_CHOICE, call["node"]
    assert not list(scratch.rglob("worker-*.json"))


def test_the_gate_s_verdict_is_bound_to_the_team_s_files_and_a_change_asks_again(
        target, tmp_path, fake_dsh):
    """The strategy gate stops with the team's files among the reads it fingerprints; a
    verdict given then (`refactory steer`) is bound to their hash, so a grader changed
    after it asks again, as does a new test added to the team's tests after the next one,
    and the team never starts."""
    from refactory_dsh import console

    log = fake_dsh()
    run = tmp_path / "run"
    result = _mode(team_builds=2).run(
        run, model=Designer([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER]), task=_task(target))
    assert not result.exit_ok
    assert len(_gate_visits(run)) == 1
    assert {ops.BRIEF, ops.GRADER, ops.NEW_TESTS} <= set(
        steering.Ledger(run).gate_reads(APPROVAL) or [])
    assert (run / ops.NEW_TESTS).is_dir(), "the card's node makes the folder the gate reads"
    assert console.main(["steer", "--run", str(run), "--verdict", f"{APPROVAL}=proceed"]) == 0

    (run / ops.GRADER).write_text(json.dumps({**GRADER, "rubric": "Another rubric."}))
    again = TeamDesignMode.resume(run, model=Designer([]))
    assert not again.exit_ok and _calls(log) == []
    assert len(_gate_visits(run)) == 2
    progress = json.loads((run / ".refactory/progress.json").read_text())
    assert (progress["node"], progress["outcome"]) == (APPROVAL, "refused")

    assert console.main(["steer", "--run", str(run), "--verdict", f"{APPROVAL}=proceed"]) == 0
    (run / ops.NEW_TESTS / "test_sub.py").write_text(SUB_TEST)
    third = TeamDesignMode.resume(run, model=Designer([]))
    assert not third.exit_ok and _calls(log) == []
    assert len(_gate_visits(run)) == 3


def test_steer_gates_on_a_run_stopped_at_the_strategy_gate_shows_its_card_and_files(
        target, tmp_path, fake_dsh, capsys):
    """A headless run stops at the strategy gate, and the documented command shows what it
    is waiting on: `refactory steer --gates` prints the card the gate puts to a person (the
    team's brief, grader command, rubric and approved new tests, as ``show_team`` rendered
    them) and the absolute path of each file the answer approves. It printed the gate's
    name and verdicts alone, so an agent answering it could not see what it approved."""
    from refactory_dsh import console, lowering

    fake_dsh()
    run = tmp_path / "run"
    designer = Designer([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER],
                        tests={"tests/test_sub.py": SUB_TEST})
    mode = _mode(team_builds=2)
    assert not mode.run(run, model=designer, task=_task(target)).exit_ok
    # The run's lowered graph, where a run `refactory design` starts keeps it.
    lowering.write_mode_graph(mode.state_dict(), run / "graphs", name="design")
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "--gates"]) == 0
    text = json.loads(capsys.readouterr().out)["text"]
    assert f"Waiting for your answer at {APPROVAL}" in text
    assert TEAM_BRIEF in text and COMMAND in text and GRADER["rubric"] in text
    assert "  tests/test_sub.py:" in text and "self.assertEqual(sub(5, 3), 2)" in text
    binds = text[text.index("The answer approves these files as they are now:"):]
    for path in (ops.BRIEF, ops.GRADER, ops.NEW_TESTS, ops.APPROVED):
        assert f"  {run / path}" in binds, path
    assert text.index(TEAM_BRIEF) < text.index(f"refactory steer --run {run} --verdict")


#: An approved new test the team's builds cannot pass (none writes ``sub``), so design's
#: check fails on the team's attempt and its builder makes the next one.
WEAK_SUB_TEST = SUB_TEST.replace("self.assertEqual(sub(5, 3), 2)", "self.assertTrue(True)")
#: An approved new test the team's builds pass.
MORE_TEST = ("import unittest\n\nfrom calc import add\n\n\nclass More(unittest.TestCase):\n"
             "    def test_more(self):\n        self.assertEqual(add(1, 1), 2)\n")


def _blob(repo: Path, commit: str, path: str) -> bytes:
    """The file at ``path`` in ``commit`` of ``repo``, byte for byte."""
    return subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{path}"],
                          capture_output=True, check=True).stdout


class WithTests(Designer):
    """Design's agents, scripted, whose design step also writes approved new tests under
    ``team/tests/`` (each at its path in the repository beneath it)."""

    def __init__(self, answers: list[str], tests: dict[str, str]) -> None:
        super().__init__(answers)
        self.tests = tests

    def complete(self, prompt: str, *, workdir: object = None, **kwargs: Any) -> str:
        if TEAM_FILES.strip().splitlines()[0] in prompt and workdir is not None:
            for path, text in self.tests.items():
                place = Path(str(workdir)) / ops.NEW_TESTS / path
                place.parent.mkdir(parents=True, exist_ok=True)
                place.write_text(text)
        return super().complete(prompt, workdir=workdir, **kwargs)


def test_an_approved_test_a_later_round_changed_is_delivered_as_approved_and_named(
        target, tmp_path, fake_dsh, sealed):
    """The team's attempt fails design's check (the approved test needs ``sub``, which no
    build writes); design's builder makes the next attempt, and with ``sub`` it weakens
    the approved test. The hold after materialise puts the approved bytes back, amended
    into that attempt, so the check passes on the approved test and the run's branch
    carries it; the ``approved_tests_restored`` fact names the file and the attempt."""
    fake_dsh()
    run = tmp_path / "run"
    second = render({"calc.py": FIXED + "\n\ndef sub(a, b):\n    return a - b\n",
                     "test_sub.py": WEAK_SUB_TEST})
    model = WithTests([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER, second, *AFTER_GATE],
                    {"test_sub.py": SUB_TEST})
    result = _mode(team_builds=2).run(run, model=model, verdicts={APPROVAL: "proceed"},
                                      task=_task(target))
    assert result.exit_ok, result.error
    assert WEAK_SUB_TEST in (run / "emit.txt").read_text(), "the builder changed the test"
    restored = result.facts[held_tests.FACT]
    assert (restored["files"], restored["round"]) == (["test_sub.py"], 2)
    [entry] = restored["restorations"]
    saved = f"{held_tests.RESTORED}2/test_sub.py"
    assert (entry["change"], entry["saved"]) == ("changed", saved)
    assert (run / saved).read_bytes() == WEAK_SUB_TEST.encode(), "the round's edit is kept"
    assert entry["said"] == (f"test_sub.py: restored to the approved version; the round-2 edit "
                             f"({entry['lines_added'] + entry['lines_removed']} lines changed) "
                             f"is saved at {saved}")
    head = result.facts["commit"]
    assert git(target, "rev-parse", json.loads((run / "design.json").read_text())["branch"]).strip() \
        == head
    assert _blob(target, head, "test_sub.py") == SUB_TEST.encode(), "byte for byte, as approved"
    assert "def sub" in git(target, "show", f"{head}:calc.py")
    assert "assertTrue(True)" not in (run / "changes.diff").read_text()
    approved = json.loads((run / ops.APPROVED).read_text())
    assert approved["new_test_sha256"] == {"test_sub.py": ops.digest(SUB_TEST)}
    inputs = json.loads((run / ops.FOLDER / ops.INPUTS).read_text())
    assert inputs["new_test_sha256"] == approved["new_test_sha256"]


def test_a_test_a_later_round_appended_to_an_approved_file_is_delivered_in_a_new_file(
        target, tmp_path, fake_dsh, sealed):
    """design.md says the approved test file is fixed (the line the design step is asked
    for); design's builder still appends a test to it as it adds ``sub``. The hold puts the
    approved bytes back and moves the appended test to ``test_sub_added_r2.py``, which passes
    on its own and leaves the approved test's outcome as it was, amended into the same
    attempt: design's check passes on both, the branch delivers both, the approved file byte
    for byte, and the fact says where the test went. The round's version is still saved in
    the run."""
    fake_dsh()
    run = tmp_path / "run"
    line = FIXED_TESTS_LINE.format(paths="test_sub.py")
    design = DESIGN_DOC_ANSWER.replace("## Tests\n\n", f"## Tests\n\n{line}\n\n", 1)
    added = "\n    def test_sub_negative(self):\n        self.assertEqual(sub(1, 3), -2)\n"
    second = render({"calc.py": FIXED + "\n\ndef sub(a, b):\n    return a - b\n",
                     "test_sub.py": SUB_TEST + added})
    model = WithTests([RESEARCH_ANSWER, "one plan", design, second, *AFTER_GATE],
                      {"test_sub.py": SUB_TEST})
    result = _mode(team_builds=2).run(run, model=model, verdicts={APPROVAL: "proceed"},
                                      task=_task(target))
    assert result.exit_ok, result.error
    assert line in (run / "design.md").read_text(), "the builder reads design.md"
    head = result.facts["commit"]
    assert _blob(target, head, "test_sub.py") == SUB_TEST.encode()
    moved = "test_sub_added_r2.py"
    assert _blob(target, head, moved).decode() == (
        "import unittest\n\nfrom calc import sub\n\n\nclass Sub(unittest.TestCase):\n"
        + added.lstrip("\n"))
    [entry] = result.facts[held_tests.FACT]["restorations"]
    saved = f"{held_tests.RESTORED}2/test_sub.py"
    assert (run / saved).read_bytes() == (SUB_TEST + added).encode()
    assert {k: entry[k] for k in ("file", "round", "saved", "change", "tests_added",
                                  "lines_removed", "moved_to", "tests_moved")} == {
        "file": "test_sub.py", "round": 2, "saved": saved, "change": "added",
        "tests_added": 1, "lines_removed": 0, "moved_to": moved, "tests_moved": 1}
    assert entry["said"] == ("test_sub.py: restored to the approved version; the round-2 edit "
                             f"only added to it (1 test added); its 1 new test moved to {moved}")
    assert f"+++ b/{moved}" in (run / "changes.diff").read_text()


def test_a_run_whose_rounds_leave_the_approved_tests_alone_is_untouched_by_the_hold(
        target, tmp_path, fake_dsh, sealed):
    """With an approved new test the team's attempt passes, no round changes it: the hold
    amends nothing and records nothing. The branch's one commit is materialise's own (its
    reflog holds no amendment), and it carries the approved test as the team's winner did."""
    fake_dsh()
    run = tmp_path / "run"
    model = WithTests([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER, *AFTER_GATE],
                    {"tests/test_more.py": MORE_TEST})
    result = _mode(team_builds=2).run(run, model=model, verdicts={APPROVAL: "proceed"},
                                      task=_task(target))
    assert result.exit_ok, result.error
    assert held_tests.FACT not in result.facts
    branch = json.loads((run / "design.json").read_text())["branch"]
    head = result.facts["commit"]
    assert git(target, "rev-parse", branch).strip() == head
    assert git(target, "log", "--format=%s", f"{branch}~1..{branch}").strip() == "calc: attempt 1"
    assert "amend" not in git(target, "reflog", "show", "--format=%gs", branch)
    assert _blob(target, head, "tests/test_more.py") == MORE_TEST.encode()


def test_a_steering_note_given_while_the_team_builds_reaches_every_later_build(
        target, tmp_path, fake_dsh, sealed):
    """A constraint added to the run's ledger during the team's first build (as `refactory
    steer --note ... --kind constraint` adds it) reaches every build the team starts after
    it: its request carries the ledger and the board's steering note; the team's trace in
    the run records those requests, where an audit can cite them."""
    run = tmp_path / "run"
    log = fake_dsh(NOTE, run)
    model = Designer([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER, *AFTER_GATE])
    result = _mode(team_builds=3, team_agents=1).run(
        run, model=model, verdicts={APPROVAL: "proceed"}, task=_task(target))
    assert result.exit_ok, result.error
    [entry] = [e for e in steering.Ledger(run).entries() if NOTE in str(e.get("text"))]
    assert entry["kind"] == "constraint"
    builds = [call["prompt"] for call in _calls(log, "team_build")]
    assert len(builds) >= 2 and NOTE not in builds[0]
    assert all(NOTE in prompt for prompt in builds[1:])
    assert any(f"[steering] The person said (constraint): {NOTE}" in call["prompt"]
               for call in _calls(log))
    assert NOTE in (run / ops.FOLDER / ops.TRACE).read_text()


# ── how a person starts it ───────────────────────────────────────────────


def test_refactory_design_with_a_variant_starts_it_as_design_with_design_s_flags(
        target, tmp_path, monkeypatch, capsys):
    """``refactory design "<brief>" --mode team_design/design`` forwards exactly what
    ``refactory design "<brief>"`` forwards, with the variant as the mode the run starts;
    without ``--mode`` nothing changes; a name that is not a design variant is refused
    before anything runs."""
    from refactory_dsh import cli, run_flags

    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_forward", lambda module, argv: seen.append([module, *argv]) or 0)
    flags = ["--check", COMMAND, "--target", str(target), "--workdir", str(tmp_path / "run"),
             "--headless", "--no-pr", "--max-tokens", "40000000", "--max-elapsed-s", "7200"]
    assert cli.main(["design", "Make the calculator add.", *flags]) == 0
    assert cli.main(["design", "Make the calculator add.", *flags,
                     "--mode", "team_design/design"]) == 0
    plain, variant = seen
    assert plain[:2] == ["refactory_dsh.interactive", "default_pack/design"]
    assert variant == [plain[0], "team_design/design", *plain[2:]]
    said = capsys.readouterr().err
    assert "refactory: design (team_design/design) — Make the calculator add." in said

    for name in ("default_pack/create", "fix_pack/make_pass", "no_such/mode", "design"):
        assert cli.main(["design", "Make the calculator add.", *flags, "--mode", name]) == 2
        assert "is not a design variant" in capsys.readouterr().err
    assert len(seen) == 2
    assert run_flags.is_design("default_pack/design") and run_flags.is_design("team_design/design")
    assert not run_flags.is_design("default_pack/create")


def test_a_variant_that_builds_in_a_worktree_refuses_no_worktree_and_source_project_at_once(
        tmp_path, monkeypatch, capsys):
    """``--no-worktree`` and ``--source-project`` take the run out of a worktree, where the
    team builds: ``refactory design --mode team_design/design`` refuses either before
    anything runs, naming the flag; plain design is unchanged."""
    from refactory_dsh import cli

    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_forward", lambda module, argv: seen.append([module, *argv]) or 0)
    flags = ["--check", COMMAND, "--workdir", str(tmp_path / "run"), "--headless"]
    for extra, named in ((["--no-worktree"], "--no-worktree"),
                         (["--source-project", str(tmp_path)], "--source-project")):
        assert cli.main(["design", "Make the calculator add.", *flags, *extra,
                         "--mode", "team_design/design"]) == 2
        said = capsys.readouterr().err
        assert (f"refactory: --mode team_design/design builds in a worktree of the target "
                f"repository, so it takes no {named}") in said
    assert seen == []
    assert cli.main(["design", "Make the calculator add.", *flags, "--no-worktree"]) == 0


def test_the_run_refuses_to_start_without_a_worktree_or_a_seal_for_its_builds(monkeypatch):
    """Before the run directory exists (``DesignMode.start_refusal``), the variant refuses
    a run with its worktree turned off, or on a machine or route that cannot seal a build
    session: the team would otherwise refuse it after the paid research and design and the
    person's approval. Plain design refuses neither."""
    from refactory_packages.team_design import preflight

    assert TeamDesignMode().start_refusal(object()) == "" or not _seal_here()
    assert "takes no --no-worktree" in _with_knobs(worktree=False).start_refusal(object())
    monkeypatch.setattr(preflight, "sealed_steps", lambda _model: (False, "no sandbox here"))
    said = TeamDesignMode().start_refusal(object())
    assert said.startswith("team_design/design cannot run here: a build is an agent session "
                           "whose shell is sealed") and said.count("no sandbox here") == 1
    assert "Run plain `refactory design` (without --mode) instead" in said
    assert DesignMode().start_refusal(object()) == ""


def test_interactive_refuses_a_team_run_without_a_worktree_before_its_run_directory_exists(
        tmp_path, monkeypatch):
    """``refactory run team_design/design --knob worktree=0`` (and ``refactory design``,
    which forwards to the same place) is refused before the run directory exists, on the
    route the run resolved, and nothing is spawned."""
    from refactory_dsh import dsh_profile, interactive, workers
    from refactory_dsh import model as model_module
    from tests_support import _link_bundle, _profile

    root = Path(__file__).resolve().parents[2]
    home = tmp_path / "dsh-home"
    _profile(home, "graph", ["@deepseek-ai/dsh-base", dsh_profile.GRAPH_BUNDLE])
    _link_bundle(home, "graph", dsh_profile.GRAPH_BUNDLE, root / "packages" / "bundle" / "graph")
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)

    class RoutedClient:
        def __init__(self, **kwargs: Any) -> None:
            self.given = kwargs

        def context(self) -> dict[str, Any]:
            return {"routes_resolved": True, "routing_provenance": {},
                    "dsh_home": str(tmp_path), "provider": "gateway", "model": "gateway-model",
                    "timeout_s": 1800, "attempts": 3, "backoff_s": 1.0,
                    "runtime_root": str(root), "dsh_cli": "",
                    "python_bin": str(root / ".venv/bin"), "worker_backend": "dsh",
                    "effort": "", "permission_mode": "skip", "role_routes": {},
                    "node_routes": {}, "provider_config": {}, "budget_ledger": ""}

    def spawned(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a refused run was spawned")

    monkeypatch.setattr(model_module, "DshModelClient", RoutedClient)
    monkeypatch.setattr(workers, "run_graph_command", spawned)
    # The spine's build is the runner's, which a refused start never reaches.
    monkeypatch.setattr(interactive, "require_build", lambda **_kwargs: None)
    with pytest.raises(ValueError, match=r"team_design/design builds in a worktree of the "
                                         r"target repository, so it takes no --no-worktree"):
        interactive.run("team_design/design", workdir=tmp_path / "run", project=root,
                        headless=True, knobs=["brief=Make it add.", f"check={COMMAND}",
                                              "worktree=0"])
    assert not (tmp_path / "run").exists(), "a refused start leaves no run directory"


def test_an_up_front_approval_of_a_team_run_starts_it_with_a_warning(
        tmp_path, target, monkeypatch, capsys):
    """An up-front ``--approve gate_strategy=proceed`` is taken, as design takes it, and
    warned about where the run starts (`interactive.run`): it approves the team's grader
    and tests, which decide the winner, before anyone read them."""
    from refactory_dsh import dsh_profile, interactive, workers
    from refactory_dsh import model as model_module
    from refactory_packages.team_design import preflight
    from tests_support import _link_bundle, _profile

    root = Path(__file__).resolve().parents[2]
    home = tmp_path / "dsh-home"
    _profile(home, "graph", ["@deepseek-ai/dsh-base", dsh_profile.GRAPH_BUNDLE])
    _link_bundle(home, "graph", dsh_profile.GRAPH_BUNDLE, root / "packages" / "bundle" / "graph")
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)

    class RoutedClient:
        def __init__(self, **kwargs: Any) -> None:
            self.given = kwargs

        def context(self) -> dict[str, Any]:
            return {"routes_resolved": True, "routing_provenance": {},
                    "dsh_home": str(tmp_path), "provider": "gateway", "model": "gateway-model",
                    "timeout_s": 1800, "attempts": 3, "backoff_s": 1.0,
                    "runtime_root": str(root), "dsh_cli": "",
                    "python_bin": str(root / ".venv/bin"), "worker_backend": "dsh",
                    "effort": "", "permission_mode": "skip", "role_routes": {},
                    "node_routes": {}, "provider_config": {}, "budget_ledger": ""}

    class Ran:
        returncode = 0

    monkeypatch.setattr(model_module, "DshModelClient", RoutedClient)
    monkeypatch.setattr(workers, "run_graph_command", lambda *_args, **_kwargs: Ran())
    monkeypatch.setattr(interactive, "require_build", lambda **_kwargs: None)
    monkeypatch.setattr(preflight, "sealed_steps", lambda _model: (True, ""))
    # The lowering is design's, tested with design; this test is about where the run starts.
    monkeypatch.setattr(interactive, "prepare",
                        lambda *_args, **_kwargs: ("team_design-design", tmp_path / "graphs"))
    interactive.run("team_design/design", workdir=tmp_path / "run", project=root, headless=True,
                    knobs=["brief=Make it add.", f"check={COMMAND}", f"target={target}", "pr=0"],
                    approve=["gate_strategy=proceed"])
    assert ("refactory: warning: --approve gate_strategy=... approves the team's grader and "
            "tests (team/grader.json, team/tests/) before anyone has seen them") in (
        capsys.readouterr().err)


def test_an_up_front_approval_says_the_team_s_grader_and_tests_go_unseen():
    """An up-front ``--approve gate_strategy=...`` is taken, as design takes it, but warned
    about: it approves the team's grader and tests, which decide the winner, before anyone
    read them; the warning says how to read them at the card instead. Design warns of
    nothing beyond its own plan."""
    said = TeamDesignMode().approved_unseen()
    assert said.startswith("--approve gate_strategy=... approves the team's grader and tests "
                           "(team/grader.json, team/tests/) before anyone has seen them")
    assert "`refactory steer --run <run> --gates` prints the card" in said
    assert DesignMode().approved_unseen() == ""


def _with_knobs(**values: Any) -> TeamDesignMode:
    mode = TeamDesignMode()
    state = mode.state_dict()
    for name, value in values.items():
        state["knobs"][name]["value"] = value
    mode.load_state_dict(state)
    return mode


def _seal_here() -> bool:
    from refactory_dsh import seal

    return seal.available()[0]
