"""The worked examples create shows its builder (`refactory/examples`, `examples.py`, C47).

Each example is a small built package of one common kind: it changes code, writes a
test, writes a check, or reads inputs and writes a report. A builder adapts the one its
brief is closest to, so each must itself pass create's package check: the structure, a
smoke on its sample, the empty-input run and its own adversarial cases. The check's
runs are on the spine, through the real graph owner; the walker runs the same cases in
this process. The model is a stand-in (`parity_dsh.py`, `FakeModel`) answering what a
model would; the repositories, the copies, the test and script runs and the verdicts are
real.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from refactory_dsh import adversarial, empty_input, examples, nn, package_check, registry, worktree
from refactory_dsh.paths import REPO_ROOT
from tests_support import FakeModel, graph_profile, model_home_with_a_key

HERE = Path(__file__).resolve().parent
FAKE_DSH = HERE / "parity_dsh.py"
NODE = shutil.which("node")
OWNER = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/graph-owner.mjs"

#: What the stand-in model writes for each example's `emit`, and the person's sample.
#: ``input`` names the knobs whose sample is a copy of the example's own fixture.
CASES: dict[str, dict] = {
    "repro_test": {
        "mode": "write_test", "brief": "write a test that reproduces add() subtracting",
        "samples": {"target": "fixtures/sample", "bug": "add(2, 3) returns -1 instead of 5"},
        "emit": "===FILE: tests/test_repro.py===\nfrom calc import add\n\n\n"
                "def test_add_sums():\n    assert add(2, 3) == 5\n"},
    "fix_repro": {
        "mode": "fix", "brief": "fix add() so its failing test passes",
        "samples": {"target": "fixtures/sample", "test": "tests/test_calc.py::test_add"},
        "emit": "===FILE: calc.py===\ndef add(a, b):\n    return a + b\n"},
    "check_writer": {
        "mode": "write_check", "brief": "write a check that catches add() subtracting",
        "samples": {"target": "fixtures/sample", "fix_patch": "fixtures/fix.patch",
                    "defect": "add(2, 3) returns -1 instead of 5"},
        "emit": "===FILE: checks/check_defect.py===\nimport sys\n\nsys.path.insert(0, '.')\n"
                "from calc import add  # noqa: E402\n\nif add(2, 3) != 5:\n"
                "    print('add(2, 3) is', add(2, 3))\n    sys.exit(1)\n"},
    "input_report": {
        "mode": "report", "brief": "report every TODO left in a folder of files",
        "samples": {"target": "fixtures/sample", "question": "every TODO left in the files"},
        "emit": '===FILE: report.json===\n[{"finding": "a missing file is not handled", '
                '"file": "app.py", "quote": "TODO: handle a missing file"}, '
                '{"finding": "no upgrade guide", "file": "notes.txt", '
                '"quote": "TODO: write the upgrade guide"}]\n'},
}


def _fake_model(base: Path, monkeypatch) -> Path:
    """A DSH stand-in answering each example's `emit`, through `DSH_CLI`, as the smoke
    and the spine start the real one."""
    home, scenario = base / "dsh-home", base / "dsh"
    model_home_with_a_key(home)
    graph_profile(home, REPO_ROOT)
    scenario.mkdir(parents=True)
    (scenario / "scenario.json").write_text(json.dumps(
        {"emit": [case["emit"] for case in CASES.values()]}))
    (scenario / "owner-script.json").write_text(json.dumps({"answers": []}))
    launcher = scenario / "dsh"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_DSH}" --scenario "{scenario}" '
                        f'--owner "{OWNER}" --node-bin "{NODE or "node"}" "$@"\n')
    launcher.chmod(0o755)
    for name, value in {"DSH_HOME": home, "REFACTORY_MODEL_DSH_HOME": home, "DSH_CLI": launcher,
                        "REFACTORY_HOME": base / "refactory-home"}.items():
        monkeypatch.setenv(name, str(value))
    return scenario


def _scenario_for(scenario: Path, name: str) -> None:
    """Answer every `emit` with this example's change."""
    (scenario / "scenario.json").write_text(json.dumps({"emit": [CASES[name]["emit"]]}))
    (scenario / "calls.jsonl").unlink(missing_ok=True)


def _commit(repo: Path, source: Path) -> str:
    shutil.copytree(source, repo, ignore=shutil.ignore_patterns("__pycache__"))
    for args in (("init", "-q", "-b", "main"), ("add", "-A")):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "example"], check=True)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def _check_ctx(tmp_path: Path, monkeypatch, name: str) -> nn.RunContext:
    """A create run whose attempt is the example, committed, with the person's sample:
    copies of the example's fixtures, outside the package."""
    case = CASES[name]
    source = examples.root() / name
    repo = tmp_path / "package-repo"
    commit = _commit(repo, source)
    monkeypatch.setattr(worktree, "recorded", lambda _run: SimpleNamespace(
        path=str(repo), head=commit, base=commit))
    person = tmp_path / "person"
    samples = {}
    for knob, value in case["samples"].items():
        if value.startswith("fixtures/"):
            copied = person / knob
            (shutil.copytree if (source / value).is_dir() else shutil.copyfile)(source / value, copied)
            value = str(copied)
        samples[knob] = value
    inputs = [knob for knob, value in case["samples"].items() if value.startswith("fixtures/")]
    ctx = nn.RunContext(tmp_path / "run", facts={
        "name": name, "commit": commit, "artifact": str(repo), "acceptance": "package"},
        knobs={"smoke_timeout_s": 300, "smoke_items": 1})
    ctx.write_json("brief.json", {"name": name, "brief": case["brief"], "task_refs": [],
                                  "data_node": False, "requires_input": inputs, "samples": samples})
    return ctx


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_example_passes_creates_package_check(tmp_path, project, monkeypatch, name):
    """The structure, the smoke on its sample, the empty-input run and its own adversarial
    cases (a crash among them), exactly as create checks a built package."""
    scenario = _fake_model(tmp_path / "model", monkeypatch)
    _scenario_for(scenario, name)
    ctx = _check_ctx(tmp_path, monkeypatch, name)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    smoke = ctx.read_json("smoke.json")
    assert smoke["status"] == "pass" and smoke["mode"] == f"{name}/{CASES[name]['mode']}", smoke
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"
    cases = ctx.read_json(adversarial.RECEIPT)
    assert cases["status"] == "pass" and len(cases["cases"]) == 2, cases
    assert all(case["status"] == "pass" for case in cases["cases"]), cases
    # The model was asked, so the smoke ran the example's own judge on its change.
    assert any(json.loads(line)["node"] == "emit" for line in (scenario / "calls.jsonl").read_text().splitlines())


class _RoutedModel(FakeModel):
    """A stand-in that takes the builder's output cap, as the run's model client does."""

    def with_step_route(self, _route):
        return self


def _walk(project: Path, run: Path, name: str, knobs: dict[str, str]):
    source = project / ".factory" / "packages" / name
    mode = registry.resolve(project, f"{name}/{CASES[name]['mode']}")[1]()
    state = mode.state_dict()
    for knob, value in knobs.items():
        state["knobs"][knob]["value"] = str(source / value[2:]) if value.startswith("./") else value
    mode.load_state_dict(state)
    return mode.run(run, model=_RoutedModel([CASES[name]["emit"]] * 5), task={})


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_example_runs_on_the_walker_too(tmp_path, project, monkeypatch, name):
    """The walker: the sample succeeds with its result under `result/` and the person's
    folder as it was; an empty folder and each adversarial case end in an error."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    shutil.copytree(examples.root() / name, project / ".factory" / "packages" / name)
    sample = {knob: f"./{value}" if value.startswith("fixtures/") else value
              for knob, value in CASES[name]["samples"].items()}
    person = project / ".factory" / "packages" / name / "fixtures" / "sample"
    before = {path: path.read_bytes() for path in person.rglob("*") if path.is_file()}
    done = _walk(project, tmp_path / "sample", name, sample)
    assert done.exit_ok, done.error
    assert (tmp_path / "sample" / "result" / "changes.patch").read_text().strip()
    assert {path: path.read_bytes() for path in person.rglob("*") if path.is_file()} == before
    (tmp_path / "empty").mkdir()
    empty = _walk(project, tmp_path / "run-empty", name, {**sample, "target": str(tmp_path / "empty")})
    assert not empty.exit_ok and "missing or empty" in empty.error
    for case in json.loads((examples.root() / name / adversarial.FILE).read_text()):
        run = tmp_path / f"run-{case['name']}"
        tried = _walk(project, run, name, {**sample, **case["knobs"]})
        assert not tried.exit_ok, case["name"]
        assert not (run / "result").exists(), case["name"]
        # Refused for the reason the case is about, by the error or the judge's verdict.
        said = tried.error + ((run / "verdict.json").read_text() if (run / "verdict.json").exists() else "")
        assert WHY[case["name"]] in said, (case["name"], said)


#: What refuses each adversarial case, in the run's error or its judge's `verdict.json`.
WHY = {"already_fixed": "every judged test passed", "crashes_on_import": "crashed",
       "already_passing": "nothing to fix", "crashing_test": "crashes on today's code",
       "fix_does_not_fix": "on purpose", "check_crashes": "crashed",
       "nothing_to_find": "TODO: handle a missing file", "file_not_text": "is not text"}


def test_a_test_writer_that_touches_the_source_is_sent_back(tmp_path, project, monkeypatch):
    """repro_test's test must be the only change: one that also edits the code is refused,
    however its test runs."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    shutil.copytree(examples.root() / "repro_test", project / ".factory" / "packages" / "repro_test")
    monkeypatch.setitem(CASES["repro_test"], "emit", CASES["repro_test"]["emit"]
                        + "===FILE: calc.py===\ndef add(a, b):\n    return a * b\n")
    done = _walk(project, tmp_path / "run", "repro_test",
                 {"target": "./fixtures/sample", "bug": "add subtracts"})
    assert not done.exit_ok and "only tests/test_repro.py may change" in done.error


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_example_is_small_honest_and_documented(name):
    """Small enough to read as a pattern; verdicts from `outcomes` or the input itself;
    inputs through the run's own copy; results as `result/`; a crash case; a README to
    the outline; and where its borrowed patterns came from."""
    root = examples.root() / name
    code = sum(len(path.read_text().splitlines()) for path in root.glob("*.py"))
    assert 150 <= code <= 300, code
    ops = (root / "ops.py").read_text()
    assert "repo_change.locate(" in ops and "repo_change.report(" in ops
    assert "remote-factory" in ops, "the source of the borrowed patterns is noted"
    assert ("from refactory_dsh.outcomes import" in ops) or name == "input_report"
    for forbidden in ("returncode", "git init", "chmod", "json.loads(ctx.read_text(\"emit"):
        assert forbidden not in ops.replace("applied.returncode", ""), forbidden
    cases = json.loads((root / adversarial.FILE).read_text())
    assert len(cases) == 2 and any("crash" in case["why"] or "not text" in case["why"] for case in cases)
    readme = (root / "README.md").read_text()
    for said in (f"refactory ceo {name}/", "From the project folder",
                 f".factory/interactive/{name}-", "result/"):
        assert said in readme, said
    from refactory_dsh import create_ops
    assert create_ops.readme_problems(root) == []


@pytest.mark.parametrize("brief, kind", [
    # C1: a test writer; D1: a code changer; C2: a check writer; D2: a report.
    ("Write a pytest test that reproduces the bug in the issue: it must fail on today's "
     "code and pass once fixed, without touching the source", "writes_tests"),
    ("Given a repository and a failing test, change the code until the test passes",
     "changes_code"),
    ("Build a tool that writes a check script which detects the off-by-one defect and "
     "passes once the defect is fixed", "writes_check"),
    ("Read a folder of incident logs and write a summary report of the errors, in a fixed "
     "format, citing the log lines", "writes_report"),
    ("Fix the bug the issue describes and open a patch", "changes_code"),
    ("Write regression tests for the parser", "writes_tests"),
])
def test_selection_picks_the_example_of_the_briefs_kind(brief, kind):
    picked = examples.select(brief)
    assert picked.examples[0].kind == kind, picked
    assert picked.reason


def test_a_second_example_joins_only_a_brief_of_two_kinds():
    one = examples.select("Write a pytest test that reproduces the bug in the parser")
    assert [e.name for e in one.examples] == ["repro_test"]
    two = examples.select("Fix the bug in the parser and write a regression test for it")
    assert sorted(e.name for e in two.examples) == ["fix_repro", "repro_test"]


def test_the_strategy_can_settle_a_brief_that_names_no_kind():
    vague = "Help our team with the payments service"
    alone = examples.select(vague)
    assert not alone.fits and [e.name for e in alone.examples] == [examples.CLOSEST]
    picked = examples.select(vague, strategy='{"chosen": "write a failing pytest test per issue"}')
    assert picked.examples[0].kind == "writes_tests"


def test_reference_md_says_adapt_this_and_never_search_other_checkouts(tmp_path):
    ctx = nn.RunContext(tmp_path / "run")
    said = examples.write_reference(ctx, "Write a pytest test that reproduces the bug")
    text = ctx.read_text("reference.md")
    assert "repro_test" in said and "repro_test" in text
    assert "adapt this pattern; don't search other checkouts" in text
    assert "# --- ops.py ---" in text and "adversarial_samples.json" in text
    examples.write_reference(ctx, "Help our team with the payments service")
    text = ctx.read_text("reference.md")
    assert "No example is of this brief's kind" in text and "closest pattern" in text
    assert "## fix_repro/fix" in text


def test_a_new_package_gets_the_example_and_a_named_reference_keeps_its_own(tmp_path):
    """`create_ops.write_reference`: no reference named, the example of the brief's kind;
    a package it extends, that package's source, as before."""
    from refactory_dsh import create_ops

    ctx = nn.RunContext(tmp_path / "run")
    said = create_ops.write_reference(ctx, "", "", "Write a check script that detects the defect")
    assert "`check_writer`" in said and "## check_writer/write_check" in ctx.read_text("reference.md")
    said = create_ops.write_reference(ctx, "", "fix_pack/make_pass", "Write a check script")
    assert "fix_pack" in said and "check_writer" not in ctx.read_text("reference.md")


def test_the_strategy_review_picks_again_with_the_approach(tmp_path):
    """A brief that names no kind gets the closest example at prepare; the approved
    strategy's approach settles it at the strategy review (`create_ops.review_design`)."""
    from refactory_dsh import create_ops

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"brief": "Help our team with the payments service", "extends": "", "mode": ""})
    create_ops._reference_for_strategy(ctx, json.dumps(
        {"chosen": "write a report of the failed payments, citing each log line", "why": "", "nodes": [
            {"id": "fix", "kind": "op"}]}))
    assert "`input_report`" in ctx.facts["reference"]
    assert "## input_report/report" in ctx.read_text("reference.md")
    ctx.write_json("brief.json", {"brief": "x", "extends": "", "mode": "fix_pack/make_pass"})
    ctx.facts.pop("reference")
    create_ops._reference_for_strategy(ctx, "{}")
    assert "reference" not in ctx.facts, "a revision keeps the package it revises"


def test_the_builder_prompts_point_at_reference_md_in_one_line():
    from refactory_dsh import create
    from refactory_dsh.create import CreateMode
    from refactory_dsh.fast import CreateFastMode

    assert create.REFERENCE_LINE.count("\n") == 2 and len(create.REFERENCE_LINE) < 120
    for mode in (CreateMode(), CreateFastMode()):
        assert mode.graph().nodes["emit"].prompt_template.count(create.REFERENCE_LINE) == 1
    # Design mode is not given the examples.
    from refactory_dsh.design import DesignMode
    assert create.REFERENCE_LINE not in DesignMode().graph().nodes["emit"].prompt_template
