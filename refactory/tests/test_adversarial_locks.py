"""A builder-declared adversarial case that found a defect is locked for the rest of the
run (C58, from m6: a builder rewrote a failing case four times instead of fixing its tool).

The package check records the case's content hash when it finds a defect
(`adversarial.lock`), and refuses as a fix-up any later attempt that changes or removes it
(`adversarial.lock_problems`): "this case found a defect; fix the tool, not the case". A new
case may still be added.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import adversarial
from refactory_dsh import create as create_module
from test_create_loop import NAME, PASSING_REVIEWS, _builder_prompts, _config, script
from test_empty_input_check import PLATE_ADVERSARIAL, REFUSES, plate_files
from test_package_check import COUNTS_ANY_FILE
from tests_support import OVERWATCH_PASS, FakeModel, render

CASE = json.loads(PLATE_ADVERSARIAL)[0]


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


def _package(tmp_path: Path, cases: list[dict], fixture: str = "no plates were measured\n") -> Path:
    root = tmp_path / "pkg"
    (root / "fixtures" / "no-plates").mkdir(parents=True, exist_ok=True)
    (root / "fixtures" / "no-plates" / "notes.txt").write_text(fixture)
    (root / adversarial.FILE).write_text(json.dumps(cases))
    return root


def test_a_locked_case_may_not_change_or_go_but_new_ones_may_come(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    root = _package(tmp_path, [CASE])
    adversarial.lock(run, [CASE], root)
    assert adversarial.lock_problems(run, root) == []
    # Another case beside it is fine.
    other = {**CASE, "name": "another", "knobs": {"input_dir": "./fixtures/no-plates"}}
    _package(tmp_path, [CASE, other])
    assert adversarial.lock_problems(run, root) == []
    # Its declaration changed, its fixture changed, or it went: each is refused.
    for cases, fixture, said in (
            ([{**CASE, "expect": "no_success"}], "no plates were measured\n", "was changed"),
            ([CASE], "A1,0.1\n", "was changed"),
            ([other], "no plates were measured\n", "was removed")):
        _package(tmp_path, cases, fixture)
        problems = adversarial.lock_problems(run, root)
        assert len(problems) == 1 and said in problems[0], problems
        assert adversarial.LOCKED in problems[0] and repr(CASE["name"]) in problems[0]
    # Locking again keeps the content it was first locked with.
    adversarial.lock(run, [{**CASE, "expect": "no_success"}], root)
    _package(tmp_path, [CASE])
    assert adversarial.lock_problems(run, root) == []


def test_a_builder_that_rewrites_its_failing_case_is_told_to_fix_the_tool(tmp_path, project):
    """The walker's create loop: the first build claims success on its own case, the second
    rewrites the case instead of the tool and is refused, the third fixes the tool."""
    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    claims = plate_files(NAME, COUNTS_ANY_FILE)
    rewritten = {adversarial.FILE: json.dumps([{**CASE, "expect": "no_success",
                                                "why": "a folder of notes is fine"}])}
    fixed = {"ops.py": plate_files(NAME, REFUSES)["ops.py"], adversarial.FILE: PLATE_ADVERSARIAL}
    model = FakeModel([*script()[:3], render(claims), render(rewritten), render(fixed),
                       *PASSING_REVIEWS, OVERWATCH_PASS])
    create_module.create(_config(tmp_path, requires_input="input_dir",
                                 samples=[f"input_dir={plates}"]), client=model)

    run = tmp_path / "run"
    records = [json.loads(line) for line in (run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [
        ("fixup_inline", "adversarial"), ("fixup_inline", "structure"), ("pass", "pass")]
    builds = _builder_prompts(model)
    assert len(builds) == 3
    fix = builds[2]
    assert "## What to fix\n" in fix, "third prompt is a self-check fix"
    told = fix.split("## What to fix\n", 1)[1].split("\n\nChange the files", 1)[0]
    assert f"the case {CASE['name']!r} was changed, but {adversarial.LOCKED}" in told
    assert json.loads((run / adversarial.LOCKS).read_text()).keys() == {CASE["name"]}
    assert json.loads((run / "create.json").read_text())["installed"] is True
