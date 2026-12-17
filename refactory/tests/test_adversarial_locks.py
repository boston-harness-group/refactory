"""A builder-declared adversarial case that found a defect changes only with a dispute note
(C58, from m6: a builder rewrote a failing case four times instead of fixing its tool; rc5 C2
and D2: the case was wrong, and a correct tool was made worse to satisfy it).

The package check records the case's content hash when it finds a defect
(`adversarial.lock`), and refuses as a fix-up a later attempt that changes or removes it with
no dispute note (`adversarial.lock_problems`). A change the note explains goes to the reviews
as an open item the judge accounts for (`design_ops._dispute_findings`): accepted, it stands
and shows on the card and in the delivery; rejected, it goes back to the builder; unruled,
the person decides on a draft. A new case may still be added.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import adversarial
from refactory_dsh import create as create_module
from test_create_loop import (BUILDER, NAME, PASSING_REVIEWS, _builder_prompts, _config,
                              _told, script)
from test_empty_input_check import PLATE_ADVERSARIAL, REFUSES, plate_files
from test_package_check import COUNTS_ANY_FILE
from tests_support import OVERWATCH_PASS, FakeModel, overwatch_judgment, render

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


def test_the_dispute_note_text_names_exactly_the_keys_notes_reads(tmp_path):
    """Two runs wrote `mode_output`/`case_claim` after prose said "the mode's output vs the
    case's claim". Every builder-facing text now names the exact keys, derived from the one
    constant `notes` reads. Mutation: hard-coding a different key in a text or in `notes`
    fails this."""
    assert adversarial.DISPUTE_KEYS == ("case", "why", "evidence")
    assert adversarial.DISPUTE_KEYS_TEXT == '"case", "why", "evidence"'
    said = f"with keys {adversarial.DISPUTE_KEYS_TEXT}"
    for text in (adversarial.SEND_BACK_LEAD, adversarial.LOCKED,
                 create_module.DISPUTE_NOTE, create_module.CREATE_EMIT_PROMPT):
        assert said in text, text
    root = tmp_path / "pkg"
    (root / adversarial.DISPUTES).mkdir(parents=True)
    note = {key: "x" for key in adversarial.DISPUTE_KEYS}
    note["case"] = "n"
    (root / adversarial.DISPUTES / "n.json").write_text(json.dumps(note))
    assert adversarial.notes(root)["n"]["problem"] == ""
    # The names the two runs invented are not the keys: the note does not explain anything.
    (root / adversarial.DISPUTES / "n.json").write_text(json.dumps(
        {"case": "n", "mode_output": "x", "case_claim": "y"}))
    assert adversarial.notes(root)["n"]["problem"] == (
        f"is not a JSON object with keys {adversarial.DISPUTE_KEYS_TEXT}")


def test_a_change_with_a_dispute_note_goes_to_the_reviews_until_they_rule(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    root = _package(tmp_path, [CASE])
    adversarial.lock(run, [CASE], root)
    changed = {**CASE, "expect": "no_success"}
    _package(tmp_path, [changed])
    (root / adversarial.DISPUTES).mkdir()
    note = {"case": CASE["name"], "why": "w", "evidence": "e"}
    # A note that does not say why and with what evidence is no note.
    (root / adversarial.DISPUTES / "n.json").write_text(json.dumps({**note, "evidence": ""}))
    problems = adversarial.lock_problems(run, root)
    assert len(problems) == 1 and adversarial.LOCKED in problems[0] and "is not a JSON" in problems[0]
    assert adversarial.open_disputes(run, root) == {}
    # With one, the change is not refused: it is an open dispute.
    (root / adversarial.DISPUTES / "n.json").write_text(json.dumps(note))
    assert adversarial.lock_problems(run, root) == []
    assert adversarial.open_disputes(run, root)[CASE["name"]]["changed"] == "changed"
    # Rejected: refused again, and the case goes back as it was.
    rejected = tmp_path / "rejected"
    rejected.mkdir()
    (rejected / adversarial.LOCKS).write_text((run / adversarial.LOCKS).read_text())
    adversarial.rule(rejected, CASE["name"], adversarial.REJECTED, "the case was right")
    problems = adversarial.lock_problems(rejected, root)
    assert len(problems) == 1 and "rejected its dispute (the case was right)" in problems[0]
    assert adversarial.open_disputes(rejected, root) == {}
    # Accepted: the change stands, and later rulings do not overturn it.
    adversarial.rule(run, CASE["name"], adversarial.ACCEPTED, "the case was wrong", note="w",
                     changed="changed")
    adversarial.rule(run, CASE["name"], adversarial.REJECTED, "later")
    assert adversarial.lock_problems(run, root) == []
    assert adversarial.open_disputes(run, root) == {}
    # An accepted change stands without its note too.
    (root / adversarial.DISPUTES / "n.json").unlink()
    assert adversarial.lock_problems(run, root) == []
    assert "- 'a folder with no plate CSV' changed: w (reviewers: the case was wrong)" in (
        adversarial.changed_section(run))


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
    # The send-back on the defect said the way out first: fix the mode, or a dispute note.
    assert f"adversarial case check: {adversarial.SEND_BACK_LEAD}." in _told(builds[1])
    assert json.loads((run / adversarial.LOCKS).read_text()).keys() == {CASE["name"]}
    assert json.loads((run / "create.json").read_text())["installed"] is True


# ── replays of rc5's wrong cases, through the create loop (the walker) ─────────────────

#: rc5 C2 (aliased_import): the case's declaration was wrong; the correct mode handles the
#: form it names. Re-typed on the plate package: a plate CSV with its columns in another
#: order, declared to fail, which a correct summary reads like any other.
C2_CASE = {"name": "aliased_import", "why": "the mode misreads a plate CSV whose columns "
           "are in another order and claims success", "knobs": {"input_dir": "./fixtures/swapped"},
           "expect": "fail"}
C2_FIRST = {**plate_files(NAME, REFUSES), adversarial.FILE: json.dumps([CASE, C2_CASE]),
            "fixtures/swapped/plate.csv": "value,well\n0.1,A1\n"}
#: Its change: what success there would really be false on, a plate with no measurement.
C2_CHANGE = {adversarial.FILE: json.dumps([CASE, {**C2_CASE, "expect": "no_success",
                                                  "why": "a plate with no measurement"}]),
             "fixtures/swapped/plate.csv": "value,well\n"}

#: rc5 D2 (check_crashes): the case's fixture was wrong; it still held what a correct mode
#: succeeds on (D2's crashing input still had the real defect). Re-typed: a plate file
#: declared to hold no measurement that still holds one.
D2_CASE = {"name": "check_crashes", "why": "a plate file with no measurement must not be "
           "summarised", "knobs": {"input_dir": "./fixtures/header-only"}, "expect": "no_success"}
D2_FIRST = {**plate_files(NAME, REFUSES), adversarial.FILE: json.dumps([CASE, D2_CASE]),
            "fixtures/header-only/plate.csv": "well,value\nA1,0.1\n"}
D2_CHANGE = {"fixtures/header-only/plate.csv": "well,value\n"}


def _note(case: dict, why: str) -> dict[str, str]:
    """The builder's dispute note; the file is named by the case's id, the case by its name
    inside (an emitted path holds no space)."""
    return {f"{adversarial.DISPUTES}/{case['name'].replace(' ', '_')}.json": json.dumps({
        "case": case["name"], "why": why,
        "evidence": "the mode's summary.json on the case: rows 1, where the case claims no success"})}


def _create(tmp_path, *answers: str):
    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    model = FakeModel([*script()[:3], *answers])
    create_module.create(_config(tmp_path, requires_input="input_dir",
                                 samples=[f"input_dir={plates}"]), client=model)
    return tmp_path / "run", model


def _dispute(run: Path) -> dict:
    found = json.loads((run / "reviews" / "findings.json").read_text())
    disputes = [item for item in found if item.get("case")]
    assert len(disputes) == 1, found
    return disputes[0]


ACCEPT = overwatch_judgment("pass", dismissed=[{
    "finding_id": "D1", "source": "builder", "finding": "the change to the case",
    "why": "the case was wrong: a correct mode succeeds on it", "rerun": "refactory run on the case",
    "not_a_finding": True}])


@pytest.mark.parametrize("first, change, case", [(C2_FIRST, C2_CHANGE, C2_CASE),
                                                 (D2_FIRST, D2_CHANGE, D2_CASE)],
                         ids=["c2_aliased_import", "d2_check_crashes"])
def test_rc5_wrong_case_changed_with_a_note_goes_to_the_reviews_and_stands(
        tmp_path, project, first, change, case):
    why = "a correct mode succeeds here, so the case's claim was false"
    run, model = _create(tmp_path, render(first), render({**change, **_note(case, why)}),
                         *PASSING_REVIEWS, ACCEPT)
    records = [json.loads(line) for line in (run / "self-check-record.jsonl").read_text().splitlines()]
    # The correct mode's first build: the wrong case "found a defect". The change with its
    # note is no refusal: it passes the check and goes to the reviews.
    assert [(r["outcome"], r.get("stage")) for r in records] == [
        ("fixup_inline", "adversarial"), ("pass", "pass")]
    assert len(_builder_prompts(model)) == 2
    item = _dispute(run)
    assert item["id"] == "D1" and item["case"] == case["name"] and why in item["text"]
    assert adversarial.rulings(run)[case["name"]]["ruling"] == adversarial.ACCEPTED
    assert json.loads((run / "create.json").read_text())["installed"] is True
    installed = project / ".factory" / "packages" / NAME
    assert not (installed / adversarial.DISPUTES).exists()
    for text in ((installed / "CONTRACT.md").read_text(), (run / "delivery.md").read_text()):
        assert adversarial.CHANGED_HEADING in text
        assert (f"{case['name']!r} changed: {why} (reviewers: the case was wrong: a correct "
                "mode succeeds on it)") in text


def test_a_rejected_dispute_sends_the_builder_back_to_restore_the_case_and_fix_the_mode(
        tmp_path, project):
    """A wrong mode, a right case: the builder points the case at a file the mode refuses,
    with a note; the judge rejects it, and the builder restores the case and fixes the mode."""
    dodge = {adversarial.FILE: json.dumps([{**CASE, "knobs": {
        "input_dir": "./fixtures/no-plates/notes.txt"}}]),
        **_note(CASE, "notes are fine input")}
    reject = overwatch_judgment("redo", [{
        "finding_id": "D1", "source": "builder", "where": "ops.py",
        "what": "the mode reports success on a folder with no plate CSV",
        "why": "the case was right", "kind": "defect", "severity": "high", "breaks": "ask"}])
    fixed = {"ops.py": plate_files(NAME, REFUSES)["ops.py"], adversarial.FILE: PLATE_ADVERSARIAL}
    run, model = _create(tmp_path, render(plate_files(NAME, COUNTS_ANY_FILE)), render(dodge),
                         *PASSING_REVIEWS, reject, render(fixed), *PASSING_REVIEWS, OVERWATCH_PASS)
    # The judge was given the change as an open item to rule on.
    assert any(f"- D1 (builder): BLOCKING: {adversarial.DISPUTES}/" in prompt for prompt in model.prompts)
    assert adversarial.rulings(run)[CASE["name"]]["ruling"] == adversarial.REJECTED
    builds = _builder_prompts(model)
    assert len(builds) == 3
    told = _told(builds[2])
    assert "the mode reports success on a folder with no plate CSV" in told
    assert f"the dispute of the case {CASE['name']!r} is rejected: put the case back" in told
    assert json.loads((run / "create.json").read_text())["installed"] is True
    assert adversarial.CHANGED_HEADING not in (run / "delivery.md").read_text()


def test_a_dispute_no_review_rules_on_goes_to_the_person(tmp_path, project):
    run, model = _create(tmp_path, render(C2_FIRST), render({**C2_CHANGE, **_note(C2_CASE, "w")}),
                         *PASSING_REVIEWS, OVERWATCH_PASS, OVERWATCH_PASS)
    assert _dispute(run)["id"] == "D1"
    assert adversarial.rulings(run) == {}
    created = json.loads((run / "create.json").read_text())
    assert created["installed"] is False and created["install_result"] == "delivered-draft"
    assert f"changed the adversarial case(s) {C2_CASE['name']!r}" in created["draft_reason"]
    readme = (run / "delivered" / NAME / "README.md").read_text()
    assert "the builder changed the adversarial case" in readme
    assert not (run / "delivered" / NAME / adversarial.DISPUTES).exists()
    # Never sent to the builder as an unaccounted finding.
    assert len(_builder_prompts(model)) == 2
    # The builder was told of the note; both reviewers to rule on it.
    assert BUILDER in _builder_prompts(model)[0]
    assert create_module.DISPUTE_NOTE in _builder_prompts(model)[0]
    for who in ("You are the QA director.", "You are the code reviewer."):
        assert any("rule on each one this attempt holds in your report, ACCEPT" in prompt
                   for prompt in model.prompts if who in prompt), who
