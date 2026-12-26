"""What a run tells its builder and its person is what its records hold now: one defect
is one finding, the builder is shown whose word each send-back is and every correction,
and the run's report starts with the run's own record."""

from __future__ import annotations

import json
from pathlib import Path

from refactory_dsh import design_ops, ending, judges


class _Ctx:
    def __init__(self, workdir: Path, **facts: str) -> None:
        self.workdir = workdir
        self.facts: dict[str, str] = dict(facts)

    def set_fact(self, name: str, value: str) -> None:
        self.facts[name] = value


def _item(ids: str, **fields: str) -> dict[str, str]:
    return {"finding_id": ids, "source": "qa_director", "where": "pkg/fit.py:12",
            "what": "the flag is never set", "why": "the brief asks for it",
            "kind": "defect", "severity": "high", "breaks": "ask", **fields}


# ── one defect is one finding ────────────────────────────────────────────────────────────


def test_one_must_fix_item_accounts_for_every_finding_it_names():
    judgment = judges.Judgment(verdict="redo", must_fix=(_item("Q1, Q2 and R4"),))
    assert judges.unaccounted(judgment, ["Q1", "Q2", "R4", "Q3"]) == ["Q3"]


def test_one_dismissal_accounts_for_every_finding_it_names():
    judgment = judges.Judgment(verdict="pass", dismissed=(
        {"finding_id": "R1/Q1", "source": "code_reviewer", "finding": "restated",
         "why": "it does not reproduce", "not_a_finding": True, "rerun": "pytest: 9 passed"},))
    assert judges.unaccounted(judgment, ["R1", "Q1"]) == []


def test_a_finding_the_judge_kept_without_blocking_goes_back_as_the_judges_item_once():
    low = _item("Q3, R2", kind="test", severity="low", breaks="none")
    judgment = judges.Judgment(verdict="redo", must_fix=(low,))
    findings = [{"id": "Q3", "source": "qa_director", "text": "BLOCKING: no test for it"},
                {"id": "R2", "source": "code_reviewer", "text": "BLOCKING: no test for it"},
                {"id": "R9", "source": "code_reviewer", "text": "BLOCKING: crashes on empty"}]
    kept = design_ops._kept_findings(findings, judgment)
    assert kept[0] == low and [item["finding_id"] for item in kept] == ["Q3, R2", "R9"]
    assert kept[1]["severity"] == "high"  # one the judge never named stays as it was


_REREVIEW = """## Q4 — Flag contaminated wells | NOT MET for large re-rises
**fixed**
The flag is set now (`pytest tests/test_flags.py`: 4 passed).

## Q5 — Lag time | NOT MET when the curve is flat
**not_fixed**
BLOCKING: still returns 0.0 for a flat curve.

## Final density is NOT MET for a short plate
"""


def test_a_finding_a_re_review_restates_and_answers_fixed_is_not_open_again():
    found = design_ops.verdict_findings(_REREVIEW)
    assert len(found) == 2
    assert found[0].startswith("Q5") and found[1].startswith("Final density")


# ── what the builder is shown on a visit ─────────────────────────────────────────────────


def test_a_check_send_back_stops_the_judges_old_list_reading_as_what_to_fix(tmp_path):
    said = f"reloop: {design_ops.JUDGE_SENT_BACK}\n- [qa_director] pkg/fit.py:12: no flag"
    ctx = _Ctx(tmp_path, qa_gate=said, overwatch_review="(the judge's items are in the list above)")
    design_ops.judge_was_earlier(ctx)
    design_ops.judge_was_earlier(ctx)  # a second check send-back changes nothing more
    assert ctx.facts["qa_gate"] == (f"reloop: {design_ops.JUDGE_WAS_EARLIER}\n"
                                    "- [qa_director] pkg/fit.py:12: no flag")
    assert "Fix each" not in ctx.facts["qa_gate"]
    assert ctx.facts["overwatch_review"] == "(the judge's items are in the list above)"
    passed = _Ctx(tmp_path, qa_gate="(the judge passed)")
    design_ops.judge_was_earlier(passed)
    assert passed.facts["qa_gate"] == "(the judge passed)"


def test_a_send_back_lists_every_correction_the_ledger_holds(tmp_path):
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    review = ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.note("correction", "use Decimal")
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    ctx = _Ctx(run)
    assert design_ops.pick_gate_corrections(ctx) == "proceed"
    ledger.note("correction", "settle what an errored step means")  # given since
    assert [text for _, text in design_ops.gate_corrections_due(run)[1]] == [
        "use Decimal", "settle what an errored step means"]
    block = design_ops._brief_and_corrections_block(ctx)
    assert "- use Decimal\n\n- settle what an errored step means" in block


# ── the run's report ─────────────────────────────────────────────────────────────────────


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def _design_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    _write(run / ".refactory" / "spine-status.json", {"status": "done"})
    _write(run / ".refactory" / "run-config.json", {"mode": "default_pack/design"})
    _write(run / "facts.json", {"commit": "abc"})
    _write(run / "self-check-record.jsonl", "".join(
        json.dumps({"attempt": n, "outcome": outcome}) + "\n"
        for n, outcome in enumerate(["fail", "fail", "fail", "pass"], 1)))
    _write(run / "check-record.json", {"status": "pass", "attempt": 2})
    _write(run / judges.OVERWATCH_VERDICT, {"verdict": "pass", "corrections": [
        {"id": "ledger-3#1", "met": True}, {"id": "ledger-3#2", "met": False}]})
    return run


def _corrected(run: Path) -> None:
    """The person answers the plan gate with two messages: one numbered 1-2, one plain."""
    from refactory_dsh.steering import Ledger

    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    review = ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.note("correction", "1. use Decimal\n- also in totals\n2. keep the header")
    ledger.note("correction", "settle what an errored step means")
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)


def test_a_run_no_coordinator_reported_on_still_has_a_report_from_its_records(tmp_path, capsys):
    run = _design_run(tmp_path)
    _corrected(run)
    report = run / ending.FINAL_REPORT
    assert ending.say(run)
    text = report.read_text()
    assert "> Done. default_pack/design finished." in text
    assert "> Builds and checks: self-check passed after 4 builds · the check passed" in text
    assert "> Corrections: 3 given by the person; the judge found 1 of 2 points met" in text
    assert "Delivery:" not in text
    assert f"The run's full report: {report}" in capsys.readouterr().err


def test_a_finished_runs_report_starts_with_the_record_and_keeps_the_summary_below(tmp_path):
    run = _design_run(tmp_path)
    report = run / ending.FINAL_REPORT
    _write(report, "Pass (attempt 2). Best score 0/4 authored cases.\n")
    ending.say(run)
    ending.say(run)  # said again: stamped once
    text = report.read_text()
    assert text.count("<!-- run-outcome -->") == 1
    assert text.index("self-check passed after 4 builds") < text.index("Pass (attempt 2)")
    assert text.endswith("<!-- /run-outcome -->\n\nPass (attempt 2). Best score 0/4 authored cases.\n")


def test_a_package_runs_report_does_not_repeat_the_checks_its_ending_gives(tmp_path):
    run = _design_run(tmp_path)
    _write(run / ".refactory" / "run-config.json", {"mode": "default_pack/create"})
    _write(run / "create.json", {"package": "tool", "install_result": "installed"})
    ending.say(run)
    text = (run / ending.FINAL_REPORT).read_text()
    assert "> Done. Package tool installed (self-check passed after 4 builds" in text
    assert "Builds and checks" not in text


def test_a_dispute_named_with_another_finding_in_one_item_is_ruled(tmp_path, monkeypatch):
    from refactory_dsh import adversarial

    ruled: list[tuple[str, str]] = []
    monkeypatch.setattr(design_ops, "_round_findings", lambda ctx: [
        {"id": "D1", "case": "empty-input", "text": "BLOCKING: the builder changed the case"}])
    monkeypatch.setattr(adversarial, "rule",
                        lambda workdir, case, ruling, why, **said: ruled.append((case, ruling)))
    judgment = judges.Judgment(verdict="redo", must_fix=(_item("R1, D1"),))
    rejected, unruled = design_ops._rule_disputes(_Ctx(tmp_path), judgment)
    assert ruled == [("empty-input", adversarial.REJECTED)] and unruled == []
    assert rejected[0]["finding_id"] == "R1, D1"


def test_the_check_gate_sending_a_build_back_marks_the_judges_text(tmp_path):
    from refactory_dsh import nn
    from refactory_dsh.build_loop import CHECK_PREP, CHECK_VERDICT

    said = f"reloop: {design_ops.JUDGE_SENT_BACK}\n- pkg/fit.py:12: no flag"
    ctx = nn.RunContext(tmp_path, facts={"check": "true", "commit": "c1", "brief": "b",
                                         "artifact": str(tmp_path), "qa_gate": said})
    ctx.write_json(CHECK_PREP, {"attempt": "a2", "commit": "c1", "root": str(tmp_path)})
    ctx.write_json(CHECK_VERDICT, {"attempt": "a2", "command": "true", "verdict": "reloop",
                                   "reason": "tests failed"})
    assert design_ops.gate_check(ctx) == "reloop"
    assert ctx.facts["qa_gate"].startswith(f"reloop: {design_ops.JUDGE_WAS_EARLIER}\n- pkg/fit.py")
    assert ctx.facts["validation"].startswith("tests failed")


_OPEN_ANSWERS = ["Fixed-point totals are still floats", "**Fixed** in part only",
                 "rebutted by the builder, but the crash is still there", "**not_fixed**"]


def test_only_a_bare_status_word_closes_a_restated_finding():
    for answer in _OPEN_ANSWERS:
        text = f"## Q4 — Totals | NOT MET for large sums\n{answer}\n"
        assert len(design_ops.verdict_findings(text)) == 1, answer
    # A finding the review does not restate by an id is new, whatever follows it.
    assert len(design_ops.verdict_findings("## Totals are NOT MET for large sums\nfixed\n")) == 1
    for answer in ["fixed", "**Fixed**", "- rebutted.", "`fixed`"]:
        text = f"## Q4 — Totals | NOT MET for large sums\n\n{answer}\n"
        assert design_ops.verdict_findings(text) == [], answer


def test_a_dismissal_that_names_another_finding_in_its_reason_leaves_its_own_open():
    for why in ("Same defect as R1, already in must_fix as R1.",
                "Not the same as R1: a separate crash", "R1 covers a different file"):
        other = {"finding_id": "R4", "source": "code_reviewer", "finding": "returns []",
                 "why": why, "rerun": "confirmed", "not_a_finding": False}
        judgment = judges.Judgment(verdict="redo", must_fix=(_item("R1"),), dismissed=(other,))
        assert judges.unaccounted(judgment, ["R1", "R4"]) == ["R4"], why


def test_a_json_list_of_finding_ids_is_read_as_each_id():
    text = json.dumps({"verdict": "redo", "must_fix": [{**_item(""), "finding_id": ["Q1", "Q2"]}]})
    judgment = judges.parse(text, judges.OVERWATCH_VERDICTS, name="verdict")
    assert judges.unaccounted(judgment, ["Q1", "Q2", "Q3"]) == ["Q3"]


def test_the_report_says_what_delivery_did_with_the_result(tmp_path):
    from refactory_dsh import delivery

    run = _design_run(tmp_path)
    _write(run / delivery.RECORD, {"status": "kept local", "pull_request": "",
                                   "why": "the check failed on the merged result:\n 5 tests"})
    ending.say(run)
    assert ("> Delivery: kept local (the check failed on the merged result: 5 tests)"
            in (run / ending.FINAL_REPORT).read_text())
    _write(run / delivery.RECORD, {"status": "opened", "pull_request": "https://example.test/pull/7"})
    ending.say(run)
    assert "> Delivery: opened, https://example.test/pull/7\n" in (run / ending.FINAL_REPORT).read_text()


def test_the_report_says_why_each_authored_case_was_retired(tmp_path):
    from types import SimpleNamespace

    from refactory_dsh import success_author

    run = _design_run(tmp_path)
    _write(run / ".refactory" / "run-config.json", {"mode": "default_pack/create"})
    _write(run / "create.json", {"package": "tool", "install_result": "installed"})
    ctx = SimpleNamespace(workdir=run)
    for name, why in (("c2", "failed"), ("c1", "failed"), ("c3", "leaked")):
        _write(tmp_path / "sealed" / name / "case.json", {"id": name})
        entry = {"id": name, "path": str(tmp_path / "sealed" / name)}
        success_author._retire(ctx, entry, why)
        assert entry["retired"] is True
    _write(run / "authored-cases" / "c0" / "case.json", {"id": "c0"})  # an older run's
    ending.say(run)
    text = (run / ending.FINAL_REPORT).read_text()
    where = "(advisory; see authored-cases/ in the run folder)"
    assert f"> Failed earlier and not run again: 2 authored case(s), c1, c2 {where}" in text
    assert ("> Retired without being judged, because the package's code already held the "
            f"case's text: 1 authored case(s), c3 {where}") in text
    assert f"> Retired earlier and not run again: 1 authored case(s), c0 {where}" in text
    assert text.count("c3") == 1 and text.count("c0") == 1


def test_the_check_gate_declares_the_fact_its_send_back_rewords():
    """The walker refuses a step that sets a fact it does not declare (`_check_produces`)."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode

    for mode in (DesignMode, CreateMode):
        assert "qa_gate" in mode().build().nodes["gate_check"].produces
