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


def test_a_check_send_back_marks_what_the_reviews_refused_as_an_earlier_builds(tmp_path):
    ctx = _Ctx(tmp_path, qa_gate="reloop: The judge sent the change back.",
               overwatch_review="(the judge's items are in the list above)")
    design_ops.reviews_were_earlier(ctx)
    design_ops.reviews_were_earlier(ctx)  # a second check send-back: marked once
    assert ctx.facts["qa_gate"] == (design_ops.EARLIER_REVIEWS
                                    + "reloop: The judge sent the change back.")
    assert ctx.facts["overwatch_review"] == "(the judge's items are in the list above)"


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


def test_a_run_no_coordinator_reported_on_still_has_a_report_from_its_records(tmp_path, capsys):
    run = _design_run(tmp_path)
    report = run / ending.FINAL_REPORT
    assert ending.say(run)
    text = report.read_text()
    assert "> Done. default_pack/design finished." in text
    assert "> Builds and checks: self-check passed after 4 builds · the check passed" in text
    assert "> Corrections: 0 given by the person; the judge found 1 of their 2 points met" in text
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


def test_the_check_gate_sending_a_build_back_marks_the_reviews_text(tmp_path):
    from refactory_dsh import nn
    from refactory_dsh.build_loop import CHECK_PREP, CHECK_VERDICT

    said = "reloop: The judge sent the change back."
    ctx = nn.RunContext(tmp_path, facts={"check": "true", "commit": "c1", "brief": "b",
                                         "artifact": str(tmp_path), "qa_gate": said})
    ctx.write_json(CHECK_PREP, {"attempt": "a2", "commit": "c1", "root": str(tmp_path)})
    ctx.write_json(CHECK_VERDICT, {"attempt": "a2", "command": "true", "verdict": "reloop",
                                   "reason": "tests failed"})
    assert design_ops.gate_check(ctx) == "reloop"
    assert ctx.facts["qa_gate"] == design_ops.EARLIER_REVIEWS + said
    assert ctx.facts["validation"].startswith("tests failed")
