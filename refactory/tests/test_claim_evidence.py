"""A claim-driven tool's evidence (C56): before and after, and the honest "not reproducible".

`outcomes` gains the protocol a tool keeps its two checks of the claim with; the package
check (`claim_check`) refuses a claim-driven mode whose smoke keeps no before-run showing
the claim held, and runs it once more with the claim already satisfied, which must end
"not reproducible", change nothing and call no model. The fixture packages are real and
run in the sandbox: the plate modes of `test_empty_input_check`, acting on a claim about
their plates ("A1 reads 0.1").
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import claim_check, outcomes, package_check, sandbox
from test_empty_input_check import _READ, plate_files
from test_package_check import _run, plates, project  # noqa: F401  (fixtures)

NAME = "plate_pkg"


# ── the protocol ─────────────────────────────────────────────────────────────────────

def test_the_two_checks_are_kept_and_give_the_verdict(tmp_path):
    before = outcomes.record_claim(tmp_path, outcomes.BEFORE,
                                   outcomes.ClaimRun(holds=True, detail="1 failed", output="F"))
    assert before.holds
    outcomes.record_claim(tmp_path, outcomes.AFTER, outcomes.ClaimRun(holds=False, detail="ok"))
    kept = tmp_path / outcomes.RESULT_DIR
    assert json.loads((kept / "claim-before.json").read_text())["output"] == "F"
    assert json.loads((kept / outcomes.VERDICT_FILE).read_text()) == {"verdict": outcomes.RESOLVED}
    assert outcomes.read_claim(tmp_path, outcomes.AFTER).detail == "ok"


@pytest.mark.parametrize("before, after, verdict", [
    (None, None, outcomes.UNCHECKED),
    (outcomes.ClaimRun(holds=False, crashed=True), None, outcomes.UNCHECKED),
    (outcomes.ClaimRun(holds=False), None, outcomes.NOT_REPRODUCIBLE),
    (outcomes.ClaimRun(holds=False), outcomes.ClaimRun(holds=False), outcomes.NOT_REPRODUCIBLE),
    (outcomes.ClaimRun(holds=True), None, outcomes.STILL_HOLDS),
    (outcomes.ClaimRun(holds=True), outcomes.ClaimRun(holds=True), outcomes.STILL_HOLDS),
    (outcomes.ClaimRun(holds=True), outcomes.ClaimRun(holds=False, crashed=True),
     outcomes.UNCHECKED),
    (outcomes.ClaimRun(holds=True), outcomes.ClaimRun(holds=False), outcomes.RESOLVED),
])
def test_the_verdict_never_certifies_what_was_not_seen(before, after, verdict):
    assert outcomes.claim_verdict(before, after) == verdict


def test_the_platforms_satisfied_case_makes_the_claim_not_hold(tmp_path, monkeypatch):
    monkeypatch.setenv(outcomes.PROBE_ENV, outcomes.PROBE_SATISFIED)
    before = outcomes.record_claim(tmp_path, outcomes.BEFORE, outcomes.ClaimRun(holds=True))
    assert not before.holds
    assert outcomes.not_reproducible(tmp_path, before)["verdict"] == outcomes.NOT_REPRODUCIBLE
    kept = json.loads((tmp_path / outcomes.RESULT_DIR / "claim-before.json").read_text())
    assert kept["probe"] == outcomes.PROBE_SATISFIED and kept["holds"] is False


def test_a_crashed_check_is_not_the_claim_holding():
    crashed = outcomes.ScriptOutcome(returncode=1, stdout="", stderr="Traceback", crashed=True,
                                     error_type="ImportError")
    assert outcomes.claim_from_script(crashed) == outcomes.ClaimRun(
        holds=False, crashed=True, detail=crashed.summary, output="Traceback")
    failing = outcomes.ScriptOutcome(returncode=1, stdout="bug", stderr="", crashed=False)
    assert outcomes.claim_from_script(failing).holds
    assert not outcomes.claim_from_script(failing, holds_when_exit="zero").holds


# ── the package check ───────────────────────────────────────────────────────────────

#: A plate tool acting on the claim "A1 reads 0.1": it checks the claim first, stops
#: honestly when it does not hold, and otherwise writes corrected plates and checks again.
CLAIM = _READ + '''

def _wrong(paths):
    return any("A1,0.1" in p.read_text() for p in paths)


def summarise(ctx):
    from refactory_dsh import outcomes
    tables = _tables(ctx)
    if not tables:
        raise ValueError("no input: input_dir holds no CSV files")
    BEFORE_CHECK
    if not before.holds:
        outcomes.not_reproducible(ctx.workdir, before)
        ctx.write_json("summary.json", {"status": "not reproducible", "tables": [], "rows": 0})
        return {"rows": 0}
    fixed = ctx.workdir / "fixed"
    fixed.mkdir(exist_ok=True)
    for path in tables:
        (fixed / path.name).write_text(path.read_text().replace("A1,0.1", "A1,0.5"))
    outcomes.record_claim(ctx.workdir, outcomes.AFTER,
                          outcomes.ClaimRun(holds=_wrong(sorted(fixed.glob("*.csv")))))
    rows = _rows(tables)
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
'''
KEEPS = CLAIM.replace("BEFORE_CHECK", (
    "before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE,\n"
    "                                   outcomes.ClaimRun(holds=_wrong(tables), "
    "detail='A1 reads 0.1'))"))
#: Checks the claim but keeps no before-run.
NO_BEFORE = CLAIM.replace("BEFORE_CHECK", "before = outcomes.ClaimRun(holds=_wrong(tables))")
#: Keeps the before-run, but goes on to change things when the claim does not hold.
DOES_NOT_STOP = KEEPS.replace("    if not before.holds:\n", "    if False:\n")


def _claim_run(tmp_path, monkeypatch, ops: str, plates):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, ops), plates)
    brief = ctx.read_json("brief.json")
    ctx.write_json("brief.json", {**brief, "claim": "input_dir"})
    return ctx


def test_a_tool_that_keeps_its_evidence_and_stops_honestly_passes(tmp_path, project, plates,
                                                                   monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    receipt = ctx.read_json(claim_check.RECEIPT)
    assert receipt["status"] == "pass" and receipt["verdicts"] == [outcomes.NOT_REPRODUCIBLE]
    # The smoke kept both checks, in the run's result/ folder.
    smoke_run = Path(ctx.read_json("smoke.json")["workdir"])
    assert [p.name for p in sorted(smoke_run.rglob("result/claim-*.json"))] == [
        "claim-after.json", "claim-before.json"]


def test_a_tool_that_keeps_no_before_run_goes_back(tmp_path, project, plates, monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, NO_BEFORE, plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "smoke"
    assert "kept no before-run" in result.stdout


def test_a_tool_that_changes_things_on_a_satisfied_claim_goes_back(tmp_path, project, plates,
                                                                    monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, DOES_NOT_STOP, plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "claim"
    assert "kept an after-run" in result.stdout


def test_a_before_run_where_the_sample_claim_does_not_hold_goes_back(tmp_path, project,
                                                                   plates, monkeypatch):
    """The brief's sample must reproduce the claim: a before-run that does not show it
    holding certifies nothing."""
    (plates / "p1.csv").write_text("well,value\nA1,0.2\nA2,0.2\nA3,0.3\n")
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "smoke"
    assert "does not show the claim in `input_dir` holding" in result.stdout


def test_a_tool_without_a_claim_is_not_asked(tmp_path, project, plates, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, NO_BEFORE), plates)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert not ctx.exists(claim_check.RECEIPT)


def test_a_model_call_before_the_reproduction_is_a_finding(tmp_path, project, plates,
                                                          monkeypatch):
    """(d) The reproduction runs before any paid agent call: on a satisfied claim the run
    makes none."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def fake_smoke(identifier, workdir, **kwargs):
        assert kwargs["env"] == {outcomes.PROBE_ENV: outcomes.PROBE_SATISFIED}
        before = outcomes.ClaimRun(holds=False)
        outcomes.record_claim(workdir, outcomes.BEFORE, before)
        outcomes.not_reproducible(workdir, before)
        return sandbox.SandboxResult(ok=True, returncode=0, stdout="", elapsed_s=0.1,
                                     payload={"exit_ok": True, "model_calls": 2})

    monkeypatch.setattr(sandbox, "smoke", fake_smoke)
    with pytest.raises(claim_check.Finding, match="made 2 model call"):
        claim_check.run_satisfied(ctx, identifier=f"{NAME}/plate", check_input=False)


def test_the_strategys_claim_is_adopted_only_for_one_of_its_inputs(tmp_path):
    from refactory_dsh import create_ops, nn

    ctx = nn.RunContext(tmp_path)
    ctx.write_json("brief.json", {"name": "x", "brief": "fix the bug in report.txt"})
    create_ops._adopt_strategy_inputs(ctx, json.dumps({"inputs": ["repo", "report"],
                                                       "claim": "report"}))
    assert ctx.read_json("brief.json")["claim"] == "report"
    create_ops._adopt_strategy_inputs(ctx, json.dumps({"inputs": ["repo"], "claim": "report"}))
    assert "claim" not in ctx.read_json("brief.json")


def test_the_builder_and_the_strategy_are_told_briefly():
    from refactory_dsh.create import CreateMode

    graph = CreateMode().build()
    assert "outcomes.not_reproducible" in graph.nodes["emit"].prompt_template
    assert '"claim":' in graph.nodes["synthesize_strategy"].prompt_template
