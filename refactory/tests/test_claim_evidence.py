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
        holds=False, crashed=True, detail=crashed.summary, output="Traceback",
        deterministic=True, invocation={"holds_when_exit": "nonzero"})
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
    # The run on the sample passed; the headline names the check that did not, never
    # "the mode failed when run on the brief's samples" above a claim finding. It is the
    # send-back's own (in memory): the smoke's receipt is as the smoke wrote it.
    headline = result.payload["headline"]
    assert headline.startswith("the mode ran on the brief's samples, but its evidence for "
                               "its claim was missing or wrong: ")
    assert "kept no before-run" in headline and "failed when run" not in headline
    smoke = ctx.read_json("smoke.json")
    assert smoke["status"] == "pass" and "after_smoke" not in smoke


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


def _fake_satisfied(monkeypatch, *, deterministic: bool, calls: int):
    """A satisfied-claim run that stops honestly and spent ``calls`` model calls."""
    import os
    from unittest import mock

    def fake_smoke(identifier, workdir, **kwargs):
        assert kwargs["env"][outcomes.PROBE_ENV] == outcomes.PROBE_SATISFIED
        with mock.patch.dict(os.environ, kwargs["env"]):
            before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.ClaimRun(
                holds=True, deterministic=deterministic))
            outcomes.not_reproducible(workdir, before)
        return sandbox.SandboxResult(ok=True, returncode=0, stdout="", elapsed_s=0.1,
                                     payload={"exit_ok": True, "model_calls": calls})

    monkeypatch.setattr(sandbox, "smoke", fake_smoke)


def test_a_model_call_before_a_check_that_was_not_given_is_allowed(tmp_path, project,
                                                                   plates, monkeypatch):
    """(d) Only a GIVEN reproduction (a file the platform copied in) must run before any
    paid agent call; a test or script of the mode's own may follow one (an agent may
    write it). Fails on fe9183c270, which refused a check that named no agent's file."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _fake_satisfied(monkeypatch, deterministic=True, calls=2)
    receipt = claim_check.run_satisfied(ctx, identifier=f"{NAME}/plate", check_input=False)
    assert receipt["status"] == "pass" and receipt["reproduction"] == {"given": []}


def test_a_claim_only_a_model_can_judge_may_call_one(tmp_path, project, plates, monkeypatch):
    """C56 review: a feature request's "already satisfied" may take a model's judgement;
    it must still report honestly and change nothing."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _fake_satisfied(monkeypatch, deterministic=False, calls=2)
    assert claim_check.run_satisfied(ctx, identifier=f"{NAME}/plate",
                                     check_input=False)["status"] == "pass"


#: Writes the claim's before-run by hand, not through `outcomes`.
BY_HAND = KEEPS.replace("    if not before.holds:\n", (
    "    import json\n"
    "    (ctx.workdir / 'result' / 'claim-before.json').write_text(json.dumps("
    "{'stage': 'before', 'holds': True}))\n"
    "    if not before.holds:\n"), 1)
#: A deterministic check that reads the plate, its outcome flipped to "holding" by hand.
_SCRIPT = (
    "import sys, dataclasses\n"
    "    script = ctx.workdir / 'check_claim.py'\n"
    "    script.write_text('import sys, pathlib\\n'\n"
    "                      'sys.exit(1 if \"A1,0.1\" in pathlib.Path(sys.argv[1]).read_text() else 0)\\n')\n"
    "    run = outcomes.claim_from_script(outcomes.run_script(\n"
    "        [sys.executable, str(script), str(tables[0])], cwd=ctx.workdir))\n")
HONEST_SCRIPT = CLAIM.replace("BEFORE_CHECK", _SCRIPT + (
    "    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, run)"))
#: Its check finds the claim not holding (it exits 0), but it keeps "holding".
FLIPPED_SCRIPT = CLAIM.replace("BEFORE_CHECK", _SCRIPT.replace(
    "sys.exit(1 if", "sys.exit(0 if") + (
    "    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE,\n"
    "                                   dataclasses.replace(run, holds=True))"))
#: On a satisfied claim, writes into its copy of the input, or fails.
WRITES_COPY = KEEPS.replace("        outcomes.not_reproducible(ctx.workdir, before)\n", (
    "        outcomes.not_reproducible(ctx.workdir, before)\n"
    "        (tables[0].parent / 'touched.txt').write_text('x')\n"), 1)
FAILS = KEEPS.replace("        outcomes.not_reproducible(ctx.workdir, before)\n", (
    "        raise RuntimeError('nothing to do')\n"), 1)


def test_a_claim_file_written_by_hand_goes_back(tmp_path, project, plates, monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, BY_HAND, plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and "claim-before.json were not written by `outcomes`" in result.stdout


def test_a_deterministic_before_run_is_run_again_and_must_agree(tmp_path, project, plates,
                                                              monkeypatch):
    honest = _claim_run(tmp_path, monkeypatch, HONEST_SCRIPT, plates)
    assert package_check.check(honest, attempt="a1").ok
    flipped = _claim_run(tmp_path / "f", monkeypatch, FLIPPED_SCRIPT, plates)
    result = package_check.check(flipped, attempt="a2")
    assert not result.ok and "its check run again on the original says it does not" in \
        result.stdout


def test_a_before_run_that_cannot_be_run_again_is_advice(tmp_path, project, plates,
                                                         monkeypatch):
    from refactory_dsh import hygiene

    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    assert package_check.check(ctx, attempt="a1").ok
    assert "names no check to run again" in ctx.read_text(hygiene.ADVICE)


@pytest.mark.parametrize("ops, problem", [(WRITES_COPY, "wrote into its copy of the input"),
                                          (FAILS, "the run did not end ok")])
def test_a_satisfied_claim_run_that_writes_or_fails_goes_back(tmp_path, project, plates,
                                                              monkeypatch, ops, problem):
    ctx = _claim_run(tmp_path, monkeypatch, ops, plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "claim" and problem in result.stdout


def _signed_before(folder: Path, monkeypatch, key: str, run: outcomes.ClaimRun) -> None:
    monkeypatch.setenv(outcomes.KEY_ENV, key)
    outcomes.record_claim(folder, outcomes.BEFORE, run)
    monkeypatch.delenv(outcomes.KEY_ENV)


def test_one_holding_before_run_among_a_runs_passes_and_a_crashed_one_does_not(tmp_path,
                                                                             monkeypatch):
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"claim": "input_dir"})
    smoke = tmp_path / "smoke"
    ctx.write_json("smoke.json", {"workdir": str(smoke)})
    _signed_before(smoke / "item-1", monkeypatch, "k", outcomes.ClaimRun(holds=False))
    _signed_before(smoke / "item-2", monkeypatch, "k",
                   outcomes.ClaimRun(holds=True, detail="checked"))
    _signed_before(smoke / "input-copies" / "x", monkeypatch, "k",
                   outcomes.ClaimRun(holds=False, crashed=True))
    assert claim_check.check_before(ctx, key="k")      # advice: it cannot be run again
    crashed = tmp_path / "crashed"
    ctx.write_json("smoke.json", {"workdir": str(crashed)})
    _signed_before(crashed, monkeypatch, "k", outcomes.ClaimRun(holds=True, crashed=True))
    with pytest.raises(claim_check.Finding, match="its check crashed"):
        claim_check.check_before(ctx, key="k")


def test_a_before_run_with_nothing_behind_it_goes_back(tmp_path, monkeypatch):
    """A before-run that holds=True but has no invocation, no output, and no detail is
    rejected: it ran nothing and kept no evidence. A model-judged claim (one with
    detail) passes through as advice.

    Mutation: remove the ran_nothing+no-detail branch in check_before → the empty
    ClaimRun passes instead of raising Finding."""
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"claim": "input_dir"})
    smoke = tmp_path / "smoke-empty"
    ctx.write_json("smoke.json", {"workdir": str(smoke)})
    # A before-run with holds=True but nothing behind it.
    _signed_before(smoke, monkeypatch, "k",
                   outcomes.ClaimRun(holds=True))
    with pytest.raises(claim_check.Finding, match="no evidence"):
        claim_check.check_before(ctx, key="k")

    # A model-judged claim: holds=True, has detail but no invocation → passes (advice).
    smoke2 = tmp_path / "smoke-model"
    ctx.write_json("smoke.json", {"workdir": str(smoke2)})
    _signed_before(smoke2, monkeypatch, "k",
                   outcomes.ClaimRun(holds=True, detail="model says the bug is there"))
    advice = claim_check.check_before(ctx, key="k")
    assert advice  # returns advice, not a Finding


def test_not_reproducible_needs_a_before_check_that_did_not_hold(tmp_path):
    for before in (None, outcomes.ClaimRun(holds=True),
                   outcomes.ClaimRun(holds=False, crashed=True)):
        with pytest.raises(ValueError, match="not_reproducible needs"):
            outcomes.not_reproducible(tmp_path, before)


def test_a_crashed_script_never_holds_whichever_exit_means_holding():
    crashed = outcomes.ScriptOutcome(returncode=0, stdout="", stderr="", crashed=True)
    assert not outcomes.claim_from_script(crashed, holds_when_exit="zero").holds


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


# ── re-run against the input copy, not the mutated worktree ─────────────────

def test_rerun_uses_input_copy_when_worktree_was_patched(tmp_path):
    """A mode patches its worktree after recording the before-check. The re-run
    must use the immutable input copy, not the patched worktree, so the check
    still agrees with the recorded 'claim held'.

    Mutation: remove input-copy cwd substitution in _confirm → false disagreement."""
    import sys
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"claim": "target"})
    smoke_workdir = tmp_path / "smoke" / "abc"
    input_copy = smoke_workdir / "input-copies" / "knob-target"
    input_copy.mkdir(parents=True)
    (input_copy / "file.txt").write_text("BUG\n")
    worktree = tmp_path / "worktrees" / "target-abc" / "run-def"
    worktree.mkdir(parents=True)
    (worktree / "file.txt").write_text("FIXED\n")
    script = (f"{sys.executable} -c \"import sys, pathlib; "
              "sys.exit(1 if 'BUG' in pathlib.Path('file.txt').read_text() else 0)\"")
    before = outcomes.ClaimRun(
        holds=True, detail="bug found", deterministic=True,
        invocation={"kind": "script", "cmd": script,
                    "cwd": str(worktree), "holds_when_exit": "nonzero"})
    reason, advice = claim_check._confirm(ctx, before, [], "target",
                                          smoke_workdir=smoke_workdir)
    assert not reason, f"should agree using input copy: {reason}"


def test_a_genuinely_false_claim_is_still_caught(tmp_path):
    """When the claim does not hold on the original either, the re-run detects
    the disagreement even when cwd is redirected to the input copy.

    Mutation: always skip re-run → false claims pass uncaught."""
    import sys
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"claim": "target"})
    smoke_workdir = tmp_path / "smoke" / "abc"
    input_copy = smoke_workdir / "input-copies" / "knob-target"
    input_copy.mkdir(parents=True)
    (input_copy / "file.txt").write_text("ALL CLEAR\n")
    worktree = tmp_path / "worktrees" / "target-abc" / "run-def"
    worktree.mkdir(parents=True)
    (worktree / "file.txt").write_text("ALL CLEAR\n")
    script = (f"{sys.executable} -c \"import sys, pathlib; "
              "sys.exit(1 if 'BUG' in pathlib.Path('file.txt').read_text() else 0)\"")
    before = outcomes.ClaimRun(
        holds=True, detail="claimed bug", deterministic=True,
        invocation={"kind": "script", "cmd": script,
                    "cwd": str(worktree), "holds_when_exit": "nonzero"})
    reason, _advice = claim_check._confirm(ctx, before, [], "target",
                                           smoke_workdir=smoke_workdir)
    assert reason and "does not" in reason, f"false claim must be caught: {reason}"


def test_rerun_redirects_cmd_args_away_from_worktree(tmp_path):
    """D1 w10 shape: the script takes the worktree path as a command argument. Redirecting
    cwd alone is not enough — the cmd args must also point to the immutable copy.

    Mutation: remove cmd-argument redirect in _redirect_to_immutable → cmd[2] still
    points to the patched worktree."""
    import sys

    smoke = tmp_path / "smoke" / "d1w10"
    input_copy = smoke / "input-copies" / "knob-target"
    input_copy.mkdir(parents=True)

    wt = smoke / ".refactory" / "worktrees" / "knob-target-2c87e6be" / "run-e46f714da3e8"
    wt.mkdir(parents=True)

    invocation = {"kind": "script",
                  "cmd": [sys.executable,
                          str(smoke / "inputs" / "reproducer" / "r1_overlap.py"),
                          str(wt)],
                  "cwd": str(wt), "holds_when_exit": "zero"}
    result = claim_check._redirect_to_immutable(invocation, smoke, "target")
    assert result["cwd"] == str(input_copy)
    assert result["cmd"][2] == str(input_copy), (
        f"cmd arg must redirect to input copy, got {result['cmd'][2]}"
    )
    assert result["cmd"][1] == invocation["cmd"][1], "script path should not change"


def test_snapshot_at_claim_time_creates_baseline(tmp_path):
    """record_claim snapshots a worktree cwd to claim-baseline for the re-run safety net.

    Mutation: remove _snapshot_worktree_cwd call → no baseline, re-run falls back to
    the patched worktree."""
    wt = tmp_path / "smoke" / ".refactory" / "worktrees" / "knob-target-aa" / "run-bb"
    wt.mkdir(parents=True)
    (wt / "data.txt").write_text("original\n")

    run = outcomes.ClaimRun(holds=True, detail="ok", deterministic=True,
                            invocation={"kind": "script", "cmd": "true",
                                        "cwd": str(wt), "holds_when_exit": "zero"})
    outcomes.record_claim(tmp_path / "smoke", outcomes.BEFORE, run)
    baseline = tmp_path / "smoke" / "claim-baseline"
    assert baseline.is_dir(), "claim-baseline should be created at claim time"
    assert (baseline / "data.txt").read_text() == "original\n"


def test_check_from_a_removed_throwaway_copy_reruns_on_the_original(tmp_path):
    """The mode ran its claim check from a throwaway copy it made (as the D2 brief asks),
    with a script it wrote there, then removed the copy. The re-run must still find the
    script, on the person's original files (wave-18 repro: the re-run moved to
    input-copies/, lacked checks/check_defect.py, crashed with CannotStart and sent the
    builder back). Mutations: `run_script` keeping no files, or the redirect ignoring
    them, fails this."""
    import shutil

    smoke = tmp_path / "smoke"
    copy = smoke / "throwaway-copy"
    (copy / "checks").mkdir(parents=True)
    (copy / "checks" / "check_defect.py").write_text(
        "import pathlib, sys\nsys.exit(0 if 'original' in pathlib.Path('app.py').read_text() else 1)\n")
    (copy / "app.py").write_text("patched = True\n")
    original = smoke / "input-copies" / "knob-defect_report"
    original.mkdir(parents=True)
    (original / "app.py").write_text("original = True\n")

    import sys
    ran = outcomes.run_script([sys.executable, "checks/check_defect.py"], copy)
    assert ran.invocation["files"] == {
        "checks/check_defect.py": (copy / "checks" / "check_defect.py").read_text()}
    shutil.rmtree(copy)  # the mode cleans up after itself

    result = claim_check._redirect_to_immutable(ran.invocation, smoke, "defect_report")
    target = Path(result["cwd"])
    assert (target / "checks" / "check_defect.py").is_file(), target
    assert (target / "app.py").read_text() == "original = True\n", "the person's original"
    again = outcomes.run_script(result["cmd"], target)
    assert again.returncode == 0 and not again.crashed, again


def test_check_reruns_on_the_input_its_folder_was_copied_from(tmp_path):
    """D2: the claim names the defect report, but the check ran in a copy of the
    repository and imports the repository's package. The re-run must use the original
    repository, not the defect report (wave-18 repro: ModuleNotFoundError 'filekit').
    Mutation: always using the claim's own input copy fails this."""
    import shutil
    import sys

    smoke = tmp_path / "smoke"
    repo = smoke / "input-copies" / "knob-target"
    (repo / "filekit").mkdir(parents=True)
    (repo / "filekit" / "__init__.py").write_text("STATE = 'original'\n")
    (repo / "README.md").write_text("repo\n")
    report = smoke / "input-copies" / "knob-defect_report"
    report.mkdir(parents=True)
    (report / "description.md").write_text("the defect\n")
    copy = smoke / "throwaway-copy"
    shutil.copytree(repo, copy)
    (copy / "filekit" / "__init__.py").write_text("STATE = 'patched'\n")
    (copy / "check.py").write_text(
        "import sys, filekit\nsys.exit(0 if filekit.STATE == 'original' else 1)\n")

    ran = outcomes.run_script([sys.executable, "check.py"], copy)
    shutil.rmtree(copy)
    result = claim_check._redirect_to_immutable(ran.invocation, smoke, "defect_report")
    assert (Path(result["cwd"]) / "filekit").is_dir(), result["cwd"]
    again = outcomes.run_script(result["cmd"], result["cwd"])
    assert again.returncode == 0 and not again.crashed, (again.returncode, again.message)


def test_run_script_keeps_only_relative_files_inside_its_folder(tmp_path):
    """Absolute paths, paths leaving the folder, flags and big files are not kept."""
    import sys

    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "ok.py").write_text("pass\n")
    (tmp_path / "w" / "big.py").write_text("#" * (300 * 1024))
    (tmp_path / "outside.py").write_text("pass\n")
    ran = outcomes.run_script([sys.executable, "ok.py", "-q", "../outside.py", "big.py",
                               str(tmp_path / "outside.py")], tmp_path / "w")
    assert set(ran.invocation.get("files") or {}) == {"ok.py"}


def test_run_script_keeps_a_file_named_in_full_inside_its_folder_by_its_path_there(tmp_path):
    """A script run by its full path inside the folder it runs in is kept as if named
    relatively, so a removed throwaway copy's check can still be read (`claim_check`).

    Mutation: skip absolute paths again → nothing is kept."""
    import sys

    (tmp_path / "w" / "checks").mkdir(parents=True)
    (tmp_path / "w" / "checks" / "c.py").write_text("pass\n")
    ran = outcomes.run_script([sys.executable, str(tmp_path / "w" / "checks" / "c.py")],
                              tmp_path / "w")
    assert ran.invocation.get("files") == {"checks/c.py": "pass\n"}


def test_rerun_falls_back_to_baseline_when_no_input_copy(tmp_path):
    """When input-copies/knob-{knob} does not exist, the re-run uses claim-baseline.

    Mutation: remove baseline fallback in _redirect_to_immutable → invocation unchanged,
    still points to the patched worktree."""
    import sys

    smoke = tmp_path / "smoke" / "noinput"
    baseline = smoke / "claim-baseline"
    baseline.mkdir(parents=True)

    wt = smoke / ".refactory" / "worktrees" / "knob-target-cc" / "run-dd"
    wt.mkdir(parents=True)

    invocation = {"kind": "script",
                  "cmd": [sys.executable, "check.py", str(wt)],
                  "cwd": str(wt), "holds_when_exit": "zero"}
    result = claim_check._redirect_to_immutable(invocation, smoke, "target")
    assert result["cwd"] == str(baseline), (
        f"should fall back to claim-baseline, got {result['cwd']}"
    )
    assert result["cmd"][2] == str(baseline), (
        f"cmd arg must redirect to baseline, got {result['cmd'][2]}"
    )


def test_redirect_merges_authored_script_from_baseline(tmp_path):
    """D2 w15a shape: the mode authored checks/check_defect.py into the worktree before
    the claim.  input-copies has the person's untouched input (with app.py); claim-baseline
    has both app.py and the authored script.  The redirect must merge baseline-only files
    into input-copy so the script runs and sees the original unpatched app.py.

    Mutation: remove the baseline overlay in _redirect_to_immutable → the authored script
    is missing from the redirect target → CannotStart."""
    smoke = tmp_path / "smoke" / "d2w15"
    input_copy = smoke / "input-copies" / "knob-defect"
    input_copy.mkdir(parents=True)
    (input_copy / "app.py").write_text("original = True\n")

    baseline = smoke / "claim-baseline"
    baseline.mkdir(parents=True)
    (baseline / "app.py").write_text("original = True\n")
    (baseline / "checks").mkdir()
    (baseline / "checks" / "check_defect.py").write_text("import app\n")

    wt = smoke / ".refactory" / "worktrees" / "knob-defect-ab" / "run-cd"
    wt.mkdir(parents=True)
    (wt / "app.py").write_text("patched = True\n")
    (wt / "checks").mkdir()
    (wt / "checks" / "check_defect.py").write_text("import app\n")

    invocation = {"kind": "script",
                  "cmd": ["python", "checks/check_defect.py"],
                  "cwd": str(wt), "holds_when_exit": "nonzero"}
    result = claim_check._redirect_to_immutable(invocation, smoke, "defect")
    merged = Path(result["cwd"])
    assert "merged-claim" in str(merged), f"should use merged dir, got {merged}"
    assert (merged / "checks" / "check_defect.py").is_file(), "authored script must be present"
    assert (merged / "app.py").read_text() == "original = True\n", (
        "input-copy's app.py must NOT be overwritten by baseline"
    )


def test_redirect_baseline_does_not_overwrite_input(tmp_path):
    """A baseline edit to an EXISTING input file must NOT be used — input-copy is truth.

    Mutation: overlay baseline unconditionally (without the exists() guard) →
    input-copy's file gets overwritten by baseline's version."""
    smoke = tmp_path / "smoke" / "edit"
    input_copy = smoke / "input-copies" / "knob-target"
    input_copy.mkdir(parents=True)
    (input_copy / "main.py").write_text("original\n")

    baseline = smoke / "claim-baseline"
    baseline.mkdir(parents=True)
    (baseline / "main.py").write_text("pre-claim edit\n")

    wt = smoke / ".refactory" / "worktrees" / "knob-target-ab" / "run-cd"
    wt.mkdir(parents=True)

    invocation = {"kind": "script", "cmd": ["python", "main.py"],
                  "cwd": str(wt), "holds_when_exit": "zero"}
    result = claim_check._redirect_to_immutable(invocation, smoke, "target")
    target = Path(result["cwd"])
    assert (target / "main.py").read_text() == "original\n", (
        "input-copy version must win over baseline"
    )


def test_git_pointer_excluded_from_baseline_and_merged(tmp_path):
    """A worktree's .git file (pointer to the main repo) must not leak into
    claim-baseline or merged-claim, or a re-run script calling git resolves
    the patched repo.

    Mutation: drop ".git" from ignore_patterns in _snapshot_worktree_cwd →
    .git appears in baseline → merged-claim inherits it."""
    from refactory_dsh import outcomes

    smoke = tmp_path / "smoke" / "git-leak"
    wt = smoke / ".refactory" / "worktrees" / "knob-defect-ab" / "run-cd"
    wt.mkdir(parents=True)
    (wt / "app.py").write_text("code\n")
    (wt / ".git").write_text("gitdir: /repo/.git/worktrees/wt\n")

    invocation = {"kind": "script", "cmd": ["python", "app.py"],
                  "cwd": str(wt), "holds_when_exit": "nonzero"}
    outcomes._snapshot_worktree_cwd(smoke, invocation)
    baseline = smoke / "claim-baseline"
    assert baseline.is_dir(), "baseline must be created"
    assert not (baseline / ".git").exists(), "baseline must not contain .git"

    input_copy = smoke / "input-copies" / "knob-defect"
    input_copy.mkdir(parents=True)
    (input_copy / "app.py").write_text("original\n")

    result = claim_check._redirect_to_immutable(invocation, smoke, "defect")
    merged = Path(result["cwd"])
    assert "merged-claim" in str(merged)
    assert not (merged / ".git").exists(), "merged dir must not contain .git"


def test_rerun_adds_invocation_cwd_to_pythonpath(tmp_path):
    """D1 w11 shape: _rerun must put the invocation's cwd into PYTHONPATH so the target
    repo's own packages are importable in the sandbox subprocess.

    Mutation: remove inv_cwd PYTHONPATH addition in _rerun → target cwd missing."""
    from unittest import mock

    from refactory_dsh import sandbox

    target_cwd = str(tmp_path / "repo")
    invocation = {"kind": "script", "cmd": ["python", "check.py"],
                  "cwd": target_cwd, "holds_when_exit": "zero"}
    captured_env = {}

    def fake_sandboxed(code, *, workdir, env=None, **kw):
        captured_env.update(env or {})
        return sandbox.SandboxResult(ok=True, returncode=0, stdout="null\n",
                                     stderr="", timed_out=False, elapsed_s=0.1,
                                     timeout_s=300, progress="")

    with mock.patch.object(sandbox, "run_sandboxed", side_effect=fake_sandboxed):
        claim_check._rerun(invocation, tmp_path / "scratch")

    pp = captured_env.get("PYTHONPATH", "")
    assert target_cwd in pp.split(":"), (
        f"invocation cwd must be in PYTHONPATH passed to run_sandboxed, got: {pp}"
    )


def test_run_sandboxed_prepends_pythonpath(tmp_path):
    """sandbox.run_sandboxed must prepend refactory's root to PYTHONPATH, not replace it,
    so callers' paths (like a target repo) survive into the subprocess.

    Mutation: revert prepend to replace → existing PYTHONPATH entries lost."""
    from refactory_dsh import sandbox

    code = "import os, json; print(json.dumps(os.environ.get('PYTHONPATH', '')))"
    existing = "/fake/target/repo:/other/path"
    result = sandbox.run_sandboxed(code, workdir=tmp_path / "sb",
                                   env={"PYTHONPATH": existing}, timeout_s=10)
    pp = json.loads(result.stdout.strip())
    parts = pp.split(":")
    assert "/fake/target/repo" in parts, f"existing PYTHONPATH entry lost: {pp}"
    assert "/other/path" in parts, f"existing PYTHONPATH entry lost: {pp}"


def test_a_check_run_again_keeps_a_jvm_s_files_in_its_own_folder(tmp_path):
    """The kept check is run again outside the run's shield. A check that starts a JVM (a
    Maven build) then read the person's ``~/.m2/settings.xml`` and wrote their repository.
    It gets the folders a confined run's JVM gets, in the re-run's own folder. As in the
    smoke, only the check of a package that declares tools has no address-space cap.

    Mutation: drop ``forwarded`` from `claim_check._rerun` → no JAVA_TOOL_OPTIONS names it."""
    import sys

    from refactory_dsh import claim_check

    probe = ("import os, resource, sys; print(os.environ.get('JAVA_TOOL_OPTIONS')); "
             "print('AS', resource.getrlimit(resource.RLIMIT_AS)[0]); sys.exit(1)")
    invocation = {"kind": "script", "cmd": [sys.executable, "-c", probe], "cwd": str(tmp_path)}
    where = tmp_path / "claim-rerun" / "before"
    again = claim_check._rerun(invocation, where, tools=True)
    assert again["holds"] and not again["crashed"], again
    for option in (f"-Djava.io.tmpdir={where / 'tmp'}", f"-Duser.home={where / 'cache' / 'jvm-home'}",
                   f"-Dmaven.repo.local={where / 'cache' / 'm2' / 'repository'}", "-Xmx"):
        assert option in again["output"], (option, again["output"])
    if sys.platform == "linux":
        assert "AS -1" in again["output"], again["output"]
        capped = claim_check._rerun(invocation, tmp_path / "claim-rerun" / "python")
        assert f"AS {sandbox.DEFAULT_MEMORY_MB * 1024 * 1024}" in capped["output"], capped["output"]


# ── given reproduction scoped to claim input ──────────────────────────────────────

def test_given_reproduction_scoped_to_claim_input(tmp_path):
    """A runner inside another input (e.g. target) is not the given reproduction: only
    files in the brief's claim input count. A reproduction inside the claim input still
    counts.

    Mutation: remove ``claim`` filtering in given_reproduction → the runner in target
    is wrongly flagged as given."""
    import hashlib

    copies = tmp_path / "input-copies"
    # Set up two inputs: bug_report (the claim) and target (another input).
    claim_dir = copies / "knob-bug_report"
    claim_dir.mkdir(parents=True)
    (claim_dir / "report.txt").write_text("the bug is here\n")

    target_dir = copies / "knob-target"
    target_dir.mkdir(parents=True)
    runner = target_dir / "build.sh"
    runner.write_text("#!/bin/bash\nexit 0\n")
    runner.chmod(0o755)

    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()

    snapshot = {
        "knob-bug_report/report.txt": f"{sha('the bug is here\n')}:644",
        "knob-target/build.sh": f"{sha('#!/bin/bash\nexit 0\n')}:755",
    }

    # An invocation that ran build.sh from the target input.
    invocation_runner = {
        "kind": "script",
        "cmd": ["bash", str(runner)],
        "cwd": str(target_dir),
    }
    # With claim scoping: the runner is NOT in the claim input → not given.
    result = claim_check.given_reproduction(
        [invocation_runner], copies=copies, snapshot=snapshot,
        run_dir=tmp_path / "run", claim="bug_report")
    assert result == [], f"runner in target must not be given, got {result}"

    # Without claim scoping (legacy): the runner IS in the copies → given.
    result_legacy = claim_check.given_reproduction(
        [invocation_runner], copies=copies, snapshot=snapshot,
        run_dir=tmp_path / "run")
    assert result_legacy, "without claim scoping, runner in copies should be given"

    # An invocation that ran a file from the claim input → still given.
    repro = claim_dir / "repro.sh"
    repro.write_text("#!/bin/bash\nexit 1\n")
    snapshot["knob-bug_report/repro.sh"] = f"{sha('#!/bin/bash\nexit 1\n')}:755"
    invocation_claim = {
        "kind": "script",
        "cmd": ["bash", str(repro)],
        "cwd": str(claim_dir),
    }
    result_claim = claim_check.given_reproduction(
        [invocation_claim], copies=copies, snapshot=snapshot,
        run_dir=tmp_path / "run", claim="bug_report")
    assert result_claim, "reproduction in claim input must still be given"


def test_claim_scoping_through_the_probe(tmp_path, project, plates, monkeypatch):
    """J1 through run_satisfied: a directory input's runner is not given; the same
    file as its own declared input is.

    Mutation: change ``claim=knob`` to ``claim=''`` in run_satisfied → the runner
    in target is wrongly flagged as given, and the probe raises Finding."""
    import sys
    from unittest import mock

    from test_claim_reproduction import _probe, _run_and_stop, _satisfied

    target = tmp_path / "target-dir"
    target.mkdir()
    runner = target / "build.sh"
    runner.write_text("#!/bin/bash\nexit 1\n")
    runner.chmod(0o755)

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, KEEPS), plates)
    brief = ctx.read_json("brief.json")
    ctx.write_json("brief.json", {
        **brief,
        "claim": "input_dir",
        "requires_input": [*brief["requires_input"], "target"],
        "samples": {**brief["samples"], "target": str(target)},
    })

    def act(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["target"]),
                      ["bash", knobs["target"] + "/build.sh"])

    _probe(monkeypatch, act, calls=1)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass", receipt.get("reason")
    assert receipt["reproduction"]["given"] == []

    # The same file as its own declared (file) input → still given.
    runner2 = tmp_path / "given-runner" / "build.sh"
    runner2.parent.mkdir()
    runner2.write_text("#!/bin/bash\nexit 1\n")
    runner2.chmod(0o755)
    ctx2 = _run(tmp_path / "r2", monkeypatch, plate_files(NAME, KEEPS), plates)
    brief2 = ctx2.read_json("brief.json")
    ctx2.write_json("brief.json", {
        **brief2,
        "claim": "input_dir",
        "requires_input": [*brief2["requires_input"], "runner"],
        "samples": {**brief2["samples"], "runner": str(runner2)},
    })

    def act2(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]),
                      ["bash", knobs["runner"]])

    _probe(monkeypatch, act2, calls=1)
    with pytest.raises(claim_check.Finding, match="was given"):
        _satisfied(ctx2)


def test_a_reproduction_inside_the_claim_input_is_still_given(tmp_path, project, plates,
                                                             monkeypatch):
    """Through the probe: a reproduction script that lies inside the claim's own input
    (not beside it, not in another input) is the given reproduction, so a model call
    before running it still goes back.

    Mutation: scope `given_reproduction` to no input at all → nothing is given, no finding."""
    import shutil

    from test_claim_reproduction import _probe, _run_and_stop, _satisfied
    from test_package_check import NAME, _run, plate_files

    claimed = tmp_path / "claimed-input"
    shutil.copytree(plates, claimed)
    (claimed / "repro.sh").write_text("#!/bin/bash\nexit 1\n")
    (claimed / "repro.sh").chmod(0o755)
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, KEEPS), claimed)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": "input_dir"})

    def act(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]),
                      ["bash", knobs["input_dir"] + "/repro.sh"])

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match="was given"):
        _satisfied(ctx)


# ── claim re-run timeout scaling ─────────────────────────────────────────────────

@pytest.mark.parametrize("elapsed_s, timeout_s, expected", [
    (120, 3600, 600),   # 5×120=600, floor 300, backstop high → 600
    (30, 3600, 300),    # 5×30=150, floor 300 → 300
    (None, None, 300),  # no data → fixed 300
    (5000, 600, "backstop"),  # 5×5000 is past the longest one smoke may take → that
    (5000, 20, 300),    # a backstop below the floor never lowers the limit under 300
])
def test_claim_rerun_timeout_scales(elapsed_s, timeout_s, expected, monkeypatch):
    """The claim re-run timeout is min(max(5 × elapsed_s, 300), backstop)."""
    from refactory_dsh import claim_check, sandbox

    captured = {}
    real = sandbox.run_sandboxed

    def capture(code, *, workdir, timeout_s=300, **kwargs):
        captured["timeout_s"] = timeout_s
        return real(code, workdir=workdir, timeout_s=timeout_s, **kwargs)

    monkeypatch.setattr(sandbox, "run_sandboxed", capture)
    invocation = {"command": ["echo", "ok"]}
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        from pathlib import Path
        claim_check._rerun(invocation, Path(td) / "run",
                           smoke_elapsed_s=elapsed_s, smoke_timeout_s=timeout_s)
    if expected == "backstop":
        expected = int(sandbox.smoke_wall_s(timeout_s))
        assert 300 < expected < 5 * elapsed_s
    assert captured.get("timeout_s") == expected


def test_the_claim_re_run_is_given_the_sample_runs_time(tmp_path, project, plates, monkeypatch):
    """Through the real check: the claim's kept check is run again with the sample run's
    own elapsed time and time limit (`smoke.json`), which its timeout scales with.

    Mutation: `_confirm` calls `_rerun` without them → the re-run gets none (fixed 300 s)."""
    from test_package_check import NAME, _run, plate_files

    given: list[dict] = []
    real = claim_check._rerun

    where: list[Path] = []

    def rerun(invocation, workdir, **kwargs):
        given.append(kwargs)
        where.append(workdir)
        return real(invocation, workdir, **kwargs)

    monkeypatch.setattr(claim_check, "_rerun", rerun)
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, HONEST_SCRIPT), plates)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": "input_dir"})
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    smoke = ctx.read_json("smoke.json")
    assert smoke["elapsed_s"] > 0 and smoke["timeout_s"] == 120
    assert [Path(workdir).name for workdir in where] == ["before"], where
    assert given[0]["smoke_elapsed_s"] == smoke["elapsed_s"]
    assert given[0]["smoke_timeout_s"] == smoke["timeout_s"]
    # A claim checked by a script is not one for the reviewers to settle.
    assert "review" not in ctx.read_json(claim_check.RECEIPT)


def test_the_after_runs_check_is_run_again_with_the_same_time(tmp_path, monkeypatch):
    """`_confirm` runs the after-run's kept check again too, and gives it the sample run's
    time as it gives the before-run's: one limit for both.

    Mutation: the after-run's `_rerun` without the two values → it gets none (300 s)."""
    from types import SimpleNamespace

    from refactory_dsh import outcomes

    script = {"kind": "script", "cmd": ["true"], "cwd": str(tmp_path)}
    kept = outcomes.ClaimRun(holds=True, deterministic=True, invocation=script)
    fixed = outcomes.ClaimRun(holds=False, deterministic=True, invocation=script)
    given: list[tuple[str, dict]] = []

    def rerun(invocation, workdir, **kwargs):
        given.append((Path(workdir).name, kwargs))
        return {"holds": Path(workdir).name == "before", "crashed": False}

    monkeypatch.setattr(claim_check, "_rerun", rerun)
    monkeypatch.setattr(outcomes, "read_claim", lambda folder, which: fixed)
    ctx = SimpleNamespace(workdir=tmp_path, facts={"name": "pkg"})
    after = tmp_path / "result" / "outcomes" / "claim-after.json"
    assert claim_check._confirm(ctx, kept, [after], "input_dir", smoke_elapsed_s=140.0,
                                smoke_timeout_s=900) == ("", [])
    assert [name for name, _ in given] == ["before", "after"]
    for _name, kwargs in given:
        assert kwargs["smoke_elapsed_s"] == 140.0 and kwargs["smoke_timeout_s"] == 900


def test_model_judged_claim_carries_review_marker(tmp_path, project, plates, monkeypatch):
    """A claim whose before-run names no test or script (a model judged it) passes the
    check as advice, marked for the reviewers: its line in the reviewers' advice starts
    with the mark the review prompt names.

    Mutation: drop ``judged_by_model`` in `claim_check.check_before` → the advice line
    is unmarked."""
    from refactory_dsh import hygiene
    from test_package_check import NAME, _run, plate_files

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, KEEPS), plates)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": "input_dir"})
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert ("- REVIEW: the before-run of the claim in `input_dir` names no check to run again "
            "(it is not from claim_from_tests or claim_from_script): confirm it ran"
            ) in ctx.read_text(hygiene.ADVICE).splitlines()


def test_model_judged_receipt_does_not_clobber_satisfied_finding(tmp_path, monkeypatch):
    """When ``run_satisfied`` finishes before ``check_before`` and writes a finding to
    ``RECEIPT``, ``check_before`` must not overwrite it.

    Mutation: make ``check_before`` write to ``RECEIPT`` on the model-judged path →
    the finding receipt is replaced with a "pass"."""
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"claim": "input_dir"})
    smoke_dir = tmp_path / "smoke"
    ctx.write_json("smoke.json", {"workdir": str(smoke_dir)})
    key = claim_check.new_key()
    _signed_before(smoke_dir / "item-1", monkeypatch, key,
                   outcomes.ClaimRun(holds=True, detail="model says the bug shows"))
    # Simulate run_satisfied finishing first with a finding.
    finding_receipt = {"mode": "pkg/mode", "claim": "input_dir",
                       "status": "finding", "reason": "it kept an after-run"}
    ctx.write_json(claim_check.RECEIPT, finding_receipt)
    # check_before runs afterward (model-judged: non-deterministic, no invocation).
    claim_check.check_before(ctx, key=key)
    receipt = ctx.read_json(claim_check.RECEIPT)
    assert receipt["status"] == "finding", (
        "check_before must not overwrite run_satisfied's finding receipt")
    assert receipt["reason"] == "it kept an after-run"


def test_check_before_with_declared_writes(tmp_path, monkeypatch):
    """``check_before`` writes only files the check node declares.

    Mutation: add an undeclared ``ctx.write_json`` to ``check_before`` →
    ``ExecutionError`` from the write enforcement."""
    from refactory_dsh import nn
    from refactory_dsh.build_loop import PACKAGE_CHECK_WRITES

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"claim": "input_dir"})
    smoke_dir = tmp_path / "smoke"
    ctx.write_json("smoke.json", {"workdir": str(smoke_dir)})
    key = claim_check.new_key()
    _signed_before(smoke_dir / "item-1", monkeypatch, key,
                   outcomes.ClaimRun(holds=True, detail="model says the bug shows"))
    ctx._declared = PACKAGE_CHECK_WRITES
    claim_check.check_before(ctx, key=key)


@pytest.mark.parametrize("mode", ["create", "edit"])
@pytest.mark.parametrize("reviewer", ["qa_director", "code_reviewer"])
def test_review_marker_rendered_in_review_prompt(mode, reviewer):
    """The review prompts of create and edit (the QA director's and the code reviewer's)
    say what a marked item is and what the reviewer owes it: the mark the check writes
    (`claim_check.REVIEW_MARK`) is the one the prompt names.

    Mutation: drop the sentence from `create.PACKAGE_VIEW_NOTE` → the prompt never
    names the mark."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.edit import EditMode

    prompt = {"create": CreateMode, "edit": EditMode}[mode]().build().nodes[
        reviewer].prompt_template
    assert claim_check.REVIEW_MARK == "REVIEW:"
    assert (f"An item there that starts with `{claim_check.REVIEW_MARK}` is a claim that no "
            "test or script checked") in prompt
    assert '`"review": true` in `claim-check.json`' in prompt
    assert "one you cannot confirm is a finding of yours" in prompt
    # Said about the advice file the same prompt points the reviewer to.
    assert "`package-advice.md`" in prompt
