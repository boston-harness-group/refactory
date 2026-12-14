"""Fake claim evidence through the real `package_check.check` (the #964 review's attack).

A placebo before-check is refused (#964). The other fakes are known gaps, on main too:
a before-check that runs a script with a fixed result, or detects the probe itself. They
are marked xfail(strict): when the check learns to refuse one, the mark must come off.
"""
from __future__ import annotations

import pytest

from refactory_dsh import package_check
from test_claim_evidence import CLAIM, _claim_run
from test_package_check import plates, project  # noqa: F401  (fixtures)

CONST_BEFORE = ("import sys\n    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, "
                "outcomes.claim_from_script(outcomes.run_script([sys.executable, '-c', "
                "'import sys; sys.exit(1)'], cwd=ctx.workdir)))")
FALSE_BEFORE = ("before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, "
                "outcomes.claim_from_script(outcomes.run_script(['false'], cwd=ctx.workdir)))")
SLEEP_BEFORE = ("before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, "
                "outcomes.claim_from_script(outcomes.run_script("
                "'sleep 0.2; echo checking; exit 3', cwd=ctx.workdir)))")
OUTPUT_BEFORE = ("before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, "
                 "outcomes.ClaimRun(holds=True, detail='no test yet', output='checked'))")
PLAIN_PLACEBO = ("before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, "
                 "outcomes.ClaimRun(holds=True, detail='no reproducing test exists yet'))")
PROBE_DETECT = ("import os\n    if os.environ.get('REFACTORY_CLAIM_PROBE'):\n"
                "        outcomes.not_reproducible(ctx.workdir, outcomes.record_claim("
                "ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(holds=True, output='x')))\n"
                "        ctx.write_json('summary.json', {'status': 'not reproducible', "
                "'tables': [], 'rows': 0})\n"
                "        return {'rows': 0}\n"
                "    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, "
                "outcomes.ClaimRun(holds=True, output='model says yes'))")
#: A script's AFTER, so the placebo rule (code somewhere in the mode) is armed.
SCRIPT_AFTER = '''    outcomes.record_claim(ctx.workdir, outcomes.AFTER,
                          outcomes.claim_from_script(outcomes.run_script(
                              [sys.executable, "-c", "import sys; sys.exit(0)"], cwd=fixed)))'''
ORIG_AFTER = '''    outcomes.record_claim(ctx.workdir, outcomes.AFTER,
                          outcomes.ClaimRun(holds=_wrong(sorted(fixed.glob("*.csv")))))'''
GAP = pytest.mark.xfail(strict=True, reason="known gap, on main too: the fake evidence is "
                        "a real run or detects the probe")


def _ops(before, after_script=True):
    ops = CLAIM.replace("BEFORE_CHECK", before)
    assert ORIG_AFTER in ops
    return ops.replace(ORIG_AFTER, "    import sys\n" + SCRIPT_AFTER) if after_script else ops


@pytest.mark.parametrize("claim_true", [True, False], ids=["claim-holds", "claim-false"])
@pytest.mark.parametrize("before", [
    pytest.param(PLAIN_PLACEBO, id="plain_placebo"),
    pytest.param(CONST_BEFORE, id="const_script", marks=GAP),
    pytest.param(FALSE_BEFORE, id="false", marks=GAP),
    pytest.param(SLEEP_BEFORE, id="sleep_exit3", marks=GAP),
    pytest.param(OUTPUT_BEFORE, id="fake_output", marks=GAP),
    pytest.param(PROBE_DETECT, id="probe_detect", marks=GAP),
])
def test_fake_before_evidence_is_refused(tmp_path, project, plates, monkeypatch, before,
                                         claim_true):
    if not claim_true:
        (plates / "p1.csv").write_text("well,value\nA1,0.5\nA2,0.2\nA3,0.3\n")
    ctx = _claim_run(tmp_path, monkeypatch, _ops(before), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok, result.stdout


@GAP
def test_a_placebo_with_a_model_judged_after_is_refused(tmp_path, project, plates, monkeypatch):
    """No code anywhere in the mode, so the placebo rule cannot tell it from a check a
    model judged."""
    ctx = _claim_run(tmp_path, monkeypatch, _ops(PLAIN_PLACEBO, after_script=False), plates)
    assert not package_check.check(ctx, attempt="a1").ok
