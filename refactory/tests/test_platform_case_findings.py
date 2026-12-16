"""A platform case the mode fails on an attempt's commit is a finding the judge must account
for, and the install never says "all checks passed" while it holds one.

c1_rc5_1210_1246: the platform's ``crash`` case ran twice on the same commit, in the
self-check and in the check beside the reviews, and the mode failed it once (a false
success, score 1.0) and passed it once. The judges saw only the run that passed, and the
run ended "installed (12 files, all checks passed)".

The checks here are real package checks of a real package in the sandbox (`package_check
.check`, the self-check's ``a1.self`` and the check beside the reviews ``a1``, which stands
on the self-check's pass), then the real judge gate (`design_ops.gate_judges`) on the
receipts they recorded, and the real endings (`interactive.run_summary`,
`ending.checks_line`). The mode is wrong on the crash case only while a flag file exists:
a stand-in for a mode a model answers differently each time.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import design_ops, judges, package_check, platform_cases, qa_cases
from refactory_dsh import nn
from test_package_check import _run
from test_platform_cases import BUGGY, FIXED, NAIVE_DETECTOR, OUTCOMES_DETECTOR, _folder, tool_files
from tests_support import overwatch_judgment


def flaky(flag: Path) -> str:
    """The detector: counts a crash as caught (NAIVE) while ``flag`` exists, and decides
    with `refactory_dsh.outcomes` otherwise."""
    naive = NAIVE_DETECTOR.replace("def work(ctx):", "def _naive(ctx):", 1)
    right = OUTCOMES_DETECTOR.split("\n\ndef work(ctx):", 1)[1]
    return (naive + "\n\ndef _right(ctx):" + right + f'''

def work(ctx):
    if Path({str(flag)!r}).exists():
        return _naive(ctx)
    return _right(ctx)
''')


@pytest.fixture(autouse=True)
def cases_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cases"
    monkeypatch.setenv(platform_cases.CASES_ROOT_ENV, str(root))
    return root


@pytest.fixture
def flag_dir():
    """Where the flag lives: outside /tmp, which the shield gives a mode's code as an empty
    tmpfs of its own (`run_confine.code_shield`), so the mode can read it there too."""
    import shutil
    import tempfile

    folder = Path(tempfile.mkdtemp(prefix="refactory-flaky-", dir="/var/tmp"))
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _checked(tmp_path, monkeypatch, flag_dir, *, wrong_in: tuple[str, ...]) -> nn.RunContext:
    """The self-check, then the check beside the reviews, on one commit; the mode is wrong
    on the crash case in the checks ``wrong_in`` names (``self``, ``beside``)."""
    flag = flag_dir / "wrong-on-crash"
    sample = _folder(tmp_path / "person-repo", BUGGY)
    ctx = _run(tmp_path, monkeypatch, tool_files(flaky(flag), case_repo=FIXED), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"),
                                  "samples": {"repo": str(sample)}})
    for attempt, which in (("a1.self", "self"), ("a1", "beside")):
        flag.unlink(missing_ok=True)
        if which in wrong_in:
            flag.write_text("")
        if which == "beside":
            # QA reviewed with no live run of its own (its report, no `ready`), so the
            # check does not wait for QA's cases (`qa_cases.run`).
            ctx.write_text(qa_cases.REPORT, "# QA\nno live runs this round\n")
        result = package_check.check(ctx, attempt=attempt, beside_reviews=which == "beside")
        assert result.ok, result.stdout
        crash = next(row for row in ctx.read_json(platform_cases.RECEIPT)["cases"]
                     if row["family"] == platform_cases.CRASH)
        assert crash["status"] == ("finding" if which in wrong_in else "pass"), crash
    # The check beside the reviews stood on the self-check's pass (the c1 run's shape).
    assert result.payload.get("reused_from") == "a1.self", result.payload
    return ctx


def _judged(ctx: nn.RunContext, judgment: str) -> nn.RunContext:
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    # As `synthesize_qa` lists them for the judge.
    ctx.write_json(design_ops.FINDINGS_FILE, design_ops.design_findings(ctx))
    return ctx


def _installed(ctx: nn.RunContext) -> Path:
    """The facts an installed run's ending reads."""
    workdir = Path(ctx.workdir)
    (workdir / "facts.json").write_text(json.dumps({
        "name": "plate_pkg", "install_result": "installed", "files": ["a.py", "b.py"],
        "smoke_score": 1.0, "smoke_ok": True}))
    return workdir


@pytest.mark.parametrize("wrong_in", [("beside",), ("self",)],
                         ids=["fails-beside-the-reviews", "fails-in-the-self-check"])
def test_a_platform_case_failed_once_on_the_commit_goes_to_the_judge(tmp_path, monkeypatch,
                                                                     flag_dir, wrong_in):
    """Passed in one check and failed in the other, in either order: one finding (P1) the
    judge must account for. A judge that passes in silence sends the change back."""
    ctx = _checked(tmp_path, monkeypatch, flag_dir, wrong_in=wrong_in)
    [finding] = design_ops.design_findings(ctx)
    assert finding["id"] == "P1" and finding["source"] == "platform_cases"
    where = "the check beside the reviews" if wrong_in == ("beside",) else "the self-check"
    assert f"the platform's crash case found the mode wrong in {where}" in finding["text"]
    assert "with every module of the input made to raise on import" in finding["text"]

    verdict = design_ops.gate_judges(_judged(ctx, overwatch_judgment("pass")))
    assert verdict == "reloop", verdict
    assert "the platform's crash case found the mode wrong" in verdict.reason
    assert "a core finding the judge did not account for" in verdict.reason

    # Upheld by the judge, it goes back as the judge's own must-fix item.
    upheld = overwatch_judgment("redo", must_fix=[{
        "finding_id": "P1", "where": "ops.py", "what": "a crash is counted as a catch",
        "why": "the platform's crash case", "severity": "high"}])
    verdict = design_ops.gate_judges(_judged(ctx, upheld))
    assert verdict == "reloop" and "a crash is counted as a catch" in verdict.reason
    # What the judge sends back is the one send-back whose gate is REVIEW, on its last line.
    assert verdict.reason.splitlines()[-1] == "Gate: REVIEW"
    assert verdict.reason.count("Gate: ") == 1

    # Set aside with the check the judge re-ran, the run goes on.
    set_aside = overwatch_judgment("pass", dismissed=[{
        "finding_id": "P1", "source": "platform_cases", "finding": "crash",
        "why": "re-ran the crash case: the mode stopped with an error",
        "not_a_finding": True,
        "rerun": "refactory run plate_pkg/tool --knob repo=<crashing copy>"}])
    assert design_ops.gate_judges(_judged(ctx, set_aside)) == "proceed"

    # Set aside, it is still the install's open finding: never "all checks passed".
    from refactory_dsh import ending
    from refactory_dsh.interactive import run_summary

    workdir = _installed(ctx)
    receipt = workdir / platform_cases.RECEIPT
    assert run_summary(workdir) == (
        "refactory: package plate_pkg installed with an open platform-case finding: crash, "
        f"see {receipt} (2 files)")
    line = ending.checks_line(workdir, json.loads((workdir / "facts.json").read_text()), {})
    assert "all checks passed" not in line
    assert f"an open platform-case finding: crash, see {receipt}" in line


def test_a_mode_right_in_both_checks_has_no_finding_and_says_all_checks_passed(
        tmp_path, monkeypatch, flag_dir):
    ctx = _checked(tmp_path, monkeypatch, flag_dir, wrong_in=())
    assert design_ops.design_findings(ctx) == []
    assert design_ops.gate_judges(_judged(ctx, overwatch_judgment("pass"))) == "proceed"
    from refactory_dsh.interactive import run_summary

    assert run_summary(_installed(ctx)) == \
        "refactory: package plate_pkg installed (2 files, all checks passed)"


# ── the parts, on recorded receipts ──────────────────────────────────────────────────


def _row(family: str, status: str, reason: str = "why") -> dict:
    return {"family": family, "name": family.replace("_", " "), "status": status,
            "reason": reason}


def test_a_family_found_in_both_checks_is_one_finding_and_this_checks_reason_wins():
    receipt = {"status": "finding",
               "cases": [_row("crash", "finding", "beside"), _row("noisy_baseline", "pass")],
               platform_cases.SELF_CHECK: {"attempt": "a1.self", "cases": [
                   _row("crash", "finding", "self"), _row("noisy_baseline", "finding", "n")]}}
    found = platform_cases.findings(receipt)
    assert [(row["family"], row["reason"], row["found_in"]) for row in found] == [
        ("crash", "beside", "the check beside the reviews"),
        ("noisy_baseline", "n", "the self-check")]


def test_inconclusive_and_declared_cases_are_not_findings(tmp_path):
    receipt = {"status": "inconclusive", "cases": [
        _row("crash", "inconclusive"), _row("noisy_baseline", "declared_not_applicable"),
        _row("already_holds", "not_applicable")]}
    assert platform_cases.findings(receipt) == []
    ctx = nn.RunContext(tmp_path / "run", facts={})
    ctx.write_json(platform_cases.RECEIPT, receipt)
    assert design_ops._platform_case_findings(ctx) == []
    assert platform_cases.open_findings(ctx.workdir) == []


def test_the_judge_reads_the_platforms_findings_whatever_the_synthesis_listed(tmp_path):
    """`_round_findings` takes them from the receipt, as QA's failed live runs (#970)."""
    ctx = nn.RunContext(tmp_path / "run", facts={})
    ctx.write_json(platform_cases.RECEIPT, {"status": "finding",
                                            "cases": [_row("crash", "finding")]})
    ctx.write_json(design_ops.FINDINGS_FILE, [])
    assert [item["id"] for item in design_ops._round_findings(ctx)] == ["P1"]
    judgment = judges.parse(overwatch_judgment("pass"), judges.OVERWATCH_VERDICTS,
                            name=judges.OVERWATCH_VERDICT)
    assert [item["id"] for item in design_ops._unaccounted(ctx, judgment)] == ["P1"]


def test_the_judge_sees_the_self_checks_finding_with_the_reviews(tmp_path):
    ctx = nn.RunContext(tmp_path / "run", facts={})
    ctx.write_json(platform_cases.RECEIPT, {
        "status": "pass", "cases": [_row("crash", "pass", "stopped")],
        platform_cases.SELF_CHECK: {"attempt": "a1.self",
                                    "cases": [_row("crash", "finding", "score 1.0")]}})
    section = platform_cases.advisory_section(ctx)
    assert "- crash: pass -- stopped" in section
    assert "- crash: finding in the self-check on this commit -- score 1.0" in section
    assert "Findings to account for (P1...)" in section


def test_two_open_findings_are_both_named(tmp_path):
    from refactory_dsh.interactive import run_summary

    ctx = nn.RunContext(tmp_path / "run", facts={})
    ctx.write_json(platform_cases.RECEIPT, {"status": "finding", "cases": [
        _row("crash", "finding"), _row("noisy_baseline", "finding")]})
    workdir = _installed(ctx)
    assert run_summary(workdir) == (
        "refactory: package plate_pkg installed with open platform-case findings: crash, "
        f"noisy baseline, see {workdir / platform_cases.RECEIPT} (2 files)")
