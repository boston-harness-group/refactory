"""Design mode's judges: the reviews report, and the QA judge and the overwatch decide.

Each judge writes a JSON verdict (`refactory_dsh.judges`); the two judge the same reviews
in parallel (C52), and one gate (`design_ops.gate_judges`) reads both files with
``json.loads``; nothing in design mode reads a decision out of a review's prose.
The check is decided first and stays binding. The cases are the runs that failed on the
parser and the audit: b37b and measure4-dm149, whose reviewers quoted the blocking
marker's format and were sent back for it, and b39b, whose correction audit refused a
change the overwatch had passed. Everything here runs through the real design graph on
the walker, with a scripted model, except the last tests, which run a gate the way the
spine does: as its own process, through ``refactory_dsh.run``.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from refactory_dsh import authoring_evidence as evidence
from refactory_dsh import create_ops, delivery, design_ops, judges, lowering, nn
from refactory_dsh.create import CreateMode
from refactory_dsh.design import DesignMode
from refactory_dsh.edit import EditMode
from refactory_dsh.run import FAILURE_MARKER, main as runner_main
from refactory_dsh.steering import Ledger
from tests_support import (DESIGN_DOC_ANSWER, OVERWATCH_JUDGE_MARK,
                           PITFALLS_ANSWER, QA_JUDGE_MARK, RESEARCH_ANSWER, VERIFICATION_ANSWER,
                           FakeModel, Scripted, git, git_repo, overwatch_judgment, qa_judgment,
                           render)

NAME = "judged_tool"
EMIT_MARK = "Write the artifact `"

#: Passing reviews, in the order the review fork asks for them, then the verifier's.
HEALTH, CODE, QA = "health: ran it, it prints built", "code review: matches the design", "qa: ok"


#: A design run plans its delivery by asking gh for its login, so it asks the fake (dm-271).
pytestmark = pytest.mark.usefixtures("fake_gh")


def _round(emission: str, *, reviews: tuple[str, str, str] = (HEALTH, CODE, QA),
           verifier: str = VERIFICATION_ANSWER, judge: str | list[str] | None = None,
           overwatch: str | list[str] | None = None) -> list[str]:
    """One attempt's answers: the emission, the three reviews and the verifier beside the
    check, then the judges (each left to its default when not given, and given a list
    when it is asked again)."""
    def answers(value: str | list[str] | None) -> list[str]:
        return [] if value is None else [value] if isinstance(value, str) else list(value)

    return [emission, *reviews, verifier, *answers(judge), *answers(overwatch)]


def _answers(*rounds: list[str]) -> list[str]:
    head = [RESEARCH_ANSWER, PITFALLS_ANSWER, "perspectives", "one plan",
            DESIGN_DOC_ANSWER]
    return head + [answer for one in rounds for answer in one]


def _design(run: Path, model: FakeModel, repo: Path, *, check: str = "python tool.py",
            **knobs: int) -> nn.RunResult:
    mode = DesignMode()
    state = mode.state_dict()
    for key, value in knobs.items():
        state["knobs"][key]["value"] = value
    mode.load_state_dict(state)
    return mode.run(run, model=model, verdicts={"gate_strategy": "proceed"},
                    task={"name": NAME, "brief": "a tool that prints built", "check": check,
                          "target": str(repo)})


def _builds(model: FakeModel) -> list[int]:
    """The builder's sessions: its full prompt, or the short fix prompt a narrow round (or a
    self-check's fix-up) gives it (C51, `fix_tier`)."""
    from refactory_dsh import fix_tier

    return [index for index, prompt in enumerate(model.prompts)
            if EMIT_MARK in prompt or fix_tier.FIX_MARK in prompt]


def _prompts(model: FakeModel, mark: str) -> list[int]:
    """The positions, in the order the model was asked, of the prompts carrying ``mark``."""
    return [index for index, prompt in enumerate(model.prompts) if mark in prompt]


def _tool(word: str, code: int = 0) -> str:
    return render({"tool.py": f"print({word!r})\nraise SystemExit({code})\n"})


# ── b37b and measure4-dm149: prose that quotes the marker is not a finding ────
#: Lines from b37b's own reviews, which the parser read as blocking findings (a heading
#: naming the format, and a sentence that wraps onto a line starting with the marker),
#: and a tally line of the kind measure4-dm149's reviewers wrote.
QUOTING_HEALTH = (
    "# Health check\n\n"
    "## 11. BLOCKING: <path>: format preserved in all prompts\n\n"
    "**Check:** every reviewer prompt still contains the format.\n\n**Result:** PASS\n")
QUOTING_CODE = (
    "# Code review\n\n"
    "Ran the parser over each marker form:\n"
    "- `BLOCKING:` → 1 finding ✓\n"
    "- `**BLOCKING:**` → 1 finding ✓\n\n"
    "Nothing in the change is defective.\n")
QUOTING_QA = (
    "# QA\n\n**Adversarial check:** scanned every node for any node that mentions\n"
    "`BLOCKING:` but does NOT contain `MARKER_RULE`. Found zero such nodes.\n\n"
    "**Result:** PASS.\n")
QUOTING_VERIFIER = "BLOCKING: tool.py:1: prints a word the verifier did not expect\n"


def test_prose_quoting_the_marker_does_not_send_the_change_back(tmp_path):
    """b37b: reviews that quote the marker's format, and a verifier with a marked line,
    with a QA judge that proceeds: one emission, no reloop, the judge's dismissals on
    record. The parser the QA gate used before would have sent the same reviews back."""
    repo = git_repo(tmp_path / "repo")
    judge = qa_judgment("proceed", dismissed=[
        {"source": "health_checker", "finding": "## 11. BLOCKING: <path>: ...",
         "why": "a heading naming the format, not a finding", "not_a_finding": True}])
    model = FakeModel(_answers(_round(_tool("built"),
                                      reviews=(QUOTING_HEALTH, QUOTING_CODE, QUOTING_QA),
                                      verifier=QUOTING_VERIFIER, judge=judge,
                                      overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, EMIT_MARK)) == 1
    assert not result.facts.get("review_attempts_used")
    gate = (run / "reviews/qa-gate.txt").read_text()
    assert gate.startswith("proceed: the QA judge found nothing that must be fixed"), gate
    assert "dismissed [health_checker] ## 11. BLOCKING: <path>: ..." in gate
    # The verifier went to the judge whole and was not parsed for findings.
    assert QUOTING_VERIFIER.strip() in (run / "reviews/qa-synthesized.md").read_text()
    assert not (run / "reviews/verification-unresolved.md").exists()
    # The same text through the parser the QA gate used: core findings, so a reloop.
    for text in (QUOTING_HEALTH, QUOTING_CODE, QUOTING_QA):
        core, _ = create_ops.split_core(create_ops.blocking_findings(text))
        assert core, text


def test_a_judge_redo_sends_its_must_fix_to_the_builder_once(tmp_path):
    """The QA judge's redo goes back to emit with its must-fix item as the feedback, and
    spends one review attempt; the next attempt proceeds."""
    repo = git_repo(tmp_path / "repo")
    must_fix = {"source": "code_reviewer", "where": "tool.py:1", "what": "prints the wrong word",
                "why": "the brief asks for built"}
    model = FakeModel(_answers(
        _round(_tool("bilt"), judge=qa_judgment("redo", must_fix=[must_fix],
                                                follow_ups=["add a --quiet flag"])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    emits = _builds(model)
    assert len(emits) == 2, "exactly one reloop"
    assert len(_prompts(model, QA_JUDGE_MARK)) == 2
    second = model.prompts[emits[1]]
    assert "[code_reviewer] tool.py:1: prints the wrong word (why: the brief asks for built)" in second
    # One exact item: a fix round (C51), which carries only what holds the change back;
    # the follow-ups go to the pull request.
    from refactory_dsh import fix_tier
    assert fix_tier.FIX_MARK in second and "add a --quiet flag" not in second
    assert result.facts["review_attempts_used"] == 1
    assert (run / "reviews/qa-gate.txt").read_text().startswith("proceed:")


def test_both_judges_judge_each_round_and_go_back_as_one_list(tmp_path):
    """C52: the QA judge and the overwatch judge the same round side by side. When both
    send the change back, the builder gets one list naming both judges' items, and the
    round spends one review attempt; the next round both pass and the run delivers."""
    repo = git_repo(tmp_path / "repo")
    qa_item = {"source": "code_reviewer", "where": "tool.py:1", "what": "prints the wrong word",
               "why": "the brief asks for built"}
    ow_item = {"source": "overwatch", "where": "tool.py:1", "what": "no command shows built printed",
               "why": "the brief's only ask", "kind": "ask"}
    model = FakeModel(_answers(
        _round(_tool("bilt"), judge=qa_judgment("redo", must_fix=[qa_item]),
               overwatch=overwatch_judgment("redo", must_fix=[ow_item])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    emits = _prompts(model, EMIT_MARK)
    qa_asked, ow_asked = _prompts(model, QA_JUDGE_MARK), _prompts(model, OVERWATCH_JUDGE_MARK)
    assert len(emits) == 2 and len(qa_asked) == 2 and len(ow_asked) == 2
    # Each round's judges both ran after that round's emission and before the next.
    assert emits[0] < min(qa_asked[0], ow_asked[0]) and max(qa_asked[0], ow_asked[0]) < emits[1]
    second = model.prompts[emits[1]]
    assert "The judges sent the change back. Fix each of these:" in second
    assert "prints the wrong word" in second and "no command shows built printed" in second
    assert result.facts["review_attempts_used"] == 1
    assert (run / "reviews/qa-gate.txt").read_text().startswith("proceed:")


@pytest.mark.parametrize("qa, overwatch, routed", [
    (qa_judgment("proceed"), overwatch_judgment("pass"), "proceed"),
    (qa_judgment("redo", must_fix=[{"what": "crashes", "severity": "high"}]),
     overwatch_judgment("pass"), "reloop"),
    (qa_judgment("proceed"),
     overwatch_judgment("redo", must_fix=[{"what": "crashes", "severity": "high"}]), "reloop"),
])
def test_the_change_goes_on_only_when_both_judges_let_it(tmp_path, monkeypatch, qa, overwatch,
                                                          routed):
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _gate_ctx(tmp_path, qa)
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch)
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == routed
    assert ctx.facts.get("review_attempts_used", 0) == (1 if routed == "reloop" else 0)


def test_the_judges_see_what_sent_the_attempt_back(tmp_path):
    """Both judges get `review_feedback`, what sent this attempt back, as the reviewers
    beside the check do. By the time a judge runs, `validation` holds only this round's
    check and QA results, so a judge given that could not tell whether the attempt fixed
    what an earlier round named."""
    repo = git_repo(tmp_path / "repo")
    must_fix = {"source": "code_reviewer", "where": "tool.py:1", "what": "prints the wrong word",
                "why": "the brief asks for built"}
    model = FakeModel(_answers(
        _round(_tool("bilt"), judge=qa_judgment("redo", must_fix=[must_fix])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    first, second = (model.prompts[index] for index in _prompts(model, QA_JUDGE_MARK))
    # The overwatch judges beside the QA judge, so it ran on both rounds (C52).
    _, overwatch = (model.prompts[index] for index in _prompts(model, OVERWATCH_JUDGE_MARK))
    sent_back = "[code_reviewer] tool.py:1: prints the wrong word (why: the brief asks for built)"
    assert sent_back not in first
    assert f"## What sent this attempt back\n{result.facts['review_feedback']}" in second
    assert sent_back in second
    assert f"What sent this attempt back: {result.facts['review_feedback']}" in overwatch
    assert sent_back in overwatch


def test_a_failing_check_goes_back_before_any_judge(tmp_path):
    """The check stays binding: an attempt whose check fails goes back to emit from
    gate_check, and no judge is asked about it. The judge sees only the passing attempt."""
    repo = git_repo(tmp_path / "repo")
    # The first attempt's reviews are answered by default beside its failing check: the
    # script's next answer is the second emission.
    model = FakeModel(_answers([_tool("built", 1)],
                               _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    emits = _prompts(model, EMIT_MARK)
    judged = _prompts(model, QA_JUDGE_MARK)
    assert len(emits) == 2
    assert len(judged) == 1 and judged[0] > emits[1], "the judge ran only on the passing attempt"
    assert len(_prompts(model, OVERWATCH_JUDGE_MARK)) == 1
    # The combined send-back from a failing check does not spend a check attempt.
    assert not result.facts.get("check_attempts_used"), \
        "check_attempts_used must stay at 0: the combined send-back does not spend an attempt"
    assert not result.facts.get("review_attempts_used")


# ── b39b: the correction audit is the overwatch's evidence, not a verdict ─────
CALC = "def validate(x):\n    return x > 0\n\n\ndef legacy():\n    return 1\n"
CALC_TEST = "from calc import validate\n\n\ndef test_unrelated():\n    assert validate(5) is True\n"
CORRECTION = "make zero valid, drop legacy(), and leave app.py alone"
#: Sites the evidence map names for the correction: app.py, which the change leaves as
#: the base has it (as b39b's dropped guard was left); the comparison in calc.py, whose
#: cited test passes with the change reverted; and legacy(), which the change deletes.
SITES = [{"site": "app.py:1", "tests": ["test_calc.py::test_unrelated"], "scope": "local"},
         {"site": "calc.py:2", "tests": ["test_calc.py::test_unrelated"], "scope": "local"},
         {"site": "calc.py:5", "tests": ["test_calc.py::test_unrelated"], "scope": "local"}]


def _calc_repo(tmp_path: Path) -> Path:
    repo = git_repo(tmp_path / "repo")
    (repo / "calc.py").write_text(CALC)
    (repo / "test_calc.py").write_text(CALC_TEST)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "calc")
    return repo


def _correction_run(tmp_path: Path, correction: str) -> tuple[Path, str]:
    """A run directory whose ledger holds one correction from the person, and its id."""
    run = tmp_path / "run"
    run.mkdir()
    Ledger.seed(run, "a calc whose validate accepts zero").note("correction", correction)
    [key] = [f"ledger-{index + 1}" for index, entry in enumerate(evidence.intent(run))
             if entry["kind"] == "correction"]
    return run, key


def test_b39b_removed_unchanged_and_untested_sites_with_a_passing_overwatch_reach_the_report(tmp_path):
    """b39b: the audit reports a site the change left as the base has it as unchanged --
    measured as not met, for the overwatch to decide -- a deleted site as removed, and a
    site no cited test reaches. The overwatch reads that, judges the correction met with
    evidence, passes, and the run reaches its report and delivers. The pull request says
    what the overwatch judged. The audit the overwatch gate ran before would have refused
    the same evidence."""
    repo = _calc_repo(tmp_path)
    run, key = _correction_run(tmp_path, CORRECTION)
    # Evidence with a line break and a heading of its own, which the PR must not render.
    verdict = overwatch_judgment("pass", corrections=[
        {"id": key, "met": True,
         "evidence": "calc.py:2 returns x >= 0;\n## Injected heading\napp.py is unchanged"}])
    emission = render({"calc.py": "def validate(x):\n    return x >= 0\n"})
    model = FakeModel(_answers(_round(emission, overwatch=verdict)))
    model._correction_sites = {CORRECTION: SITES}
    result = _design(run, model, repo,
                     check="python -c 'from calc import validate; assert validate(0)'")

    assert result.exit_ok, result.error
    [item] = json.loads((run / "correction-audit.json").read_text())
    sites = {site["site"]: site for clause in item["clauses"] for site in clause["sites"]}
    assert sites["app.py:1"]["status"] == "unchanged"
    assert sites["calc.py:5"]["status"] == "removed" and sites["calc.py:5"]["removed"] == "deleted"
    assert sites["calc.py:2"]["status"] == "fail"
    assert [t["revert_result"] for t in sites["calc.py:2"]["tests"]] == ["pass"]
    # Measured as not met: never a pass, whatever the overwatch then decides.
    assert item["status"] == "fail" and [c["status"] for c in item["clauses"]] == ["fail"]
    # The audit measured the sites the code reviewer named (C52), and both judges read
    # it, every finding in it, before judging.
    sites_file = json.loads((run / evidence.CORRECTION_SITES).read_text())
    assert [row["id"] for row in sites_file["requirements"]] == [key]
    assert '"correction_sites"' in (run / "reviews/code-review.md").read_text()
    for mark in (OVERWATCH_JUDGE_MARK, QA_JUDGE_MARK):
        [asked] = [model.prompts[i] for i in _prompts(model, mark)]
        assert "app.py:1: unchanged" in asked and "calc.py:5: removed (deleted)" in asked
        assert f"{key} clause 1: site app.py:1 is unchanged" in asked
        assert "site calc.py:2 not reached by any test" in asked
    # It passed, the report ran, and nothing was sent back.
    assert (run / "design.json").exists()
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")
    assert not result.facts.get("review_attempts_used")
    follow_ups = (run / "reviews/follow-ups.md").read_text()
    assert "did not judge" not in follow_ups
    # The pull request takes its wording from the overwatch's verdict, not the audit's.
    body = (run / delivery.BODY).read_text()
    assert "- **Corrections, as the overwatch judged them:**" in body
    assert f"  - {key}: met — calc.py:2 returns x >= 0; ## Injected heading app.py is unchanged\n" in body
    assert "\n## Injected heading" not in body
    assert "Correction-audit checks to confirm by hand" not in body
    assert "site app.py:1 is unchanged" not in body and "site calc.py:5 is removed" not in body
    assert "and the overwatch audit passed" in body, body
    # The audit as the overwatch gate ran it, on the overwatch's map, refuses the same evidence.
    ctx = nn.RunContext(run, facts=result.facts, enforce_writes=False)
    old = evidence.correction_audit_problems(ctx)
    assert any("site app.py:1 is not in the diff" in problem for problem in old), old
    assert any("site calc.py:2 not reached by any test" in problem for problem in old), old


ZERO_TEST = "from calc import validate\n\n\ndef test_zero():\n    assert validate(0) is True\n"


def test_an_unapplied_correction_is_not_met_and_a_pass_that_says_so_goes_back(tmp_path):
    """D2 and D4: a correction the change never applied leaves its site unchanged, and the
    audit measures that as not met. An overwatch that marks the correction not met sends
    the change back even with a pass, naming the correction and its evidence, and spends a
    review attempt; the next round applies it and passes."""
    repo = git_repo(tmp_path / "repo")
    (repo / "calc.py").write_text("def validate(x):\n    return x > 0\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "calc")
    run, key = _correction_run(tmp_path, "make zero valid in calc.validate")
    unmet = overwatch_judgment("pass", corrections=[
        {"id": key, "met": False, "evidence": "calc.py:2 still returns x > 0"}])
    met = overwatch_judgment("pass", corrections=[{"id": key, "met": True, "evidence": "calc.py:2"}])
    model = FakeModel(_answers(
        _round(render({"README.md": "calc\n"}), overwatch=unmet),
        _round(render({"calc.py": "def validate(x):\n    return x >= 0\n",
                       "test_calc.py": ZERO_TEST}), overwatch=met)))
    model._correction_sites = {"make zero valid in calc.validate": [
        {"site": "calc.py:2", "tests": ["test_calc.py::test_zero"], "scope": "local"}]}
    result = _design(run, model, repo, check="true")

    assert result.exit_ok, result.error
    emits = _prompts(model, EMIT_MARK)
    assert len(emits) == 2 and result.facts["review_attempts_used"] == 1
    assert f"- correction {key}: NOT met — calc.py:2 still returns x > 0" in model.prompts[emits[1]]
    first, second = [model.prompts[i] for i in _prompts(model, OVERWATCH_JUDGE_MARK)]
    assert f"{key} clause 1: site calc.py:2 is unchanged" in first
    assert "What the audit measured as not met" in first
    assert "site calc.py:2 is unchanged" not in second
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_a_site_outside_the_change_is_removed_only_when_the_change_deletes_it(tmp_path):
    """R07a, R07b: a deleted site is removed and an untouched one unchanged; a line past
    the end of its file, or a file that does not exist, names no code at all."""
    from refactory_dsh import base_check

    repo = _calc_repo(tmp_path)
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "run-branch")
    (repo / "calc.py").write_text("def validate(x):\n    return x >= 0\n")
    git(repo, "commit", "-q", "-am", "change")
    run = tmp_path / "run"
    (run / ".refactory").mkdir(parents=True)
    (run / ".refactory" / "worktree.json").write_text(json.dumps({
        "path": str(repo), "base": base, "head": git(repo, "rev-parse", "HEAD"),
        "branch": "run-branch", "target": str(repo), "run": str(run)}))
    ctx = nn.RunContext(run)
    assert base_check.site_outside_change(ctx, "calc.py:5") == "deleted"
    assert base_check.site_outside_change(ctx, "app.py:1") == "unchanged"
    assert base_check.site_outside_change(ctx, "app.py:9") == ""
    assert base_check.site_outside_change(ctx, "missing.py:1") == ""


def test_an_overwatch_redo_counts_toward_the_review_limit_and_stops_at_it(tmp_path):
    """An overwatch redo goes back to emit with its must-fix item and spends a review
    attempt; at the review limit the build loop stops, and the applied attempt goes to the
    report as a draft listing the item, with both attempts that named it (b45a)."""
    repo = git_repo(tmp_path / "repo")
    redo = overwatch_judgment("redo", must_fix=[
        {"source": "overwatch", "where": "tool.py:1", "what": "no test shows built is printed",
         "why": "the brief's only ask has no evidence"}])
    model = FakeModel(_answers(_round(_tool("built"), overwatch=redo),
                               _round(_tool("built!"), overwatch=redo)))
    result = _design(tmp_path / "run", model, repo, review_attempts=2, fix_rounds=10)

    assert result.exit_ok, result.error
    fact = result.facts["draft_delivery"]
    assert fact["reason"] == "review reloop limit reached after 2 review cycle(s)"
    [item] = fact["unresolved"]
    assert "tool.py:1: no test shows built is printed" in item["text"]
    assert (item["source"], item["rounds"]) == ("overwatch", [1, 2])
    emits = _builds(model)
    assert len(emits) == 2
    assert "tool.py:1: no test shows built is printed" in model.prompts[emits[1]]


def test_a_judge_whose_verdict_cannot_be_read_is_asked_again_with_no_builder_round(tmp_path):
    """D3: each judge's unreadable verdict is read again once, judge only: the judge is
    asked again with the reason in its prompt, and no builder round or review attempt is
    spent. Both readable second answers decide the run."""
    repo = git_repo(tmp_path / "repo")
    model = FakeModel(_answers(_round(
        _tool("built"), judge=[Scripted("Looks fine to me."), qa_judgment("proceed")],
        overwatch=[Scripted("PASS, everything holds"), overwatch_judgment("pass")])))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, EMIT_MARK)) == 1
    assert not result.facts.get("review_attempts_used")
    qa_first, qa_second = [model.prompts[i] for i in _prompts(model, QA_JUDGE_MARK)]
    assert "Your last verdict could not be read" not in qa_first
    assert ("## Your last verdict could not be read\nqa-judge.json holds no JSON object"
            in qa_second)
    ow_first, ow_second = [model.prompts[i] for i in _prompts(model, OVERWATCH_JUDGE_MARK)]
    assert "Your last verdict could not be read" not in ow_first
    assert "overwatch-verdict.json holds no JSON object" in ow_second
    assert (run / "reviews/qa-gate.txt").read_text().startswith(
        "proceed: the QA judge found nothing that must be fixed")
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_each_round_gets_its_own_reread(tmp_path):
    """The reread count is per round: round 1 spends its reread on each judge, and round 2,
    after the overwatch sends the change back, gets its own."""
    repo = git_repo(tmp_path / "repo")
    redo = overwatch_judgment("redo", must_fix=[{"what": "prints the wrong word", "severity": "high"}])
    model = FakeModel(_answers(
        _round(_tool("bilt"), judge=[Scripted("unreadable"), qa_judgment("proceed")],
               overwatch=[Scripted("unreadable"), redo]),
        _round(_tool("built"), judge=[Scripted("unreadable"), qa_judgment("proceed")],
               overwatch=[Scripted("unreadable"), overwatch_judgment("pass")])))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, EMIT_MARK)) == 2 and result.facts["review_attempts_used"] == 1
    assert len(_prompts(model, QA_JUDGE_MARK)) == 4
    assert len(_prompts(model, OVERWATCH_JUDGE_MARK)) == 4
    assert "could not be read" not in (run / "reviews/follow-ups.md").read_text()
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_a_verdict_still_unreadable_goes_on_with_a_note_the_pull_request_carries(tmp_path):
    """D3, R11: a judge whose verdict is unreadable again is not asked a third time. The
    QA gate goes on to the overwatch with a note; the overwatch gate goes on with a note
    that acceptance was not judged; and the pull request does not say the audit passed."""
    repo = git_repo(tmp_path / "repo")
    model = FakeModel(_answers(_round(
        _tool("built"), judge=[Scripted("Looks fine to me."), Scripted("Still fine.")],
        overwatch=[Scripted("VERDICT: PASS (in prose)"), Scripted("VERDICT: PASS")])))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, QA_JUDGE_MARK)) == 2
    assert len(_prompts(model, OVERWATCH_JUDGE_MARK)) == 2
    assert not result.facts.get("review_attempts_used")
    gate = (run / "reviews/qa-gate.txt").read_text()
    assert gate.startswith("proceed: the QA judge's verdict could not be read "
                           "(qa-judge.json holds no JSON object), also when it was asked again"), gate
    follow_ups = (run / "reviews/follow-ups.md").read_text()
    assert "the change went on without either verdict. It wrote: Still fine." in follow_ups
    assert "acceptance was not judged, so check each ask and correction by hand" in follow_ups
    body = (run / delivery.BODY).read_text()
    assert "- **Reviews:** not all review steps completed." in body
    assert "overwatch audit passed" not in body


@pytest.mark.parametrize("allowed, verdicts", [(0, ["proceed"]), (1, ["reread", "proceed"]),
                                              (2, ["reread", "reread", "proceed"])])
def test_the_rereads_follow_their_knob(tmp_path, allowed, verdicts):
    """The reread count is code-side: a fact the gate keeps, capped by the frozen
    `judge_rereads` knob."""
    ctx = _gate_ctx(tmp_path, "not a verdict")
    ctx.knobs["judge_rereads"] = allowed
    assert [str(design_ops.read_qa_judge(ctx)) for _ in verdicts] == verdicts
    assert ctx.facts.get("qa_judge_rereads", 0) == allowed
    assert not ctx.facts.get("review_attempts_used")


# ── the judges' place in the graph (C52) ─────────────────────────────────────
@pytest.mark.parametrize("mode", [DesignMode, CreateMode, EditMode])
def test_the_two_judges_run_in_parallel_with_one_gate(mode):
    """C52: after the probe rerun, the synthesis and the correction audit, the QA judge
    and the overwatch start at once; each branch ends in a read gate that rereads only its
    own judge; one gate decides from both, back to the builder (through pick_corrections,
    dm-226) or on to the report. There is no coverage re-run and no free audit round."""
    graph = mode().build()
    assert graph.nodes["synthesize_qa"].call == "refactory_dsh.design_ops:synthesize_qa"
    assert [e.target for e in graph.out_edges("rerun_probes")] == ["synthesize_qa"]
    assert [e.target for e in graph.out_edges("synthesize_qa")] == ["audit_corrections"]
    assert [e.target for e in graph.out_edges("audit_corrections")] == ["fork_judges"]
    assert graph.nodes["fork_judges"].targets == ("qa_judge", "overwatch")
    assert graph.nodes["join_judges"].sources == ("read_qa_judge", "read_overwatch")
    for judge, gate, count in (("qa_judge", "read_qa_judge", "qa_judge_rereads"),
                               ("overwatch", "read_overwatch", "overwatch_rereads")):
        assert graph.nodes[gate].evaluator == f"refactory_dsh.design_ops:{gate}"
        assert {(e.target, e.condition) for e in graph.out_edges(gate)} == {
            (judge, "reread"), ("join_judges", "proceed")}
        assert count in graph.nodes[gate].produces and "judge_rereads" in graph.nodes[gate].knobs
    assert graph.nodes["gate_judges"].evaluator == "refactory_dsh.design_ops:gate_judges"
    assert {(e.target, e.condition) for e in graph.out_edges("gate_judges")} == {
        ("pick_corrections", "reloop"), ("report", "proceed")}
    for gone in ("gate_qa", "gate_overwatch", "qa_director_rerun"):
        assert gone not in graph.nodes
    knob = mode.declare()["judge_rereads"]
    assert (knob.default, knob.frozen) == (1, True)
    # The overwatch writes the evidence map; the QA judge no longer does. The audit
    # measures the code reviewer's sites, so it needs neither judge.
    assert evidence.AUDIT in graph.nodes["overwatch"].writes
    assert "Write intent-audit.json as" in graph.nodes["overwatch"].prompt_template
    assert evidence.AUDIT not in graph.nodes["qa_judge"].writes
    assert "Write intent-audit.json as" not in graph.nodes["qa_judge"].prompt_template
    assert '"correction_sites"' in graph.nodes["code_reviewer"].prompt_template
    assert "reviews/code-review.md" in graph.nodes["audit_corrections"].reads
    assert evidence.CORRECTION_SITES in graph.nodes["audit_corrections"].writes
    assert "correction-audit.json" in graph.nodes["audit_corrections"].writes
    # The QA judge reads the whole design and the validation receipt.
    assert {"design.md", evidence.EVIDENCE} <= set(graph.nodes["qa_judge"].reads)
    # Neither judge reads the other's verdict, and neither declares the optional verifier's
    # report or a file a skipped audit would not leave (a declared input must exist on
    # the spine).
    for node, other in (("qa_judge", judges.OVERWATCH_VERDICT), ("overwatch", judges.QA_JUDGE)):
        assert other not in graph.nodes[node].reads
        assert other not in graph.nodes[node].prompt_template
        assert "reviews/verification.md" not in graph.nodes[node].reads
        assert "correction-audit.json" not in graph.nodes[node].reads
        assert "{{correction_audit}}" in graph.nodes[node].prompt_template
    assert evidence.AUDIT not in graph.nodes["overwatch"].reads


def test_the_judges_answer_in_their_verdicts_not_in_review_markers():
    """R17: neither judge inherits the review context that says to write `UNAVAILABLE:`
    into a report or to resolve errors in its own report; each is told that a missing
    dependency is a must-fix item in its JSON."""
    from refactory_dsh.authoring_evidence import FULL_REVIEW_CONTEXT

    assert "write `UNAVAILABLE:`" in FULL_REVIEW_CONTEXT
    graph = DesignMode().build()
    for node in ("qa_judge", "overwatch"):
        prompt = graph.nodes[node].prompt_template
        assert "write `UNAVAILABLE:`" not in prompt, node
        assert "in your own report" not in prompt, node
        assert "BLOCKING" not in prompt and "VERDICT:" not in prompt, node
        assert "must_fix item whose `what` starts with `UNAVAILABLE:`" in prompt, node
        assert '"severity": "critical" | "high" | "medium" | "low"' in prompt, node
    assert "{{runtime_evidence}}" in graph.nodes["overwatch"].prompt_template


# ── the judges' files ──────────────────────────────────────────────────────────
def test_a_judgment_is_one_json_object_and_a_redo_names_what_to_fix():
    """D9: the file's only JSON content is one object -- bare, fenced, or among prose.
    Two objects are unreadable; braces in prose are not objects."""
    verdict = qa_judgment("proceed", follow_ups=["docs"])
    for text in (verdict, "```json\n" + verdict + "\n```",
                 "Here is my verdict:\n```json\n" + verdict + "\n```\nThat is all {really}.",
                 "Verdict follows " + verdict + " -- done."):
        assert judges.parse(text, judges.QA_VERDICTS).follow_ups == ("docs",), text
    for text, why in (("VERDICT: PASS", "holds no JSON object"),
                      ("Example: " + qa_judgment("redo", must_fix=["x"]) + "\nMine: " + verdict,
                       "holds 2 JSON objects; it must hold exactly one"),
                      (json.dumps({"verdict": "maybe"}), "has verdict 'maybe'"),
                      (qa_judgment("redo"), "says redo but names nothing to fix"),
                      (json.dumps({"verdict": "proceed", "must_fix": "x"}), "must_fix is not a list")):
        with pytest.raises(judges.Unreadable, match=why):
            judges.parse(text, judges.QA_VERDICTS)
    parsed = judges.parse(overwatch_judgment("redo", corrections=[
        {"id": "ledger-3", "met": False, "evidence": "x"}, {"id": "ledger-4", "met": None}]),
        judges.OVERWATCH_VERDICTS)
    assert [item["id"] for item in parsed.unmet] == ["ledger-3"]
    assert [item["id"] for item in parsed.unjudged] == ["ledger-4"]
    # A must-fix item with no severity is high: a missing label never lets a defect through.
    [item] = judges.parse(qa_judgment("redo", must_fix=[{"what": "x"}]), judges.QA_VERDICTS).must_fix
    assert (item["severity"], item["breaks"], judges.blocks(item)) == ("high", "none", True)


def test_the_synthesis_carries_every_review_unread_and_the_verifier_only_when_it_reported(tmp_path):
    """R05: each review goes to the QA judge exactly as written, with nothing a parser read
    out of it, and the verifier only when it reported."""
    ctx = nn.RunContext(tmp_path, facts={"check": "python tool.py", "validation": "(the check passed)"})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, f"{name}: BLOCKING: tool.py: quoted\nmore prose\n")
    ctx.write_text("design.md", "# T\n\n## Changes\n\n- tool.py\n\n## Docs\n\n- none\n")
    body = design_ops.synthesize_qa(ctx)["qa"]
    for name, who in design_ops.DESIGN_QA_REVIEWS:
        assert f"## {name} (the {who})\n\n{name}: BLOCKING: tool.py: quoted\nmore prose\n\n" in body
    assert "verification" not in body, "a verifier that left nothing is simply absent"
    assert "## The design's Changes\n\n- tool.py\n" in body
    ctx.write_text(design_ops.VERIFICATION, "the verifier's report\n")
    assert "the verifier's report" in design_ops.synthesize_qa(ctx)["qa"]


def test_each_round_starts_with_nothing_an_earlier_round_judged(tmp_path):
    """A skipped judge or audit leaves nothing for its gate or the overwatch: the last
    round's verdicts, evidence map and audit are set aside, kept, when the round starts."""
    ctx = nn.RunContext(tmp_path, facts={"check": "true"})
    for name in design_ops.JUDGING_FILES:
        ctx.write_text(name, f"{name} from the last round")
    produced = design_ops.synthesize_qa(ctx)
    assert not any((tmp_path / name).exists() for name in design_ops.JUDGING_FILES)
    [kept] = list((tmp_path / design_ops.JUDGING_HISTORY).iterdir())
    assert sorted(path.name for path in kept.iterdir()) == sorted(design_ops.JUDGING_FILES)
    assert (produced["qa_judge_rereads"], produced["overwatch_rereads"]) == (0, 0)
    assert produced["correction_audit"] == "(the correction audit has not run this round)"


def _gate_ctx(tmp_path: Path, judgment: str, **facts) -> nn.RunContext:
    """A run directory with this attempt's three reviews and the QA judge's file."""
    ctx = nn.RunContext(tmp_path, facts=facts)
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.QA_JUDGE, judgment)
    return ctx


def _overwatch_ctx(tmp_path: Path, judgment: str, **facts) -> nn.RunContext:
    """This attempt's three reviews and the overwatch's file, with a QA judge that
    proceeds beside it (C52), so the overwatch alone decides."""
    ctx = _gate_ctx(tmp_path, qa_judgment("proceed"), **facts)
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    return ctx


UNAVAILABLE_ITEM = {"what": "UNAVAILABLE: no browser to render the page; install chromium"}


@pytest.mark.parametrize("gate, context, text", [
    (gate, context, text)
    for gate in ("read", "gate_judges")
    for context, text in (
        (_gate_ctx, qa_judgment("redo", must_fix=[UNAVAILABLE_ITEM])),
        (_overwatch_ctx, overwatch_judgment("redo", must_fix=[UNAVAILABLE_ITEM])),
        (_gate_ctx, "UNAVAILABLE: no browser to render the page; install chromium"),
        (_overwatch_ctx,
         "I could not judge.\nUNAVAILABLE: no browser to render the page; install chromium\n"))
])
def test_a_judge_that_needs_an_unavailable_tool_stops_the_run(tmp_path, gate, context, text):
    """R17: a judge says a dependency is missing in a must-fix item, or its file holds no
    verdict but an `UNAVAILABLE:` line, as create's overwatch report would, and the run
    stops for a person instead of sending the builder a defect it cannot fix, or reading
    the judge again."""
    ctx = context(tmp_path, text)
    gate = gate if gate != "read" else ("read_qa_judge" if context is _gate_ctx else "read_overwatch")
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: no browser"):
        getattr(design_ops, gate)(ctx)
    assert not ctx.facts.get("review_attempts_used") and not ctx.facts.get("qa_judge_rereads")


@pytest.mark.parametrize("gate, context, verdict", [
    ("read_qa_judge", _gate_ctx, qa_judgment("proceed")),
    ("read_overwatch", _overwatch_ctx, overwatch_judgment("pass")),
    ("gate_judges", _gate_ctx, qa_judgment("proceed")),
])
def test_an_unavailable_line_beside_a_readable_verdict_decides_nothing(tmp_path, gate, context, verdict):
    """A readable verdict decides: prose beside it that starts `UNAVAILABLE:` is not a stop.
    A judge that needs a tool says so in a must-fix item, which its gate stops on."""
    ctx = context(tmp_path, "UNAVAILABLE: none, all tools present\n" + verdict)
    assert getattr(design_ops, gate)(ctx) == "proceed"


def test_a_review_that_says_a_tool_is_unavailable_stops_the_run(tmp_path):
    """R14: as before, a review line starting `UNAVAILABLE:` stops the run."""
    ctx = _gate_ctx(tmp_path, qa_judgment("proceed"))
    ctx.write_text("reviews/qa.md", "ran what I could\nUNAVAILABLE: no display; run under xvfb\n")
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: no display"):
        design_ops.gate_judges(ctx)


def test_a_review_that_left_nothing_sends_the_change_back_whatever_the_judge_says(tmp_path):
    """An absent review is not a passed one: that stays structural, as it was."""
    ctx = _gate_ctx(tmp_path, qa_judgment("proceed"))
    ctx.write_text("reviews/qa.md", "")
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "a review did not run: reviews/qa.md" in verdict.reason
    assert ctx.facts["review_attempts_used"] == 1


@pytest.mark.parametrize("context, text", [
    (_gate_ctx, qa_judgment("proceed")),
    (_overwatch_ctx, overwatch_judgment("pass")),
])
def test_a_stale_sign_off_sends_the_change_back_whatever_the_judge_says(tmp_path, context, text):
    """R13, R18: a review or overwatch whose sign-off is not current for this attempt --
    here, runtime evidence the run recorded but cannot find -- sends the change back even
    when its judge proceeds or passes."""
    ctx = context(tmp_path, text, runtime_evidence="recorded")
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "authoritative runtime evidence is missing" in verdict.reason
    assert ctx.facts["review_attempts_used"] == 1


MINOR = {"source": "code_reviewer", "where": "tool.py:3", "what": "no --quiet flag",
         "why": "nice to have", "severity": "low", "breaks": "none"}


@pytest.mark.parametrize("item, back", [
    (MINOR, False),
    ({**MINOR, "severity": "medium"}, False),
    ({**MINOR, "severity": "high"}, True),
    ({**MINOR, "severity": "critical"}, True),
    ({**MINOR, "severity": "medium", "breaks": "ask"}, True),
    ({**MINOR, "severity": "low", "breaks": "correction"}, True),
    ({**MINOR, "severity": "low", "breaks": "health"}, True),
    ({**MINOR, "severity": "low", "breaks": "regression"}, True),
    ({key: value for key, value in MINOR.items() if key != "severity"}, True),
])
def test_only_what_holds_the_change_back_sends_it_back(tmp_path, item, back):
    """The severity bar (remote-factory design-v2's rule): a redo goes back only for an
    item that is critical or high, or breaks an ask, a correction or the health check.
    Otherwise the change goes on and the items are follow-ups (R15)."""
    ctx = _gate_ctx(tmp_path, qa_judgment("redo", must_fix=[item]))
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == ("reloop" if back else "proceed")
    if not back:
        follow_ups = (tmp_path / "reviews/follow-ups.md").read_text()
        assert "[code_reviewer] tool.py:3: no --quiet flag" in follow_ups
        assert "asked for a redo, but nothing it named holds the change back" in follow_ups


#: The finding that cost b2_pitfalls_research a second build round: a tautological
#: assertion, which the judge sent back as breaking a correction.
TAUTOLOGY = {"source": "verifier", "where": "tests/test_pitfalls.py:394",
             "what": "tautological assertion: the OR is already true from line 391",
             "why": "the correction asks that both still appear", "kind": "test",
             "severity": "medium", "breaks": "correction"}


@pytest.mark.parametrize("item, back", [
    # A weakened test is a follow-up whatever it breaks: no detector separates a
    # loosened assertion from an expected value updated to match a required behaviour.
    (TAUTOLOGY, False),
    ({**TAUTOLOGY, "breaks": "none"}, False),
    ({**TAUTOLOGY, "severity": "high", "breaks": "none"}, False),
    ({**TAUTOLOGY, "kind": "docs", "severity": "high"}, False),
    ({**TAUTOLOGY, "kind": "style", "severity": "critical"}, False),
    # An unbuilt ask, a failing check, and a high or critical product defect send it back.
    ({**MINOR, "kind": "ask", "severity": "low"}, True),
    ({**MINOR, "kind": "check", "severity": "low"}, True),
    ({**MINOR, "kind": "defect", "severity": "high"}, True),
    ({**MINOR, "kind": "defect", "severity": "critical"}, True),
    # Any other product defect is a follow-up, and a kind the judge misspells is a defect.
    ({**MINOR, "kind": "defect", "severity": "medium"}, False),
    ({**MINOR, "kind": "refactor", "severity": "high"}, True),
])
@pytest.mark.parametrize("context, judgment", [
    (_gate_ctx, qa_judgment),
    (_overwatch_ctx, overwatch_judgment),
])
def test_a_must_fix_the_judge_labels_a_test_docs_or_style_nit_is_a_follow_up(
        tmp_path, monkeypatch, context, judgment, item, back):
    """The send-back bar by `kind`: only an unbuilt ask, a failing check or a critical or
    high product defect goes back. What the judge itself labels test, docs or style is a
    follow-up the pull request lists, not a build round."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = context(tmp_path, judgment("redo", must_fix=[item]))
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == ("reloop" if back else "proceed")
    if not back:
        assert item["what"] in (tmp_path / "reviews/follow-ups.md").read_text()


def test_the_judge_prompts_state_the_bar_and_ask_for_each_items_kind():
    """Both judges are told what sends a change back, what is always a follow-up, and to
    label every must-fix item with its kind. The prompt distinguishes weakened tests
    (block) from missing tests (follow-up)."""
    from refactory_dsh import design
    for prompt in (design.QA_JUDGE_PROMPT, design.OVERWATCH_PROMPT):
        assert '"kind": "ask" | "check" | "defect" | "test" | "docs" | "style"' in prompt
        assert "weakened existing test" in prompt
        assert "merely missing test" in prompt
        flat = " ".join(prompt.split())
        assert "A form the brief pins for a test" in flat
        assert "a test not in that form leaves the ask unbuilt (`kind` `ask`)" in flat
        assert "An ask whose only evidence is a test that cannot fail is not shown built" in flat
        assert "reverted the ask's code and its test still passed" in flat
        assert "supplies the behaviour itself" in flat
        assert "report it with `kind` `ask`, not `test`" in flat
        # measure11: the verifier left two pinned asks "UNCHECKED on spine" and "READ, not
        # probed", and the judge passed both.
        assert ("Nor is an ask on a runtime the brief names (the walker or the spine) shown "
                "built when nothing in the reviews or the tests ran it on that runtime") in flat
        assert ("a review that left it UNCHECKED or only read the code there, or a design's "
                "\"already works\" claim, is not such a run") in flat
        assert ("Unless a test or probe that runs on that runtime already shows it, report it "
                "with `kind` `ask` and say in its `what` that a test or probe on that runtime "
                "clears it") in flat
        assert ("If that runtime cannot be run in this environment at all (not merely that a "
                "review ran out of time or hit an environment error it could fix), treat it as "
                "an unavailable tool") in flat


def test_both_judges_get_the_one_brief_conflict_rule():
    """C52: judging in parallel, neither judge reads the other's dismissals. Both get the
    same rule for a failing probe, with the same field names the gate keys on, and both
    write `dismissed`; the gate clears a probe only when both dismissed it."""
    from refactory_dsh import build_loop, design
    for prompt in (design.QA_JUDGE_PROMPT, design.OVERWATCH_PROMPT):
        assert build_loop.PROBE_CONFLICT_RULE in prompt
        assert build_loop.DISMISSED_SHAPE in prompt
        flat = " ".join(prompt.split())
        assert "`probe` and that ask in `conflicts_with`" in flat
        assert "Check the conflict is real: if both asks can be met, the unmet one is unbuilt." in flat
        assert "alone never makes `redo`" in flat
        assert "you do not see its verdict, nor it yours" in flat
        assert "qa-judge.json`" not in prompt.replace("Write `" + judges.QA_JUDGE, "")
    conflict = judges.Judgment("proceed", dismissed=(
        {"source": "verifier", "finding": "f", "why": "w",
         "probe": "probes/edge.py", "conflicts_with": "the other ask"},))
    assert set(judges.brief_conflicts(conflict)) == {"probes/edge.py"}


@pytest.mark.parametrize("probe, cleared", [
    ("reviews/probes/R1-1.py", ["reviews/probes/R1-1.py"]),
    ("./reviews/probes/R1-1.py", ["reviews/probes/R1-1.py"]),
    ("probes/R1-1.py", ["reviews/probes/R1-1.py"]),
    # The bare file name is two cases' here, so it clears neither.
    ("R1-1.py", []),
    ("reviews/success/R1-1.py", ["reviews/success/R1-1.py"]),
    ("R2-1.py", ["reviews/probes/R2-1.py"]),
    ("other/R2-1.py", []),
    # An absolute path the judge wrote ends in the case's own path.
    ("/home/someone/run/reviews/probes/R2-1.py", ["reviews/probes/R2-1.py"]),
    ("/home/someone/run/reviews/success/R1-1.py", ["reviews/success/R1-1.py"]),
])
def test_a_dismissal_clears_the_case_it_names_never_a_namesake(probe, cleared):
    """Dismissals are keyed by the case's path, not its file name (C55 v1): a verifier's
    probe and another case of the same name in another folder are told apart."""
    failing = [{"where": "reviews/probes/R1-1.py"}, {"where": "reviews/success/R1-1.py"},
               {"where": "reviews/probes/R2-1.py"}]
    conflicts = judges.brief_conflicts(judges.Judgment("proceed", dismissed=(
        {"source": "verifier", "finding": "f", "why": "w", "probe": probe,
         "conflicts_with": "the other ask"},)))
    assert [item["where"] for item in failing
            if judges.conflict_for(item, conflicts, failing) is not None] == cleared


def test_a_weakened_test_does_not_cost_a_build_round(tmp_path):
    """A weakened test with breaks='correction' is reported, not sent back.

    It reaches the pull request as a follow-up, so the build does not pay a round for
    a finding that may well be the edit the brief required."""
    repo = git_repo(tmp_path / "repo")
    model = FakeModel(_answers(
        _round(_tool("bilt"), judge=qa_judgment("redo", must_fix=[TAUTOLOGY])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, EMIT_MARK)) == 1, (
        "a weakened test must not cause a second build round")
    assert TAUTOLOGY["what"] in (run / "reviews/follow-ups.md").read_text(), (
        "the weakened test must still be reported as a follow-up")


def test_a_weakened_test_is_a_follow_up_whatever_it_breaks():
    """Directly call judges.blocks: no `test` item blocks, whatever its `breaks`.

    The detector behind it cannot tell a loosened assertion from an expected value
    updated to match a behaviour the brief asked for, and the second is the required
    edit for a behaviour-change brief, so blocking on it sent legitimate builds back.
    It is reported and a person judges it."""
    assert judges.blocks({"kind": "test", "breaks": "correction"}) is False
    assert judges.blocks({"kind": "test", "breaks": "ask"}) is False
    assert judges.blocks({"kind": "test", "breaks": "none"}) is False
    assert judges.blocks({"kind": "test", "breaks": ""}) is False
    assert judges.blocks({"kind": "test"}) is False
    # An ask or a check still blocks, so the bar has not been removed wholesale.
    assert judges.blocks({"kind": "ask", "breaks": "ask"}) is True
    assert judges.blocks({"kind": "check", "breaks": "none"}) is True


def test_an_unbuilt_ask_still_sends_the_change_back(tmp_path):
    repo = git_repo(tmp_path / "repo")
    unbuilt = {"source": "code_reviewer", "where": "tool.py:1", "what": "the --quiet flag the "
               "brief asks for is not built", "why": "an ask", "kind": "ask", "severity": "low",
               "breaks": "ask"}
    model = FakeModel(_answers(
        _round(_tool("bilt"), judge=qa_judgment("redo", must_fix=[unbuilt])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    result = _design(tmp_path / "run", model, repo)
    assert result.exit_ok, result.error
    emits = _prompts(model, EMIT_MARK)
    assert len(emits) == 2 and "the --quiet flag the brief asks for" in model.prompts[emits[1]]


def test_a_high_severity_product_defect_still_sends_the_change_back(tmp_path):
    repo = git_repo(tmp_path / "repo")
    crash = {"source": "qa_director", "where": "tool.py:2", "what": "crashes on empty input",
             "why": "data loss", "kind": "defect", "severity": "high", "breaks": "none"}
    model = FakeModel(_answers(
        _round(_tool("bilt"), judge=qa_judgment("redo", must_fix=[crash])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    result = _design(tmp_path / "run", model, repo)
    assert result.exit_ok, result.error
    emits = _builds(model)
    assert len(emits) == 2 and "crashes on empty input" in model.prompts[emits[1]]


def test_the_tautology_does_not_block_on_the_spine_either(tmp_path, monkeypatch):
    """gate_qa runs as its own process on the spine, and agrees with the walker.

    A weakened test proceeds whatever it breaks, on both runtimes; a check item below
    still sends the build back, so the bar itself is intact."""
    run = _spine_run(tmp_path, qa_judgment("redo", must_fix=[TAUTOLOGY]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "proceed"

    # And with breaks='none', as before.
    (run / judges.QA_JUDGE).write_text(qa_judgment("redo", must_fix=[
        {**TAUTOLOGY, "breaks": "none"}]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "proceed"

    (run / judges.QA_JUDGE).write_text(qa_judgment("redo", must_fix=[
        {**TAUTOLOGY, "kind": "check", "what": "the check fails"}]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "reloop" and "the check fails" in out


def test_a_proceed_lists_the_must_fix_items_it_left(tmp_path):
    """R15: a proceed that still names must-fix items lists them on the pull request."""
    ctx = _gate_ctx(tmp_path, qa_judgment("proceed", must_fix=[{**MINOR, "severity": "high"}]))
    assert design_ops.gate_judges(ctx) == "proceed"
    assert ("[code_reviewer] tool.py:3: no --quiet flag (why: nice to have) (high) "
            "(the QA judge proceeded with this listed as must-fix)"
            in (tmp_path / "reviews/follow-ups.md").read_text())


def test_an_overwatch_pass_with_an_unmet_correction_goes_back_naming_it(tmp_path):
    """D4: a correction the overwatch finds not met does not ship, whatever its verdict:
    the change goes back with the correction and the overwatch's evidence, and spends a
    review attempt."""
    ctx = _overwatch_ctx(tmp_path, overwatch_judgment("pass", corrections=[
        {"id": "ledger-2", "met": False, "evidence": "calc.py:2 still returns x > 0"}]))
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    assert "- correction ledger-2: NOT met — calc.py:2 still returns x > 0" in verdict.reason
    assert ctx.facts["review_attempts_used"] == 1
    assert "ledger-2: NOT met" in ctx.facts["qa_gate"]
    assert "ledger-2: NOT met" in (tmp_path / "reviews/overwatch-gate.txt").read_text()


@pytest.mark.parametrize("corrections, shown", [
    ([{"id": "ledger-2", "met": False, "evidence": "UNMET-EVIDENCE-42"}],
     "- correction ledger-2: NOT met — UNMET-EVIDENCE-42"),
    ([{"id": "ledger-3", "met": None}], "- correction ledger-3: not judged"),
])
def test_an_overwatch_redo_for_a_correction_tells_the_builder_which_and_why(tmp_path, corrections, shown):
    """R09, R20: a redo that names only a correction, unmet or not judged, sends the
    builder that correction with the overwatch's evidence."""
    ctx = _overwatch_ctx(tmp_path, overwatch_judgment("redo", corrections=corrections))
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and shown in verdict.reason
    assert shown in ctx.facts["validation"]


def test_a_minor_overwatch_redo_goes_on_but_an_unmet_correction_still_goes_back(tmp_path):
    """The severity bar applies to the overwatch's must-fix items, except that an unmet
    correction always sends the change back."""
    ctx = _overwatch_ctx(tmp_path, overwatch_judgment("redo", must_fix=[MINOR]))
    assert design_ops.gate_judges(ctx) == "proceed"
    assert "no --quiet flag" in (tmp_path / "reviews/follow-ups.md").read_text()
    ctx = _overwatch_ctx(tmp_path, overwatch_judgment("redo", must_fix=[MINOR], corrections=[
        {"id": "ledger-2", "met": False, "evidence": "e"}]))
    assert design_ops.gate_judges(ctx) == "reloop"


def test_a_pass_lists_what_it_did_not_judge_and_the_must_fix_it_left(tmp_path, monkeypatch):
    """R10, R16: a pass ships, and the pull request names every correction the overwatch
    did not judge -- listed without a decision, or not listed at all -- and every must-fix
    item it left."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _overwatch_ctx(tmp_path, overwatch_judgment(
        "pass", must_fix=[{**MINOR, "severity": "high"}],
        corrections=[{"id": "ledger-2", "met": None, "evidence": "could not run it"}]))
    ctx.write_json(evidence.EVIDENCE, {"requirements": [
        {"id": "ledger-2", "kind": "correction", "text": "a"},
        {"id": "ledger-3", "kind": "constraint", "text": "b"}]})
    assert design_ops.gate_judges(ctx) == "proceed"
    follow_ups = (tmp_path / "reviews/follow-ups.md").read_text()
    assert ("correction ledger-2: not judged — could not run it (the overwatch could not judge it)"
            in follow_ups)
    assert "correction ledger-3: the overwatch did not judge it" in follow_ups
    assert "no --quiet flag" in follow_ups and "(the overwatch passed with this listed as must-fix)" in follow_ups


def test_a_verdict_among_prose_is_read(tmp_path):
    """D9: the overwatch's one JSON object, fenced among prose, decides the gate."""
    ctx = _overwatch_ctx(tmp_path, "Here is my verdict:\n```json\n" + overwatch_judgment("pass")
                         + "\n```\nAll asks have evidence.")
    assert design_ops.gate_judges(ctx) == "proceed"
    assert (tmp_path / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_an_unreadable_overwatch_verdict_is_read_again_then_goes_on_with_a_note(tmp_path):
    """Sending the builder back cannot repair a judge's file: it is read again once, and
    then the change goes on, with the pull request saying acceptance was not judged and
    what the overwatch wrote."""
    ctx = _overwatch_ctx(tmp_path, "VERDICT: FAIL\nthe ask has no evidence")
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.QA_JUDGE, qa_judgment("proceed"))
    first = design_ops.read_overwatch(ctx)
    assert first == "reread" and "holds no JSON object" in first.reason
    assert ctx.facts["overwatch_rereads"] == 1
    assert "overwatch-verdict.json holds no JSON object" in ctx.facts["overwatch_reread"]
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert design_ops.gate_judges(ctx) == "proceed"
    notes = (tmp_path / "reviews/follow-ups.md").read_text()
    assert "acceptance was not judged" in notes
    assert "It wrote: VERDICT: FAIL the ask has no evidence" in notes
    assert not ctx.facts.get("review_attempts_used")


def test_the_audit_writes_its_file_every_round_even_with_nothing_to_measure(tmp_path):
    """A round with nothing to audit still writes this round's audit, for the overwatch."""
    ctx = nn.RunContext(tmp_path)
    ctx.write_json("correction-audit.json", [{"id": "ledger-9", "clauses": []}])
    produced = design_ops.audit_corrections(ctx)
    assert json.loads((tmp_path / "correction-audit.json").read_text()) == []
    assert produced["correction_audit"].startswith("No correction or constraint")


def test_the_report_refuses_a_sign_off_that_is_no_longer_current(tmp_path):
    """R12: the judged report still refuses when a review's sign-off is not current: here
    the approved design changed after the reviews signed off."""
    repo = git_repo(tmp_path / "repo")
    model = FakeModel(_answers(_round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)
    assert result.exit_ok, result.error
    # The knobs the check recorded its settings under, as the run's own context has them.
    settings = json.loads((run / evidence.EVIDENCE).read_text())["settings"]
    ctx = nn.RunContext(run, knobs=settings, facts=result.facts, enforce_writes=False)
    design_ops.report_judged(ctx)
    (run / "design.md").write_text((run / "design.md").read_text() + "\nchanged after review\n")
    with pytest.raises(ValueError, match="authoring sign-off is incomplete or stale"):
        design_ops.report_judged(ctx)


# ── the gates on the spine: each its own process, through refactory_dsh.run ───
def _spine_run(tmp_path: Path, judgment: str, **knobs: int) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    mode = DesignMode()
    state = mode.state_dict()
    for key, value in knobs.items():
        state["knobs"][key]["value"] = value
    mode.load_state_dict(state)
    lowering.write_declarations(mode.state_dict(), run)
    (run / "facts.json").write_text(json.dumps({"name": NAME, "brief": "a tool", "check": "true"}))
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text("BLOCKING: tool.py: quoted in prose\n")
    (run / judges.QA_JUDGE).write_text(judgment)
    return run


def _on_the_spine(run: Path, monkeypatch, node: str, kind: str,
                  knobs: dict[str, int]) -> tuple[int, str, str]:
    """Run one design_ops node as the spine does: its own command, its declaration in
    DSH_WORKFLOW_NODE, its facts read from and written back to facts.json."""
    monkeypatch.setenv("REFACTORY_WORKDIR", str(run))
    monkeypatch.setenv("DSH_WORKFLOW_NODE", json.dumps({"id": node, "type": kind}))
    monkeypatch.setenv("REFACTORY_KNOBS", json.dumps(knobs))
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    code = runner_main([f"{design_ops.__name__}:{node}", "--node", node])
    monkeypatch.undo()
    return code, out.getvalue(), err.getvalue()


def _gate_judges_on_the_spine(run: Path, monkeypatch, knobs: dict[str, int]) -> tuple[int, str, str]:
    return _on_the_spine(run, monkeypatch, "gate_judges", "gate", knobs)


def test_gate_judges_on_the_spine_routes_on_the_judge_file(tmp_path, monkeypatch):
    """The spine runs gate_judges as a process reading qa-judge.json: the verdict is the last
    line it prints, the must-fix item the reason before it, and the facts it set are
    written back for the next node."""
    knobs = {"review_attempts": 3, "check_attempts": 3}
    must_fix = {"source": "qa_director", "where": "tool.py:2", "what": "crashes on empty input",
                "why": "the brief asks for any input"}
    run = _spine_run(tmp_path, qa_judgment("redo", must_fix=[must_fix]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines[-1] == "reloop"
    assert "tool.py:2: crashes on empty input" in out
    facts = json.loads((run / "facts.json").read_text())
    assert facts["review_attempts_used"] == 1
    assert "crashes on empty input" in facts["qa_gate"]

    (run / judges.QA_JUDGE).write_text(qa_judgment("proceed", follow_ups=["a docs line"]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    assert "a docs line (qa)" in (run / "reviews/follow-ups.md").read_text()


def test_gate_judges_on_the_spine_stops_at_the_review_limit(tmp_path, monkeypatch):
    run = _spine_run(tmp_path, qa_judgment("redo", must_fix=[{"what": "still broken"}]))
    code, _, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 1, "check_attempts": 3})
    assert code == 3, err
    assert FAILURE_MARKER in err and "review reloop limit reached after 1" in err


def test_a_judge_that_left_no_file_is_read_again_then_decided_without_on_the_spine(
        tmp_path, monkeypatch):
    """A judge that left no file does not stall its branch: its read gate asks it again
    once, with no builder round, then proceeds to the join, and gate_judges goes on with
    the note."""
    run = _spine_run(tmp_path, "")
    (run / judges.QA_JUDGE).unlink()
    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("pass"))
    knobs = {"review_attempts": 3, "judge_rereads": 1}
    code, out, err = _on_the_spine(run, monkeypatch, "read_qa_judge", "gate", knobs)
    assert code == 0, err
    assert out.split()[-1] == "reread" and "qa-judge.json was not written" in out
    facts = json.loads((run / "facts.json").read_text())
    assert facts["qa_judge_rereads"] == 1 and not facts.get("review_attempts_used")
    assert "qa-judge.json was not written" in facts["qa_judge_reread"]
    code, out, err = _on_the_spine(run, monkeypatch, "read_qa_judge", "gate", knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    assert "qa-judge.json was not written" in (run / "reviews/qa-gate.txt").read_text()


def test_the_qa_tail_runs_node_by_node_on_the_spine(tmp_path, monkeypatch):
    """synthesize_qa, audit_corrections, both read gates and gate_judges, each its own
    process with the lowered graph's declarations: every fact and file they set is
    declared, and gate_judges routes on both verdicts."""
    knobs = {"review_attempts": 3, "check_attempts": 3}
    run = _spine_run(tmp_path, qa_judgment("proceed"))
    (run / "design.md").write_text("# T\n\n## Changes\n\n- tool.py\n")
    (run / "check-record.json").write_text(json.dumps({"status": "pass"}))
    code, out, err = _on_the_spine(run, monkeypatch, "synthesize_qa", "op", knobs)
    assert code == 0, err
    # The round starts with nothing an earlier round judged: _spine_run's judge file is
    # set aside, and the judge writes this round's.
    assert not (run / judges.QA_JUDGE).exists()
    assert json.loads((run / "facts.json").read_text())["correction_audit"] == (
        "(the correction audit has not run this round)")
    code, out, err = _on_the_spine(run, monkeypatch, "audit_corrections", "op", knobs)
    assert code == 0, err
    (run / judges.QA_JUDGE).write_text(qa_judgment("proceed"))
    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("redo", must_fix=[
        {"source": "overwatch", "where": "tool.py:1", "what": "no evidence for the ask"}]))
    for node in ("read_qa_judge", "read_overwatch"):
        code, out, err = _on_the_spine(run, monkeypatch, node, "gate", knobs)
        assert code == 0, (node, err)
        assert out.split()[-1] == "proceed"
    assert "## The design's Changes\n\n- tool.py" in (run / "reviews/qa-synthesized.md").read_text()
    assert json.loads((run / "correction-audit.json").read_text()) == []
    facts = json.loads((run / "facts.json").read_text())
    assert facts["qa_missing"] == 0 and facts["correction_audit"].startswith("No correction")

    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "reloop" and "no evidence for the ask" in out
    assert json.loads((run / "facts.json").read_text())["review_attempts_used"] == 1

    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("pass"))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_a_skipped_judge_never_reads_an_earlier_rounds_verdict_on_the_spine(tmp_path, monkeypatch):
    """A person skips the QA judge on round 2: its read gate does not read round 1's redo
    again. The round's start set it aside, so the judge is asked again instead, with no
    builder round."""
    knobs = {"review_attempts": 3, "check_attempts": 3}
    run = _spine_run(tmp_path, qa_judgment("redo", must_fix=[{"what": "round one's defect"}]))
    code, out, _ = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert out.split()[-1] == "reloop"
    code, out, err = _on_the_spine(run, monkeypatch, "synthesize_qa", "op", knobs)
    assert code == 0, err
    code, out, err = _on_the_spine(run, monkeypatch, "read_qa_judge", "gate", knobs)
    assert code == 0, err
    assert out.split()[-1] == "reread" and "round one's defect" not in out
    assert json.loads((run / "facts.json").read_text())["review_attempts_used"] == 1


def test_an_unmet_correction_reaches_the_builders_prompt_on_the_spine(tmp_path, monkeypatch):
    """R09 on the spine: gate_judges' reason and facts carry an unmet correction and the
    overwatch's evidence into emit's rendered prompt, across processes."""
    from refactory_dsh.nn.executor import render

    run = _spine_run(tmp_path, qa_judgment("proceed"))
    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("redo", corrections=[
        {"id": "ledger-2", "met": False, "evidence": "UNMET-EVIDENCE-42"}]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch,
                                               {"review_attempts": 3, "check_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "reloop"
    facts = json.loads((run / "facts.json").read_text())
    emit = DesignMode().build().nodes["emit"].prompt_template
    assert "ledger-2: NOT met — UNMET-EVIDENCE-42" in render(emit, nn.RunContext(run, facts=facts))


@pytest.mark.parametrize("mode, node, answer_file, other", [
    (DesignMode, "qa_judge", judges.QA_JUDGE, None),
    # The overwatch writes the evidence map too (C52): its verdict is still the reply.
    (DesignMode, "overwatch", judges.OVERWATCH_VERDICT, evidence.AUDIT),
    # create's too, on design's loop: its verdict, not the evidence map.
    (CreateMode, "overwatch", judges.OVERWATCH_VERDICT, evidence.AUDIT),
])
def test_a_judge_that_answers_in_its_message_is_captured_into_its_verdict_file(
        tmp_path, monkeypatch, mode, node, answer_file, other):
    """Spine and walker parity: the spine's worker captures an answer the agent did not
    write into the node's first declared output, as the walker does -- the verdict file,
    not whichever declared file sorts first (intent-audit.json for the overwatch)."""
    import shlex

    from refactory_dsh import workers
    from refactory_dsh.model import DshModelClient
    from refactory_dsh.worker_node import execute

    verdict = (qa_judgment("proceed") if node == "qa_judge" else overwatch_judgment("pass")
               if mode is DesignMode else "Every ask has evidence.\n\nVERDICT: PASS")

    def complete(self, prompt, *, system="", workdir=None):
        if other:
            (Path(workdir) / other).write_text(json.dumps({"requirements": []}))
        return verdict

    monkeypatch.setattr(DshModelClient, "complete", complete)
    monkeypatch.setenv("REFACTORY_WORKER_BACKEND", "dsh")
    run = tmp_path / "run"
    run.mkdir()
    state = mode().state_dict()
    lowering.write_declarations(state, run)
    lowered = workers.lower_workflow(lowering.to_workflow(state), run,
                                     DshModelClient(python_bin=Path(sys.executable).parent).context(),
                                     lowering.node_declarations(state))
    spec = json.loads(Path(shlex.split(lowered.nodes[node].dispatch_command)[-1]).read_text())
    assert spec["writes"][0] == answer_file
    for name in spec["reads"]:
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text("{}")
    (run / evidence.EVIDENCE).write_text(json.dumps({"identity": {"root": str(run)}}))
    monkeypatch.setenv("DSH_WORKFLOW_NODE", json.dumps({"id": node, "type": "AgentNode"}))
    receipt = execute(spec, run)
    assert receipt["status"] == "delivered", receipt
    assert receipt["captured_final"] == answer_file
    assert (run / answer_file).read_text() == verdict


def test_reviews_and_judges_hold_the_brief_over_an_approved_design():
    """An approved design cannot narrow what the brief pins, and its "already works" or
    "no change needed" is a claim to check, not a waiver: the reviews and both judges read
    the same baseline (D6, measure10: three pinned asks were set aside by the design and
    every review deferred to it)."""
    from refactory_dsh import design
    for baseline in (design._ACCEPTANCE_BASELINE, design._JUDGE_BASELINE):
        text = " ".join(baseline.split())
        assert "the original brief and explicit user steering, then any approved design" in text
        assert "approving a design is not agreement to a narrowing inside it" in text
        assert "stand as written unless a person's explicit correction changed them" in text
        assert '"already works", "no change needed" or "handled elsewhere"' in text
        assert "Preserve non-goals the brief or the person's steering set" in text
        assert "on every runtime the brief names, not a waiver" in text
    for prompt in (design.QA_JUDGE_PROMPT, design.OVERWATCH_PROMPT):
        assert design._JUDGE_BASELINE in prompt


def test_each_judge_and_review_rule_is_said_once_and_never_contradicted(tmp_path):
    """A rule a prompt states twice can drift into two rules: the QA judge was told a
    weakened test "is a must-fix" and then that the gate never blocks on one (what
    `judges.blocks` does); the overwatch read the unavailable-tool rule twice; the health
    checker, that the check runs beside it twice."""
    from refactory_dsh.create import CreateMode

    for mode in (DesignMode, CreateMode):
        graph = mode().build()
        judge = graph.nodes["qa_judge"].prompt_template
        assert "is a must-fix unless" not in judge and "The gate does NOT block on it" in judge
        assert judges.blocks({"kind": "test", "severity": "high", "breaks": "correction"}) is False
        overwatch = graph.nodes["overwatch"].prompt_template
        assert overwatch.count("starts with `UNAVAILABLE:`") == 1, mode
        health = graph.nodes["health_checker"].prompt_template
        assert health.count("runs beside this review") == 1, mode
        assert "code_reviewer.md category" not in judge


def test_a_create_runs_reviewers_are_not_told_how_to_inspect_drawings(tmp_path):
    """A create run delivers a package of modes: its reviewers get the package's review
    instructions, not the artifact ones about rendering SVG and exchange-format geometry;
    design's artifact runs keep those."""
    from refactory_dsh.authoring_evidence import (ARTIFACT_REVIEW_INSTRUCTIONS,
                                                  PACKAGE_REVIEW_INSTRUCTIONS)

    assert "SVG/XML" in ARTIFACT_REVIEW_INSTRUCTIONS
    assert "SVG/XML" not in PACKAGE_REVIEW_INSTRUCTIONS
    assert len(PACKAGE_REVIEW_INSTRUCTIONS) < len(ARTIFACT_REVIEW_INSTRUCTIONS) // 2


def test_a_repository_change_is_not_told_how_to_check_drawings_or_units(tmp_path):
    """Rendered inspection, exchange formats and sign/unit parsing are an artifact's
    concerns: design's prompts carry them for an artifact and leave them out of a
    repository change, whose reviewers get the code-change instructions instead."""
    from refactory_dsh.nn import RunContext
    from refactory_dsh.nn.executor import render

    graph = DesignMode().build()
    checks = {"design_doc": "For visual output", "synthesize_strategy": "For exchange formats",
              "code_reviewer": "count/role binding", "qa_director": "sign/unit encodings"}
    for kind, shown in (("artifact", True), ("repository_change", False)):
        ctx = RunContext(tmp_path, facts={"deliverable_kind": kind})
        for node, words in checks.items():
            prompt = render(graph.nodes[node].prompt_template, ctx)
            assert (words in prompt) is shown, (kind, node)


# ── a judge re-runs before it dismisses (C52 follow-up, 2026-11-30) ─────────────────
CORE = "BLOCKING: tool.py:2: crashes on an empty list"
CORE_REVIEW = f"# Code review\n\n{CORE}\n\nThe rest matches the design.\n"


def _core_ctx(tmp_path: Path, qa: str, overwatch: str = "") -> nn.RunContext:
    ctx = _gate_ctx(tmp_path, qa)
    ctx.write_text("reviews/code-review.md", CORE_REVIEW)
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch or overwatch_judgment("pass"))
    return ctx


DISMISSAL = {"source": "code_reviewer", "finding": CORE, "why": "the list is never empty"}
RERUN = "python -c 'import tool; tool.run([])' -> exit 0, prints built"


@pytest.mark.parametrize("judgment, unproven", [
    # Dismissed on reading alone: not proven.
    (qa_judgment("proceed", dismissed=[DISMISSAL]), [CORE]),
    # Demoted to a follow-up with no re-run: not proven either.
    (qa_judgment("proceed", follow_ups=["tool.py:2: crashes on an empty list (minor)"]), [CORE]),
    # Re-run and recorded: it stands.
    (qa_judgment("proceed", dismissed=[{**DISMISSAL, "rerun": RERUN}]), []),
    (qa_judgment("proceed", follow_ups=["tool.py:2 crashes on an empty list"],
                 dismissed=[{**DISMISSAL, "rerun": RERUN, "demoted_to": "follow-up"}]), []),
    # Kept as must-fix: nothing to prove.
    (qa_judgment("redo", must_fix=[{"where": "tool.py:2", "what": "crashes on an empty list"}]), []),
    # Never mentioned: not a dismissal this rule can see (the reviews stay in the synthesis).
    (qa_judgment("proceed"), []),
    # Only a quoted format, marked so.
    (qa_judgment("proceed", dismissed=[{**DISMISSAL, "not_a_finding": True}]), []),
])
def test_a_core_finding_is_dismissed_only_with_a_re_run(judgment, unproven):
    parsed = judges.parse(judgment, judges.QA_VERDICTS)
    assert judges.unproven(parsed, [CORE, "BLOCKING: other.py:1: something else entirely"]) == unproven


def test_a_dismissal_without_a_re_run_is_asked_again_then_sent_back(tmp_path, monkeypatch):
    """The judge's read gate asks it again, judge only, naming the finding; still without
    a re-run, the finding does not stand: gate_judges sends it to the builder as must-fix."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _core_ctx(tmp_path, qa_judgment("proceed", dismissed=[DISMISSAL]))
    first = design_ops.read_qa_judge(ctx)
    assert first == "reread" and "without a re-run" in first.reason
    assert "tool.py:2: crashes on an empty list" in ctx.facts["qa_judge_reread"]
    assert design_ops.read_qa_judge(ctx) == "proceed"
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "crashes on an empty list" in verdict.reason
    assert "without re-running a check" in verdict.reason


@pytest.mark.parametrize("judge", ["qa", "overwatch"])
def test_a_dismissal_with_its_re_run_stands_for_either_judge(tmp_path, monkeypatch, judge):
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    proven = [{**DISMISSAL, "rerun": RERUN}]
    qa = qa_judgment("proceed", dismissed=proven if judge == "qa" else [])
    ow = json.dumps({"verdict": "pass", "corrections": [], "dismissed": proven if judge == "overwatch" else []})
    ctx = _core_ctx(tmp_path, qa, ow)
    gate = design_ops.read_qa_judge if judge == "qa" else design_ops.read_overwatch
    assert gate(ctx) == "proceed"
    assert design_ops.gate_judges(ctx) == "proceed"
    # The same dismissal without its re-run, from the overwatch alone, does not stand.
    if judge == "overwatch":
        ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps(
            {"verdict": "pass", "corrections": [], "dismissed": [DISMISSAL]}))
        ctx.facts["overwatch_rereads"] = 1
        assert design_ops.gate_judges(ctx) == "reloop"


def test_both_judges_are_told_to_re_run_before_they_dismiss():
    from refactory_dsh import build_loop, design
    for prompt in (design.QA_JUDGE_PROMPT, design.OVERWATCH_PROMPT):
        assert build_loop.DISMISS_RULE in prompt
        assert '"rerun": "<the command you re-ran and what it showed>"' in prompt
