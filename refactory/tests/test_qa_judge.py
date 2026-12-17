"""Design mode's judge: one judge decides from the reviews (C62).

The judge writes a JSON verdict to ``overwatch-verdict.json`` (`refactory_dsh.judges`);
one gate (`design_ops.gate_judges`) reads it; nothing in design mode reads a decision out
of a review's prose. The check is decided first and stays binding. The cases are the runs
that failed on the parser and the audit: b37b and measure4-dm149, whose reviewers quoted
the blocking marker's format and were sent back for it, and b39b, whose correction audit
refused a change the overwatch had passed. Everything here runs through the real design
graph on the walker, with a scripted model, except the last tests, which run a gate the
way the spine does: as its own process, through ``refactory_dsh.run``.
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
                           PITFALLS_ANSWER, RESEARCH_ANSWER,
                           FakeModel, Scripted, git, git_repo, overwatch_judgment, qa_judgment,
                           render)

NAME = "judged_tool"
EMIT_MARK = "Write the artifact `"

#: Passing reviews, in the order the review fork asks for them, then the verifier's.
CODE, QA = "code review: matches the design", "qa: ok"


#: A design run plans its delivery by asking gh for its login, so it asks the fake (dm-271).
pytestmark = pytest.mark.usefixtures("fake_gh")


def _round(emission: str, *, reviews: tuple[str, str] = (CODE, QA),
           judge: str | list[str] | None = None,
           overwatch: str | list[str] | None = None, **_kw: str) -> list[str]:
    """One attempt's answers: the emission, the reviews beside the check, then the
    judge (one judge). A ``judge`` without ``overwatch`` is a QA-style verdict the
    FakeModel shim merges into the overwatch's; both together are merged too."""
    def answers(value: str | list[str] | None) -> list[str]:
        return [] if value is None else [value] if isinstance(value, str) else list(value)

    return [emission, *reviews, *answers(judge), *answers(overwatch)]


def _answers(*rounds: list[str]) -> list[str]:
    head = [RESEARCH_ANSWER, "one plan",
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
QUOTING_CODE = (
    "# Code review\n\n"
    "## 11. BLOCKING: <path>: format preserved in all prompts\n\n"
    "**Check:** every reviewer prompt still contains the format.\n\n**Result:** PASS\n\n"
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
    ow = json.dumps({"verdict": "pass", "must_fix": [], "follow_ups": [], "corrections": [],
                     "dismissed": [
                         {"finding_id": "R1", "source": "code_reviewer",
                          "finding": "## 11. BLOCKING: <path>: ...",
                          "why": "a heading naming the format, not a finding",
                          "not_a_finding": True, "rerun": "checked: the heading is a format example"},
                         {"finding_id": "R2", "source": "code_reviewer",
                          "finding": "→ 1 finding",
                          "why": "prose quoting the marker form",
                          "not_a_finding": True, "rerun": "checked: a tally, not a finding"},
                         {"finding_id": "Q1", "source": "qa_director",
                          "finding": "BLOCKING: does NOT contain MARKER_RULE",
                          "why": "prose quoting the marker form",
                          "not_a_finding": True, "rerun": "checked: quoting the rule, not a finding"}]})
    model = FakeModel(_answers(_round(_tool("built"),
                                      reviews=(QUOTING_CODE, QUOTING_QA),
                                      verifier=QUOTING_VERIFIER, overwatch=ow)))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, EMIT_MARK)) == 1
    assert not result.facts.get("review_attempts_used")
    gate = (run / "reviews/qa-gate.txt").read_text()
    assert gate.startswith("proceed: the judge"), gate
    assert "dismissed [code_reviewer] R1" in gate
    assert "judge:" in gate, "dismissed line must attribute the reason to the judge"
    # The same text through the parser the QA gate used: core findings, so a reloop.
    for text in (QUOTING_CODE, QUOTING_QA):
        core, _ = create_ops.split_core(create_ops.blocking_findings(text))
        assert core, text


def test_a_judge_redo_sends_its_must_fix_to_the_builder_once(tmp_path):
    """The judge's redo goes back to emit with its must-fix item as the feedback, and
    spends one review attempt; the next attempt passes."""
    repo = git_repo(tmp_path / "repo")
    must_fix = {"source": "code_reviewer", "where": "tool.py:1", "what": "prints the wrong word",
                "why": "the brief asks for built"}
    model = FakeModel(_answers(
        _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[must_fix],
                                                           follow_ups=["add a --quiet flag"])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    emits = _builds(model)
    assert len(emits) == 2, "exactly one reloop"
    assert len(_prompts(model, OVERWATCH_JUDGE_MARK)) == 2
    second = model.prompts[emits[1]]
    assert "[code_reviewer] tool.py:1: prints the wrong word (why: the brief asks for built)" in second
    # One exact item: a fix round (C51), which carries only what holds the change back;
    # the follow-ups go to the pull request.
    from refactory_dsh import fix_tier
    assert fix_tier.FIX_MARK in second and "add a --quiet flag" not in second
    assert result.facts["review_attempts_used"] == 1
    assert (run / "reviews/qa-gate.txt").read_text().startswith("proceed:")


def test_the_judge_sends_the_change_back_with_its_items(tmp_path):
    """C62: the one judge's redo goes back to the builder with its must-fix items,
    spending one review attempt; the next round passes and the run delivers."""
    repo = git_repo(tmp_path / "repo")
    items = [{"source": "code_reviewer", "where": "tool.py:1", "what": "prints the wrong word",
              "why": "the brief asks for built"},
             {"source": "overwatch", "where": "tool.py:1", "what": "no command shows built printed",
              "why": "the brief's only ask", "kind": "ask"}]
    model = FakeModel(_answers(
        _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=items)),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    emits = _prompts(model, EMIT_MARK)
    judge_asked = _prompts(model, OVERWATCH_JUDGE_MARK)
    assert len(emits) == 2 and len(judge_asked) == 2
    assert emits[0] < judge_asked[0] < emits[1]
    second = model.prompts[emits[1]]
    assert "prints the wrong word" in second and "no command shows built printed" in second
    assert result.facts["review_attempts_used"] == 1
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed:")


@pytest.mark.parametrize("verdict_text, routed", [
    (overwatch_judgment("pass"), "proceed"),
    (overwatch_judgment("redo", must_fix=[{"what": "crashes", "severity": "high"}]), "reloop"),
])
def test_the_judge_decides_the_change(tmp_path, monkeypatch, verdict_text, routed):
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _gate_ctx(tmp_path, verdict_text)
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == routed
    assert ctx.facts.get("review_attempts_used", 0) == (1 if routed == "reloop" else 0)


def test_the_judge_sees_what_sent_the_attempt_back(tmp_path):
    """The judge gets `review_feedback`, what sent this attempt back, as the reviewers
    beside the check do. By the time it runs, `validation` holds only this round's
    check and QA results, so a judge given that could not tell whether the attempt fixed
    what an earlier round named."""
    repo = git_repo(tmp_path / "repo")
    must_fix = {"source": "code_reviewer", "where": "tool.py:1", "what": "prints the wrong word",
                "why": "the brief asks for built"}
    model = FakeModel(_answers(
        _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[must_fix])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    first, second = (model.prompts[index] for index in _prompts(model, OVERWATCH_JUDGE_MARK))
    sent_back = "[code_reviewer] tool.py:1: prints the wrong word (why: the brief asks for built)"
    assert sent_back not in first
    assert f"## What sent this attempt back\n{result.facts['review_feedback']}" in second
    assert sent_back in second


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
    judged = _prompts(model, OVERWATCH_JUDGE_MARK)
    assert len(emits) == 2
    assert len(judged) == 1 and judged[0] > emits[1], "the judge ran only on the passing attempt"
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
    [asked] = [model.prompts[i] for i in _prompts(model, OVERWATCH_JUDGE_MARK)]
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
         "why": "the brief's only ask has no evidence", "kind": "ask"}])
    model = FakeModel(_answers(_round(_tool("built"), overwatch=redo),
                               _round(_tool("built!"), overwatch=redo)))
    result = _design(tmp_path / "run", model, repo, review_attempts=2, fix_rounds=10)

    assert result.exit_ok, result.error
    fact = result.facts["draft_delivery"]
    assert "no progress" in fact["reason"]
    [item] = fact["unresolved"]
    assert "tool.py:1: no test shows built is printed" in item["text"]
    assert (item["source"], item["rounds"]) == ("judge", [1, 2])
    emits = _builds(model)
    assert len(emits) == 2
    assert "tool.py:1: no test shows built is printed" in model.prompts[emits[1]]


def test_a_judge_whose_verdict_cannot_be_read_is_asked_again_with_no_builder_round(tmp_path):
    """D3: the judge's unreadable verdict is read again once: the judge is
    asked again with the reason in its prompt, and no builder round or review attempt is
    spent. The readable second answer decides the run."""
    repo = git_repo(tmp_path / "repo")
    model = FakeModel(_answers(_round(
        _tool("built"),
        overwatch=[Scripted("PASS, everything holds"), overwatch_judgment("pass")])))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, EMIT_MARK)) == 1
    assert not result.facts.get("review_attempts_used")
    ow_first, ow_second = [model.prompts[i] for i in _prompts(model, OVERWATCH_JUDGE_MARK)]
    assert "Your last verdict could not be read" not in ow_first
    assert "overwatch-verdict.json holds no JSON object" in ow_second
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_each_round_gets_its_own_reread(tmp_path):
    """The reread count is per round: round 1 spends its reread, and round 2,
    after the judge sends the change back, gets its own."""
    repo = git_repo(tmp_path / "repo")
    redo = overwatch_judgment("redo", must_fix=[{"what": "prints the wrong word", "severity": "high"}])
    model = FakeModel(_answers(
        _round(_tool("bilt"),
               overwatch=[Scripted("unreadable"), redo]),
        _round(_tool("built"),
               overwatch=[Scripted("unreadable"), overwatch_judgment("pass")])))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, EMIT_MARK)) == 2 and result.facts["review_attempts_used"] == 1
    assert len(_prompts(model, OVERWATCH_JUDGE_MARK)) == 4
    assert "could not be read" not in (run / "reviews/follow-ups.md").read_text()
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_a_verdict_still_unreadable_goes_on_with_a_note_the_pull_request_carries(tmp_path):
    """D3, R11: the judge's verdict unreadable again is not asked a third time. The
    gate delivers as a draft (not fully checked); the pull request does not say the
    audit passed."""
    repo = git_repo(tmp_path / "repo")
    model = FakeModel(_answers(_round(
        _tool("built"),
        overwatch=[Scripted("VERDICT: PASS (in prose)"), Scripted("VERDICT: PASS")])))
    run = tmp_path / "run"
    result = _design(run, model, repo)

    assert result.exit_ok, result.error
    assert len(_prompts(model, OVERWATCH_JUDGE_MARK)) == 2
    assert not result.facts.get("review_attempts_used")
    draft = result.facts.get("draft_delivery")
    assert isinstance(draft, dict) and "could not be read" in draft.get("reason", "")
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
    assert [str(design_ops.read_overwatch(ctx)) for _ in verdicts] == verdicts
    assert ctx.facts.get("overwatch_rereads", 0) == allowed
    assert not ctx.facts.get("review_attempts_used")


# ── the judge's place in the graph (C62) ──────────────────────────────────────
@pytest.mark.parametrize("mode", [DesignMode, CreateMode, EditMode])
def test_the_one_judge_runs_after_the_correction_audit(mode):
    """After the synthesis and the correction audit, the one judge (overwatch) starts;
    its read gate rereads it once; one gate decides, back to the builder (through
    pick_corrections) or on to the report."""
    graph = mode().build()
    assert graph.nodes["synthesize_qa"].call == "refactory_dsh.design_ops:synthesize_qa"
    assert "rerun_probes" not in graph.nodes
    assert [e.target for e in graph.out_edges("synthesize_qa")] == ["audit_corrections"]
    assert [e.target for e in graph.out_edges("audit_corrections")] == ["overwatch"]
    assert graph.nodes["read_overwatch"].evaluator == "refactory_dsh.design_ops:read_overwatch"
    assert {(e.target, e.condition) for e in graph.out_edges("read_overwatch")} == {
        ("overwatch", "reread"), ("gate_judges", "proceed")}
    assert "overwatch_rereads" in graph.nodes["read_overwatch"].produces
    assert "judge_rereads" in graph.nodes["read_overwatch"].knobs
    assert graph.nodes["gate_judges"].evaluator == "refactory_dsh.design_ops:gate_judges"
    assert {(e.target, e.condition) for e in graph.out_edges("gate_judges")} == {
        ("pick_corrections", "reloop"), ("report", "proceed")}
    for gone in ("qa_judge", "read_qa_judge", "fork_judges", "join_judges",
                 "early_asks_check", "verifier", "rerun_probes", "gate_probes",
                 "repair_probes", "gate_qa", "gate_overwatch", "qa_director_rerun"):
        assert gone not in graph.nodes
    knob = mode.declare()["judge_rereads"]
    assert (knob.default, knob.frozen) == (1, True)
    assert evidence.AUDIT in graph.nodes["overwatch"].writes
    assert "Write intent-audit.json as" in graph.nodes["overwatch"].prompt_template
    assert '"correction_sites"' in graph.nodes["code_reviewer"].prompt_template
    assert "reviews/code-review.md" in graph.nodes["audit_corrections"].reads
    assert evidence.CORRECTION_SITES in graph.nodes["audit_corrections"].writes
    assert "correction-audit.json" in graph.nodes["audit_corrections"].writes
    assert {"design.md", evidence.EVIDENCE} <= set(graph.nodes["overwatch"].reads)
    assert "reviews/verification.md" not in graph.nodes["overwatch"].reads
    assert "correction-audit.json" not in graph.nodes["overwatch"].reads
    assert "{{correction_audit}}" in graph.nodes["overwatch"].prompt_template
    assert evidence.AUDIT not in graph.nodes["overwatch"].reads


def test_the_judge_answers_in_its_verdict_not_in_review_markers():
    """R17: the judge does not inherit the review context that says to write `UNAVAILABLE:`
    into a report or to resolve errors in its own report; it is told that a missing
    dependency is a must-fix item in its JSON."""
    from refactory_dsh.authoring_evidence import FULL_REVIEW_CONTEXT

    assert "write `UNAVAILABLE:`" in FULL_REVIEW_CONTEXT
    graph = DesignMode().build()
    prompt = graph.nodes["overwatch"].prompt_template
    assert "write `UNAVAILABLE:`" not in prompt
    assert "in your own report" not in prompt
    assert "BLOCKING" not in prompt and "VERDICT:" not in prompt
    assert "must_fix item whose `what` starts with `UNAVAILABLE:`" in prompt
    assert '"severity": "critical" | "high" | "medium" | "low"' in prompt
    assert "{{runtime_evidence}}" in prompt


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


def test_the_synthesis_carries_every_review_unread(tmp_path):
    """R05: each review goes to the QA judge exactly as written, with nothing a parser read
    out of it."""
    ctx = nn.RunContext(tmp_path, facts={"check": "python tool.py", "validation": "(the check passed)"})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, f"{name}: BLOCKING: tool.py: quoted\nmore prose\n")
    ctx.write_text("design.md", "# T\n\n## Changes\n\n- tool.py\n\n## Docs\n\n- none\n")
    body = design_ops.synthesize_qa(ctx)["qa"]
    for name, who in design_ops.DESIGN_QA_REVIEWS:
        assert f"## {name} (the {who})\n\n{name}: BLOCKING: tool.py: quoted\nmore prose\n\n" in body
    assert "verification" not in body
    assert "## The design's Changes\n\n- tool.py\n" in body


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
    assert produced["overwatch_rereads"] == 0
    assert produced["correction_audit"] == "(the correction audit has not run this round)"


def _gate_ctx(tmp_path: Path, judgment: str, **facts) -> nn.RunContext:
    """A run directory with this attempt's reviews and the judge's verdict file (C62)."""
    ctx = nn.RunContext(tmp_path, facts=facts)
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    return ctx


UNAVAILABLE_ITEM = {"what": "UNAVAILABLE: no browser to render the page; install chromium"}


@pytest.mark.parametrize("gate, text", [
    (gate, text)
    for gate in ("read_overwatch", "gate_judges")
    for text in (
        overwatch_judgment("redo", must_fix=[UNAVAILABLE_ITEM]),
        "UNAVAILABLE: no browser to render the page; install chromium",
        "I could not judge.\nUNAVAILABLE: no browser to render the page; install chromium\n")
])
def test_a_judge_that_needs_an_unavailable_tool_stops_the_run(tmp_path, gate, text):
    """R17: a judge says a dependency is missing in a must-fix item, or its file holds no
    verdict but an `UNAVAILABLE:` line, as create's overwatch report would, and the run
    stops for a person instead of sending the builder a defect it cannot fix, or reading
    the judge again."""
    ctx = _gate_ctx(tmp_path, text)
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: no browser"):
        getattr(design_ops, gate)(ctx)
    assert not ctx.facts.get("review_attempts_used") and not ctx.facts.get("overwatch_rereads")


@pytest.mark.parametrize("gate, verdict", [
    ("read_overwatch", overwatch_judgment("pass")),
    ("gate_judges", overwatch_judgment("pass")),
])
def test_an_unavailable_line_beside_a_readable_verdict_decides_nothing(tmp_path, gate, verdict):
    """A readable verdict decides: prose beside it that starts `UNAVAILABLE:` is not a stop.
    A judge that needs a tool says so in a must-fix item, which its gate stops on."""
    ctx = _gate_ctx(tmp_path, "UNAVAILABLE: none, all tools present\n" + verdict)
    assert getattr(design_ops, gate)(ctx) == "proceed"


def test_a_review_that_says_a_tool_is_unavailable_stops_the_run(tmp_path):
    """R14: as before, a review line starting `UNAVAILABLE:` stops the run."""
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass"))
    ctx.write_text("reviews/qa.md", "ran what I could\nUNAVAILABLE: no display; run under xvfb\n")
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: no display"):
        design_ops.gate_judges(ctx)


def test_a_review_that_left_nothing_sends_the_change_back_whatever_the_judge_says(tmp_path):
    """An absent review is not a passed one: that stays structural, as it was."""
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass"))
    ctx.write_text("reviews/qa.md", "")
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "a review did not run: reviews/qa.md" in verdict.reason
    assert ctx.facts["review_attempts_used"] == 1


@pytest.mark.parametrize("text", [
    overwatch_judgment("pass"),
])
def test_a_stale_sign_off_sends_the_change_back_whatever_the_judge_says(tmp_path, text):
    """R13, R18: a review or judge whose sign-off is not current for this attempt --
    here, runtime evidence the run recorded but cannot find -- sends the change back even
    when the judge passes."""
    ctx = _gate_ctx(tmp_path, text, runtime_evidence="recorded")
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "authoritative runtime evidence is missing" in verdict.reason
    assert ctx.facts["review_attempts_used"] == 1


MINOR = {"source": "code_reviewer", "where": "tool.py:3", "what": "no --quiet flag",
         "why": "nice to have", "severity": "low", "breaks": "none"}


@pytest.mark.parametrize("item, back", [
    (MINOR, True),
    ({**MINOR, "severity": "medium"}, True),
    ({**MINOR, "severity": "high"}, True),
    ({**MINOR, "severity": "critical"}, True),
    ({**MINOR, "severity": "medium", "breaks": "ask"}, True),
    ({**MINOR, "severity": "low", "breaks": "correction"}, True),
    ({**MINOR, "severity": "low", "breaks": "health"}, True),
    ({**MINOR, "severity": "low", "breaks": "regression"}, True),
    ({key: value for key, value in MINOR.items() if key != "severity"}, True),
])
def test_only_what_holds_the_change_back_sends_it_back(tmp_path, item, back):
    """A defect blocks at any severity — a reproduced failure is never a follow-up."""
    ctx = _gate_ctx(tmp_path, overwatch_judgment("redo", must_fix=[item]))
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
    # An unbuilt ask, a failing check, and any product defect send it back.
    ({**MINOR, "kind": "ask", "severity": "low"}, True),
    ({**MINOR, "kind": "check", "severity": "low"}, True),
    ({**MINOR, "kind": "defect", "severity": "high"}, True),
    ({**MINOR, "kind": "defect", "severity": "critical"}, True),
    # A defect blocks at any severity; a kind the judge misspells is a defect.
    ({**MINOR, "kind": "defect", "severity": "medium"}, True),
    ({**MINOR, "kind": "refactor", "severity": "high"}, True),
])
def test_a_must_fix_the_judge_labels_a_test_docs_or_style_nit_is_a_follow_up(
        tmp_path, monkeypatch, item, back):
    """The send-back bar by `kind`: an unbuilt ask, a failing check, or any product defect
    goes back. What the judge itself labels test, docs or style is a follow-up the pull
    request lists, not a build round."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _gate_ctx(tmp_path, overwatch_judgment("redo", must_fix=[item]))
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == ("reloop" if back else "proceed")
    if not back:
        assert item["what"] in (tmp_path / "reviews/follow-ups.md").read_text()


def test_the_judge_prompts_state_the_bar_and_ask_for_each_items_kind():
    """The judge is told what sends a change back, what is always a follow-up, and to
    label every must-fix item with its kind. The prompt distinguishes weakened tests
    (block) from missing tests (follow-up)."""
    from refactory_dsh import design
    prompt = design.OVERWATCH_PROMPT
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


def test_the_judge_gets_the_dismissed_shape():
    """The judge gets the dismissed shape and writes `dismissed`."""
    from refactory_dsh import build_loop, design
    prompt = design.OVERWATCH_PROMPT
    assert build_loop.DISMISSED_SHAPE in prompt


def test_a_weakened_test_does_not_cost_a_build_round(tmp_path):
    """A weakened test with breaks='correction' is reported, not sent back.

    It reaches the pull request as a follow-up, so the build does not pay a round for
    a finding that may well be the edit the brief required."""
    repo = git_repo(tmp_path / "repo")
    model = FakeModel(_answers(
        _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[TAUTOLOGY])),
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
        _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[unbuilt])),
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
        _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[crash])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass"))))
    result = _design(tmp_path / "run", model, repo)
    assert result.exit_ok, result.error
    emits = _builds(model)
    assert len(emits) == 2 and "crashes on empty input" in model.prompts[emits[1]]


def test_the_tautology_does_not_block_on_the_spine_either(tmp_path, monkeypatch):
    """gate_judges runs as its own process on the spine, and agrees with the walker.

    A weakened test proceeds whatever it breaks, on both runtimes; a check item below
    still sends the build back, so the bar itself is intact."""
    run = _spine_run(tmp_path, overwatch_judgment("redo", must_fix=[TAUTOLOGY]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "proceed"

    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("redo", must_fix=[
        {**TAUTOLOGY, "breaks": "none"}]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "proceed"

    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("redo", must_fix=[
        {**TAUTOLOGY, "kind": "check", "what": "the check fails"}]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "reloop" and "the check fails" in out


def test_a_pass_lists_the_must_fix_items_it_left(tmp_path):
    """R15: a pass with a non-blocking must-fix (kind=test) lists it as a follow-up.
    A defect blocks at any severity, so only test/docs/style items can be listed."""
    item = {**MINOR, "severity": "high", "kind": "test"}
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", must_fix=[item]))
    assert design_ops.gate_judges(ctx) == "proceed"
    assert ("[code_reviewer] tool.py:3: no --quiet flag (why: nice to have) (test, high) "
            "(the judge passed with this listed as must-fix)"
            in (tmp_path / "reviews/follow-ups.md").read_text())


def test_an_overwatch_pass_with_an_unmet_correction_goes_back_naming_it(tmp_path):
    """D4: a correction the overwatch finds not met does not ship, whatever its verdict:
    the change goes back with the correction and the overwatch's evidence, and spends a
    review attempt."""
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=[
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
    ctx = _gate_ctx(tmp_path, overwatch_judgment("redo", corrections=corrections))
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and shown in verdict.reason
    assert shown in ctx.facts["validation"]


def test_a_minor_overwatch_redo_goes_on_but_an_unmet_correction_still_goes_back(tmp_path):
    """A redo with only test/docs/style items goes on; a defect blocks at any severity.
    An unmet correction always sends the change back."""
    nit = {**MINOR, "kind": "test"}
    ctx = _gate_ctx(tmp_path, overwatch_judgment("redo", must_fix=[nit]))
    assert design_ops.gate_judges(ctx) == "proceed"
    assert "no --quiet flag" in (tmp_path / "reviews/follow-ups.md").read_text()
    ctx = _gate_ctx(tmp_path, overwatch_judgment("redo", must_fix=[nit], corrections=[
        {"id": "ledger-2", "met": False, "evidence": "e"}]))
    assert design_ops.gate_judges(ctx) == "reloop"


def test_a_pass_lists_what_it_did_not_judge_as_follow_ups(tmp_path, monkeypatch):
    """R10, R16: a pass with unjudged corrections proceeds — the builder cannot fix
    the judge's omission. The unjudged corrections appear as follow-ups."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _gate_ctx(tmp_path, overwatch_judgment(
        "pass", must_fix=[{**MINOR, "severity": "high", "kind": "test"}],
        corrections=[{"id": "ledger-2", "met": None, "evidence": "could not run it"}]))
    ctx.write_json(evidence.EVIDENCE, {"requirements": [
        {"id": "ledger-2", "kind": "correction", "text": "a"},
        {"id": "ledger-3", "kind": "constraint", "text": "b"}]})
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == "proceed"
    from refactory_dsh.create_ops import follow_ups
    items = follow_ups(ctx)
    assert any("ledger-2" in item and "could not judge it" in item for item in items)
    assert any("ledger-3" in item and "did not judge it" in item for item in items)


def test_a_verdict_among_prose_is_read(tmp_path):
    """D9: the overwatch's one JSON object, fenced among prose, decides the gate."""
    ctx = _gate_ctx(tmp_path, "Here is my verdict:\n```json\n" + overwatch_judgment("pass")
                         + "\n```\nAll asks have evidence.")
    assert design_ops.gate_judges(ctx) == "proceed"
    assert (tmp_path / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_an_unreadable_overwatch_verdict_is_read_again_then_goes_on_with_a_note(tmp_path):
    """Sending the builder back cannot repair a judge's file: it is read again once, and
    then the change goes on as a draft (the verdict could not be read)."""
    ctx = _gate_ctx(tmp_path, "VERDICT: FAIL\nthe ask has no evidence")
    first = design_ops.read_overwatch(ctx)
    assert first == "reread" and "holds no JSON object" in first.reason
    assert ctx.facts["overwatch_rereads"] == 1
    assert "overwatch-verdict.json holds no JSON object" in ctx.facts["overwatch_reread"]
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert design_ops.gate_judges(ctx) == "proceed"
    draft = ctx.facts.get("draft_delivery")
    assert isinstance(draft, dict) and "could not be read" in draft.get("reason", "")
    assert not ctx.facts.get("review_attempts_used")


def test_the_audit_writes_its_file_every_round_even_with_nothing_to_measure(tmp_path):
    """A round with nothing to audit still writes this round's audit, for the overwatch."""
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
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
    (run / judges.OVERWATCH_VERDICT).write_text(judgment)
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
    """The spine runs gate_judges as a process reading overwatch-verdict.json: the verdict
    is the last line it prints, the must-fix item the reason before it, and the facts it
    set are written back for the next node."""
    knobs = {"review_attempts": 3, "check_attempts": 3}
    must_fix = {"source": "qa_director", "where": "tool.py:2", "what": "crashes on empty input",
                "why": "the brief asks for any input"}
    run = _spine_run(tmp_path, overwatch_judgment("redo", must_fix=[must_fix]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines[-1] == "reloop"
    assert "tool.py:2: crashes on empty input" in out
    facts = json.loads((run / "facts.json").read_text())
    assert facts["review_attempts_used"] == 1
    assert "crashes on empty input" in facts["qa_gate"]

    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("pass", follow_ups=["a docs line"]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    assert "a docs line" in (run / "reviews/follow-ups.md").read_text()


def test_gate_judges_on_the_spine_stops_at_the_review_limit(tmp_path, monkeypatch):
    run = _spine_run(tmp_path, overwatch_judgment("redo", must_fix=[{"what": "still broken"}]))
    code, _, err = _gate_judges_on_the_spine(run, monkeypatch, {"review_attempts": 1, "check_attempts": 3})
    assert code == 3, err
    assert FAILURE_MARKER in err and "review reloop limit reached after 1" in err


def test_a_judge_that_left_no_file_is_read_again_then_decided_without_on_the_spine(
        tmp_path, monkeypatch):
    """The judge left no file: its read gate asks it again once, with no builder round,
    then proceeds to gate_judges, which goes on with the note."""
    run = _spine_run(tmp_path, "")
    (run / judges.OVERWATCH_VERDICT).unlink()
    knobs = {"review_attempts": 3, "judge_rereads": 1}
    code, out, err = _on_the_spine(run, monkeypatch, "read_overwatch", "gate", knobs)
    assert code == 0, err
    assert out.split()[-1] == "reread" and "overwatch-verdict.json was not written" in out
    facts = json.loads((run / "facts.json").read_text())
    assert facts["overwatch_rereads"] == 1 and not facts.get("review_attempts_used")
    assert "overwatch-verdict.json was not written" in facts["overwatch_reread"]
    code, out, err = _on_the_spine(run, monkeypatch, "read_overwatch", "gate", knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    assert "overwatch-verdict.json" in (run / "reviews/overwatch-gate.txt").read_text()


def test_the_qa_tail_runs_node_by_node_on_the_spine(tmp_path, monkeypatch):
    """synthesize_qa, audit_corrections, read_overwatch and gate_judges, each its own
    process with the lowered graph's declarations: every fact and file they set is
    declared, and gate_judges routes on the verdict."""
    knobs = {"review_attempts": 3, "check_attempts": 3}
    run = _spine_run(tmp_path, overwatch_judgment("pass"))
    (run / "design.md").write_text("# T\n\n## Changes\n\n- tool.py\n")
    (run / "check-record.json").write_text(json.dumps({"status": "pass"}))
    code, out, err = _on_the_spine(run, monkeypatch, "synthesize_qa", "op", knobs)
    assert code == 0, err
    assert not (run / judges.OVERWATCH_VERDICT).exists()
    assert json.loads((run / "facts.json").read_text())["correction_audit"] == (
        "(the correction audit has not run this round)")
    code, out, err = _on_the_spine(run, monkeypatch, "audit_corrections", "op", knobs)
    assert code == 0, err
    (run / judges.OVERWATCH_VERDICT).write_text(json.dumps({
        "verdict": "redo", "follow_ups": [], "corrections": [],
        "must_fix": [{"finding_id": "R1", "source": "overwatch", "where": "tool.py:1",
                      "what": "no evidence for the ask"}],
        "dismissed": [{"finding_id": "Q1", "source": "qa_director",
                       "finding": "quoted in prose", "why": "not an issue",
                       "not_a_finding": True,
                       "rerun": "checked: not a real finding"}]}))
    code, out, err = _on_the_spine(run, monkeypatch, "read_overwatch", "gate", knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    assert "## The design's Changes\n\n- tool.py" in (run / "reviews/qa-synthesized.md").read_text()
    assert json.loads((run / "correction-audit.json").read_text()) == []
    facts = json.loads((run / "facts.json").read_text())
    assert facts["qa_missing"] == 0 and facts["correction_audit"].startswith("No correction")

    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "reloop" and "no evidence for the ask" in out
    assert json.loads((run / "facts.json").read_text())["review_attempts_used"] == 1

    (run / judges.OVERWATCH_VERDICT).write_text(json.dumps({
        "verdict": "pass", "must_fix": [], "follow_ups": [], "corrections": [],
        "dismissed": [{"finding_id": "R1", "source": "code_reviewer",
                       "finding": "quoted in prose", "why": "not an issue",
                       "not_a_finding": True,
                       "rerun": "checked: not a real finding"},
                      {"finding_id": "Q1", "source": "qa_director",
                       "finding": "quoted in prose", "why": "not an issue",
                       "not_a_finding": True,
                       "rerun": "checked: not a real finding"}]}))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert code == 0, err
    assert out.split()[-1] == "proceed"
    assert (run / "reviews/overwatch-gate.txt").read_text().startswith("proceed: overwatch passed")


def test_a_skipped_judge_never_reads_an_earlier_rounds_verdict_on_the_spine(tmp_path, monkeypatch):
    """The judge is skipped on round 2: its read gate does not read round 1's redo
    again. The round's start set it aside, so the judge is asked again instead, with no
    builder round."""
    knobs = {"review_attempts": 3, "check_attempts": 3}
    run = _spine_run(tmp_path, overwatch_judgment("redo", must_fix=[{"what": "round one's defect"}]))
    code, out, _ = _gate_judges_on_the_spine(run, monkeypatch, knobs)
    assert out.split()[-1] == "reloop"
    code, out, err = _on_the_spine(run, monkeypatch, "synthesize_qa", "op", knobs)
    assert code == 0, err
    code, out, err = _on_the_spine(run, monkeypatch, "read_overwatch", "gate", knobs)
    assert code == 0, err
    assert out.split()[-1] == "reread" and "round one's defect" not in out
    assert json.loads((run / "facts.json").read_text())["review_attempts_used"] == 1


def test_an_unmet_correction_reaches_the_builders_prompt_on_the_spine(tmp_path, monkeypatch):
    """R09 on the spine: gate_judges' reason and facts carry an unmet correction and the
    overwatch's evidence into emit's rendered prompt, across processes."""
    from refactory_dsh.nn.executor import render

    run = _spine_run(tmp_path, overwatch_judgment("redo", corrections=[
        {"id": "ledger-2", "met": False, "evidence": "UNMET-EVIDENCE-42"}]))
    code, out, err = _gate_judges_on_the_spine(run, monkeypatch,
                                               {"review_attempts": 3, "check_attempts": 3})
    assert code == 0, err
    assert out.split()[-1] == "reloop"
    facts = json.loads((run / "facts.json").read_text())
    emit = DesignMode().build().nodes["emit"].prompt_template
    assert "ledger-2: NOT met — UNMET-EVIDENCE-42" in render(emit, nn.RunContext(run, facts=facts))


@pytest.mark.parametrize("mode, node, answer_file, other", [
    (DesignMode, "overwatch", judges.OVERWATCH_VERDICT, evidence.AUDIT),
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

    verdict = (overwatch_judgment("pass") if mode is DesignMode
               else "Every ask has evidence.\n\nVERDICT: PASS")

    def complete(self, prompt, *, system="", workdir=None, **_kw):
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


def test_reviews_and_judge_hold_the_brief_over_an_approved_design():
    """An approved design cannot narrow what the brief pins, and its "already works" or
    "no change needed" is a claim to check, not a waiver: the reviews and the judge read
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
    assert design._JUDGE_BASELINE in design.OVERWATCH_PROMPT


def test_each_judge_and_review_rule_is_said_once_and_never_contradicted(tmp_path):
    """A rule a prompt states twice can drift into two rules: the overwatch was told a
    weakened test "is a must-fix" and then that the gate never blocks on one (what
    `judges.blocks` does); C62: one judge (overwatch), no qa_judge or health_checker."""
    from refactory_dsh.create import CreateMode

    for mode in (DesignMode, CreateMode):
        graph = mode().build()
        overwatch = graph.nodes["overwatch"].prompt_template
        assert "is a must-fix unless" not in overwatch and "The gate does NOT block on it" in overwatch
        assert judges.blocks({"kind": "test", "severity": "high", "breaks": "correction"}) is False
        assert overwatch.count("starts with `UNAVAILABLE:`") == 1, mode
        code = graph.nodes["code_reviewer"].prompt_template
        assert code.count("runs beside this review") == 1, mode
        assert "code_reviewer.md category" not in overwatch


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
    checks = {"design": "For visual output", "synthesize_strategy": "For exchange formats",
              "code_reviewer": "Trace input values through parsing",
              "qa_director": "Include inputs the request does not support or that conflict"}
    for kind, shown in (("artifact", True), ("repository_change", False)):
        ctx = RunContext(tmp_path, facts={"deliverable_kind": kind})
        for node, words in checks.items():
            prompt = render(graph.nodes[node].prompt_template, ctx)
            assert (words in prompt) is shown, (kind, node)


# ── a judge re-runs before it dismisses (C52 follow-up, 2026-11-30) ─────────────────
CORE = "BLOCKING: tool.py:2: crashes on an empty list"
CORE_REVIEW = f"# Code review\n\n{CORE}\n\nThe rest matches the design.\n"


def _core_ctx(tmp_path: Path, verdict: str) -> nn.RunContext:
    ctx = _gate_ctx(tmp_path, verdict)
    ctx.write_text("reviews/code-review.md", CORE_REVIEW)
    return ctx


DISMISSAL = {"source": "code_reviewer", "finding": CORE, "why": "the list is never empty"}
RERUN = "python -c 'import tool; tool.run([])' -> exit 0, prints built"


@pytest.mark.parametrize("judgment, unaccounted_ids", [
    # Dismissed on reading alone: not accounted for.
    (overwatch_judgment("pass", corrections=[]),
     ["R1"]),
    # Not a finding, re-run and recorded: it stands (accounted for).
    (json.dumps({"verdict": "pass", "corrections": [],
                 "dismissed": [{**DISMISSAL, "finding_id": "R1", "rerun": RERUN,
                                "not_a_finding": True}]}),
     []),
    # Kept as must-fix: accounted for.
    (json.dumps({"verdict": "redo", "corrections": [],
                 "must_fix": [{"finding_id": "R1", "where": "tool.py:2",
                               "what": "crashes on an empty list"}]}),
     []),
    # Re-run alone, without not_a_finding: NOT accounted for — the judge re-ran it but
    # does not say it is not real (a reproduced failure called model behaviour).
    (json.dumps({"verdict": "pass", "corrections": [],
                 "dismissed": [{**DISMISSAL, "finding_id": "R1", "rerun": RERUN}]}),
     ["R1"]),
    # Marked not_a_finding alone: NOT accounted for — a core finding needs evidence.
    (json.dumps({"verdict": "pass", "corrections": [],
                 "dismissed": [{**DISMISSAL, "finding_id": "R1", "not_a_finding": True}]}),
     ["R1"]),
])
def test_a_core_finding_is_dismissed_only_with_a_re_run(judgment, unaccounted_ids):
    parsed = judges.parse(judgment, judges.OVERWATCH_VERDICTS, name=judges.OVERWATCH_VERDICT)
    assert judges.unaccounted(parsed, ["R1"]) == unaccounted_ids


def test_a_dismissal_without_a_re_run_is_asked_again_then_sent_back(tmp_path, monkeypatch):
    """The judge's read gate asks it again, judge only, naming the finding; still without
    a re-run, the finding does not stand: gate_judges sends it to the builder as must-fix."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    verdict = json.dumps({"verdict": "pass", "corrections": [],
                          "must_fix": [],
                          "dismissed": [{**DISMISSAL, "finding_id": "R1"}]})
    ctx = _core_ctx(tmp_path, verdict)
    findings = design_ops.design_findings(ctx)
    ctx.write_json(design_ops.FINDINGS_FILE, findings)
    first = design_ops.read_overwatch(ctx)
    assert first == "reread"
    assert design_ops.read_overwatch(ctx) == "proceed"


def test_a_dismissal_with_its_re_run_stands(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    proven = [{**DISMISSAL, "finding_id": "R1", "rerun": RERUN, "not_a_finding": True}]
    ow = json.dumps({"verdict": "pass", "corrections": [], "dismissed": proven})
    ctx = _core_ctx(tmp_path, ow)
    findings = design_ops.design_findings(ctx)
    ctx.write_json(design_ops.FINDINGS_FILE, findings)
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert design_ops.gate_judges(ctx) == "proceed"
    # The same dismissal without its re-run does not stand.
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps(
        {"verdict": "pass", "corrections": [], "dismissed": [
            {**DISMISSAL, "finding_id": "R1"}]}))
    ctx.facts["overwatch_rereads"] = 0
    first = design_ops.read_overwatch(ctx)
    assert str(first) == "reread"


def test_the_judge_is_told_to_re_run_before_it_dismisses():
    from refactory_dsh import build_loop, design
    prompt = design.OVERWATCH_PROMPT
    assert build_loop.DISMISS_RULE in prompt
    assert '"rerun": "<the command you re-ran and what it showed>"' in prompt


# ── dismissed blocking findings → Known Issues (create/edit delivery) ─────────

def _dismissed_gate_ctx(tmp_path, dismissed_items, monkeypatch):
    """gate_judges context with dismissed items in a passing verdict."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ow = json.dumps({"verdict": "pass", "corrections": [], "dismissed": dismissed_items})
    ctx = _core_ctx(tmp_path, ow)
    findings = design_ops.design_findings(ctx)
    ctx.write_json(design_ops.FINDINGS_FILE, findings)
    design_ops.read_overwatch(ctx)
    return ctx


def test_demoted_blocking_finding_is_unaccounted(tmp_path, monkeypatch):
    """A demotion does not account for a real finding — it goes back as must_fix."""
    item = {**DISMISSAL, "finding_id": "R1", "rerun": RERUN, "demoted_to": "follow-up"}
    ctx = _dismissed_gate_ctx(tmp_path, [item], monkeypatch)
    assert design_ops.gate_judges(ctx) == "reloop"


def test_not_a_finding_blocking_recorded_in_dismissed_fact(tmp_path, monkeypatch):
    """A not_a_finding entry with a BLOCKING finding_id is recorded."""
    item = {**DISMISSAL, "finding_id": "R1", "rerun": RERUN, "not_a_finding": True}
    ctx = _dismissed_gate_ctx(tmp_path, [item], monkeypatch)
    assert design_ops.gate_judges(ctx) == "proceed"
    dismissed = ctx.facts.get("dismissed_blocking", [])
    assert len(dismissed) == 1


def test_nit_dismissal_not_recorded(tmp_path, monkeypatch):
    """A dismissed nit (finding_id not in the round's BLOCKING findings) is not recorded."""
    nit = {"source": "code_reviewer", "finding": "style nit",
           "why": "not important", "finding_id": "X99", "rerun": RERUN}
    blocking = {**DISMISSAL, "finding_id": "R1", "rerun": RERUN, "not_a_finding": True}
    ctx = _dismissed_gate_ctx(tmp_path, [blocking, nit], monkeypatch)
    assert design_ops.gate_judges(ctx) == "proceed"
    dismissed = ctx.facts.get("dismissed_blocking", [])
    assert len(dismissed) == 1
    assert "crashes on an empty list" in dismissed[0]["finding"]


def test_dismissed_finding_reaches_delivery_readme(tmp_path, monkeypatch):
    """End-to-end: gate_judges sets the fact, _deliver_draft writes it to the README."""
    from refactory_dsh import package_delivery

    item = {**DISMISSAL, "finding_id": "R1", "rerun": RERUN, "not_a_finding": True}
    ctx = _dismissed_gate_ctx(tmp_path, [item], monkeypatch)
    assert design_ops.gate_judges(ctx) == "proceed"
    assert ctx.facts.get("dismissed_blocking")

    package = tmp_path / "delivered" / "pkg"
    package.mkdir(parents=True)
    (package / "README.md").write_text("# pkg\n\nA tool.\n")
    draft = {"reason": "review limit", "unresolved": []}
    result = package_delivery._deliver_draft(
        ctx, draft, "pkg", tmp_path / "project",
        found=None, commit="abc123", kept="kept",
        shared=tmp_path / "shared")
    readme = (package / "README.md").read_text()
    assert "Dismissed review findings" in readme
    assert "crashes on an empty list" in readme
    assert "the list is never empty" in readme
    assert readme.startswith("# pkg")


def test_send_back_clears_dismissed_fact(tmp_path, monkeypatch):
    """When gate_judges sends the builder back, the fact is cleared."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ow = json.dumps({"verdict": "redo", "corrections": [],
                     "must_fix": [{"finding_id": "R1", "where": "tool.py:2",
                                   "what": "crashes on empty"}],
                     "dismissed": [{**DISMISSAL, "finding_id": "R1", "rerun": RERUN}]})
    ctx = _core_ctx(tmp_path, ow)
    ctx.set_fact("dismissed_blocking", [{"finding": "stale"}])
    findings = design_ops.design_findings(ctx)
    ctx.write_json(design_ops.FINDINGS_FILE, findings)
    design_ops.read_overwatch(ctx)
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == "reloop"
    assert ctx.facts.get("dismissed_blocking") == []


def _install_with_dismissed(tmp_path, monkeypatch, dismissed_blocking):
    """Install a package with given dismissed_blocking items; return the installed README."""
    from types import SimpleNamespace
    from refactory_dsh import package_delivery, package_contract, registry
    from refactory_dsh import adversarial, graph_op

    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass"))
    ctx.set_fact("dismissed_blocking", dismissed_blocking)

    project = tmp_path / "project"
    project.mkdir()
    shared = project / ".factory" / "packages" / "pkg"
    shared.mkdir(parents=True)
    (shared / "README.md").write_text("# pkg\n")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "__init__.py").write_text("")
    wt = SimpleNamespace(path=str(repo))
    ctx.set_fact("name", "pkg")
    ctx.set_fact("install_result", "installed")
    ctx.write_json("create.json", {})

    monkeypatch.setattr(package_delivery, "_project", lambda c: project)
    monkeypatch.setattr(package_delivery, "_kept", lambda c: (wt, "abc", "kept"))
    monkeypatch.setattr(package_delivery, "destination", lambda p, n: shared)

    from refactory_dsh import delivery as _del
    monkeypatch.setattr(_del, "draft_fact", lambda c: None)
    monkeypatch.setattr(_del, "_validate_design_after_corrections", lambda w: None)

    from refactory_dsh import create_ops as _co
    monkeypatch.setattr(_co, "_staging_lock", lambda s: __import__("contextlib").nullcontext())
    monkeypatch.setattr(_co, "install_conflict", lambda c, p, k: None)

    captured_pkg = []
    def fake_swap(src, dst):
        import shutil
        if src.exists():
            readme = src / "README.md"
            if readme.exists():
                captured_pkg.append(readme.read_text())
            shutil.copytree(src, dst, dirs_exist_ok=True)
    monkeypatch.setattr(_co, "swap_in", fake_swap)

    def fake_archive(repo_path, commit, dest):
        (dest / "__init__.py").write_text("")
        (dest / "README.md").write_text("# pkg\n\nA tool.\n")
    import refactory_dsh.package_check as _pc
    monkeypatch.setattr(_pc, "_archive", fake_archive)

    from refactory_dsh import package_env
    monkeypatch.setattr(package_env, "ensure", lambda p, **kw: None)
    monkeypatch.setattr(package_contract, "card", lambda p, **kw: ("", ""))
    monkeypatch.setattr(package_contract, "delivery_section", lambda c, w: "")
    monkeypatch.setattr(adversarial, "changed_section", lambda w: "")
    monkeypatch.setattr(graph_op, "run_records", lambda w, p, n, o: (None, ""))
    monkeypatch.setattr(package_delivery, "_origin", lambda c, s: {"trust": "generated"})

    from refactory_dsh import secrets as _sec
    monkeypatch.setattr(_sec, "declared", lambda p: [])
    from refactory_dsh import run_confine as _rc
    monkeypatch.setattr(_rc, "declares_network", lambda p: False)

    monkeypatch.setattr(package_delivery, "release_worktree", lambda w: None)
    from refactory_dsh import trust as _trust_mod
    monkeypatch.setattr(_trust_mod, "trust", lambda p: None)
    monkeypatch.setattr(registry, "install_workspace", lambda p: None)
    monkeypatch.setattr(registry, "discover_names", lambda p: ["pkg"])

    from refactory_dsh import sandbox
    monkeypatch.setattr(sandbox, "describe_package",
                        lambda n, **kw: SimpleNamespace(
                            ok=True, payload={"describe": {}, "ids": ["pkg"],
                                              "mode_contracts": {}}, problem=lambda: ""))

    result = package_delivery.install_package(ctx)
    assert result["install_result"] == package_delivery.INSTALLED
    assert captured_pkg, "swap_in was never called"
    return captured_pkg[0]


def test_set_aside_finding_does_not_reach_installed_package_readme(tmp_path, monkeypatch):
    """A finding set aside (not_a_finding, re-ran) is not open: it does not appear in
    the installed package's Known Issues (#1023)."""
    dismissed = [{"finding": CORE, "why": "the list is never empty",
                  "rerun": RERUN, "not_a_finding": True, "demoted_to": ""}]
    readme = _install_with_dismissed(tmp_path, monkeypatch, dismissed)
    assert "Known Issues" not in readme, f"README:\n{readme}"
    assert "Dismissed" not in readme, f"README:\n{readme}"


def test_demoted_finding_stays_in_installed_package_readme(tmp_path, monkeypatch):
    """A demoted finding (demoted_to set) is still open: it stays in the installed
    package's Known Issues (#1023)."""
    dismissed = [{"finding": CORE, "why": "demoted to follow-up",
                  "rerun": RERUN, "not_a_finding": False, "demoted_to": "follow-up"}]
    readme = _install_with_dismissed(tmp_path, monkeypatch, dismissed)
    assert "Known Issues" in readme, f"README:\n{readme}"
    assert CORE in readme, f"README:\n{readme}"
