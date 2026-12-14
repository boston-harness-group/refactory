"""The plan's claim takes its input's name, or the plan is sent back; never a silent drop.

rc5's plans named the claim's input and then described it: D1 wrote ``"report — the defect
report…"``, D2 ``"defect — the defect description…"``. `_adopt_claim` kept a claim only when
it equalled an input's name exactly, so both were dropped without a word and the claim probe
(`claim_check`, C56) never ran. Now the leading name is taken (`create_ops.claim_input`), and a
claim that names no input is a wiring problem the strategy review sends the plan back for
(`create_ops.plan_claim_problems`). The review and the adoption are Python ops the walker and
the spine both call, so one test of each covers both runtimes.
"""
from __future__ import annotations

import json

import pytest

from refactory_dsh import claim_check, create_ops
from refactory_dsh.nn import RunContext
from tests_support import strategy_answer

NAME = "claimname"

#: rc5 D1's and D2's plan claims and inputs (d1_rc5_1210_1246, d2_rc5_1210_1246), re-typed.
D1_CLAIM = ("report — the defect report describing the bug; prepare runs the reproducer on the "
            "unpatched snapshot via outcomes.record_claim(BEFORE, claim_from_script(..., "
            "holds_when_exit='zero')) and ends with not_reproducible when the defect does not "
            "reproduce")
D1_INPUTS = ["target", "report", "reproducer"]
D2_CLAIM = ("defect — the defect description is the claim; prepare records a preliminary BEFORE "
            "via outcomes.record_claim (holds=True, structural pre-check), the judge confirms by "
            "running the generated check script, and the honest branch records not_reproducible "
            "when the check cannot detect the defect")
D2_INPUTS = ["target", "defect"]


def _plan(inputs: list[str] | None, claim: object = None, *, honest: bool = True) -> str:
    """A coherent plan (`strategy_answer`) with ``inputs`` and ``claim``; ``honest`` gives its
    finish node the not-reproducible branch a claim needs."""
    payload = json.loads(strategy_answer(NAME))
    if inputs is not None:
        payload["inputs"] = inputs
    if claim is not None:
        payload["claim"] = claim
    if honest:
        payload["nodes"][-1]["notes"] = ("calls outcomes.record_claim(..., BEFORE, ...) and "
                                         "returns outcomes.not_reproducible when it does not hold")
    return json.dumps(payload)


def _ctx(tmp_path, raw: str, brief: dict | None = None) -> RunContext:
    ctx = RunContext(tmp_path, knobs={}, facts={"name": NAME, "requires_input": ""}, task={})
    ctx.write_json("brief.json", brief or {"name": NAME, "brief": "fix the bug"})
    ctx.write_text("strategy.json", raw)
    return ctx


@pytest.mark.parametrize("claim, inputs, name", [(D1_CLAIM, D1_INPUTS, "report"),
                                                 (D2_CLAIM, D2_INPUTS, "defect")],
                         ids=["d1_rc5", "d2_rc5"])
def test_rc5s_claims_pass_the_review_and_are_adopted_as_their_input(tmp_path, claim, inputs, name):
    """The review lets the plan go on, and brief.json records the claim the probe reads."""
    ctx = _ctx(tmp_path, _plan(inputs, claim))
    assert create_ops.review_design(ctx) == "proceed"
    assert "names no input" not in ctx.facts["design_review"]
    brief = ctx.read_json("brief.json")
    assert brief["claim"] == name
    assert brief["requires_input"] == inputs
    # The package check's claim stage reads it there, so the probe runs (C56).
    assert claim_check.claim_knob(ctx) == name


@pytest.mark.parametrize("claim, inputs", [(D1_CLAIM, D1_INPUTS), (D2_CLAIM, D2_INPUTS)],
                         ids=["d1_rc5", "d2_rc5"])
def test_rc5s_claims_still_need_the_honest_branch(claim, inputs):
    """The honest-branch check reads the same name: a plan without the branch is told so."""
    lacking = create_ops._review(_plan(inputs, claim, honest=False))
    assert any("no node has the honest branch" in problem for problem in lacking)


@pytest.mark.parametrize("claim, inputs, name", [
    ("report", ["report"], "report"),
    ("defect: the defect text", ["target", "defect"], "defect"),
    ("`report` - the bug report", ["report"], "report"),
    ("report—the report", ["report"], "report"),
    ("bug-report — the report", ["bug-report"], "bug-report"),
    ("the report", ["report"], None),
    ("issue — the report", ["report"], None),
    ("", ["report"], None),
    (None, ["report"], None)])
def test_the_claim_is_its_leading_input_name(claim, inputs, name):
    assert create_ops.claim_input(claim, inputs) == name


def test_a_claim_naming_no_input_sends_the_plan_back_in_plain_words(tmp_path):
    claim = "issue — the defect report describing the bug"
    ctx = _ctx(tmp_path, _plan(D1_INPUTS, claim))
    verdict = create_ops.review_design(ctx)
    assert verdict == "reloop"
    said = ("The plan's claim 'issue — the defect report describing the bug' names no input; "
            "set `claim` to the name of one of: target, report, reproducer.")
    assert said in verdict.reason
    assert said in ctx.facts["design_review"]
    assert ctx.facts["design_attempts_used"] == 1
    assert "strategy_repairs_used" not in ctx.facts  # a whole re-plan, never a wiring repair
    assert "claim" not in ctx.read_json("brief.json")


def test_out_of_sends_back_the_unnamed_claim_reaches_the_card(tmp_path):
    """The one binding send-back used, the plan goes on with the problem shown, not hidden."""
    ctx = _ctx(tmp_path, _plan(D1_INPUTS, "issue — the report"))
    ctx.facts["design_attempts_used"] = create_ops.WIRING_SENDBACKS
    assert create_ops.review_design(ctx) == "proceed"
    assert "names no input" in ctx.facts["strategy_review_status"] + ctx.facts["design_review"]
    assert "claim" not in ctx.read_json("brief.json")


def test_a_claim_in_a_plan_with_no_inputs_is_named(tmp_path):
    problems = create_ops.plan_claim_problems(_plan(None, D1_CLAIM), {})
    assert problems == [
        "The plan's claim '" + create_ops._excerpt(D1_CLAIM, 120) + "' names no input, and the "
        "plan declares none: declare the input that carries the claim in `inputs` and set "
        "`claim` to its name, or set `claim` to null."]


def test_inputs_from_the_command_line_name_the_claim(tmp_path):
    """With ``--input``, the person's inputs are the ones the claim must name."""
    brief = {"name": NAME, "brief": "fix the bug", "requires_input": ["report"],
             "requires_input_source": "--input"}
    raw = _plan(None, D1_CLAIM)
    assert create_ops.plan_claim_problems(raw, brief) == []
    ctx = _ctx(tmp_path, raw, brief)
    create_ops._adopt_strategy_inputs(ctx, raw)
    assert ctx.read_json("brief.json")["claim"] == "report"
    assert create_ops.plan_claim_problems(_plan(None, D2_CLAIM), brief) == [
        "The plan's claim '" + create_ops._excerpt(D2_CLAIM, 120) + "' names no input; set "
        "`claim` to the name of one of: report."]


@pytest.mark.parametrize("claim", [None, "", "   "])
def test_a_plan_with_no_claim_is_unchanged(tmp_path, claim):
    raw = json.loads(_plan(D1_INPUTS, honest=False))
    if claim is not None:
        raw["claim"] = claim
    raw = json.dumps(raw)
    assert create_ops.plan_claim_problems(raw, {}) == []
    ctx = _ctx(tmp_path, raw)
    assert create_ops.review_design(ctx) == "proceed"
    assert "claim" not in ctx.read_json("brief.json")
    assert ctx.read_json("brief.json")["requires_input"] == D1_INPUTS
    assert not any("claim" in problem for problem in create_ops._review(raw))
