"""The front end's A/B switches (C49, TEMPORARY: `refactory_dsh.plan_step`).

Both front ends live in create's graph: the switches' defaults route today's two-step
front, ``plan_step=merged`` one ``plan`` step that writes the strategy and the design,
and ``perspectives=false`` skips the strategy director. The routers are checked here on a
stand-in context, the graph's wiring on the built graph; `test_plan_step_runtimes` runs
the merged front through each runtime.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import plan_step
from refactory_dsh.build_loop import CODESPEC_CORRECTIONS
from refactory_dsh.create import (CODESPEC_BLIND, CODESPEC_REVIEW, CODESPEC_START,
                                  CREATE_EMIT_PROMPT,
                                  DESIGN_LAYOUT, DESIGN_TASK, PLAN_PROMPT, STRATEGY_TASK,
                                  CreateMode)
from refactory_dsh.design import DesignMode
from refactory_dsh.design_ops import design_card
from refactory_dsh.nn import RunContext
from refactory_dsh.nn.executor.context import render
from refactory_dsh.create_ops import STRATEGY_SCHEMA
from refactory_dsh.edit import EditMode
from refactory_dsh.fast import CreateFastMode, EditFastMode
from refactory_dsh.interactive import with_knobs
from refactory_dsh.nn import validate_state


class Ctx:
    """The slice of a node's context the routers use."""

    def __init__(self, workdir: Path, **knobs: Any) -> None:
        self.workdir = workdir
        self.knobs = knobs
        self.facts: dict[str, Any] = {}

    def knob(self, name: str, default: Any = None) -> Any:
        return self.knobs.get(name, default)

    def set_fact(self, name: str, value: Any) -> None:
        self.facts[name] = value

    def path(self, name: str) -> Path:
        return self.workdir / name

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def read_text(self, name: str) -> str:
        return self.path(name).read_text()

    def write_text(self, name: str, text: str) -> None:
        self.path(name).parent.mkdir(parents=True, exist_ok=True)
        self.path(name).write_text(text)


def _label(verdict: Any) -> str:
    return str(getattr(verdict, "label", None) or getattr(verdict, "verdict", None) or verdict)


def test_the_switches_default_to_todays_front_and_are_frozen():
    knobs = CreateMode.declare()
    assert {name: knobs[name].default for name in plan_step.KNOBS} == {
        "plan_step": "split", "perspectives": True, "codespec": False}
    assert all(knobs[name].frozen for name in plan_step.KNOBS)
    assert all("TEMPORARY" in knobs[name].description for name in plan_step.KNOBS)
    # The fast modes have no such front: they declare none of the switches.
    for mode in (CreateFastMode, EditFastMode):
        assert not set(plan_step.KNOBS) & set(mode.declare()), mode


@pytest.mark.parametrize("mode", [CreateMode, EditMode])
@pytest.mark.parametrize("knobs", [[], ["plan_step=merged"], ["perspectives=false"],
                                   ["plan_step=merged", "perspectives=false", "codespec=true"]])
def test_every_arm_is_a_valid_graph(mode, knobs):
    state = with_knobs(mode().state_dict(), knobs)
    assert validate_state(state) == []


def test_today_is_the_proceed_path_through_every_router(tmp_path):
    """Each router routes ``proceed`` on today's path, so the defaults (and a person's skip
    of a router, which sends proceed on the spine) keep the two-step front."""
    graph = CreateMode().graph()
    taken = {(edge.source, edge.condition): edge.target for edge in graph.edges
             if edge.source in plan_step.ROUTERS}
    assert taken == {
        ("route_perspectives", "proceed"): "strategy_director",
        ("route_perspectives", "skip"): "route_plan",
        ("route_plan", "proceed"): "synthesize_strategy",
        ("route_plan", "merged"): "plan",
        ("route_design", "proceed"): "design",
        ("route_design", "merged"): "check_design_claims",
        ("route_redesign", "proceed"): "design",
        ("route_redesign", "merged"): "plan",
    }
    ctx = Ctx(tmp_path)
    assert _label(plan_step.route_perspectives(ctx)) == "proceed"
    assert _label(plan_step.route_plan(ctx)) == "proceed"
    assert _label(plan_step.route_design(ctx)) == "proceed"
    assert _label(plan_step.route_plan_step(ctx)) == "proceed"
    # Today's path sets no fact and writes nothing: design writes design.md, as before.
    assert ctx.facts == {}
    assert not any(tmp_path.iterdir())


def test_every_send_back_that_went_to_a_planning_step_goes_through_a_router():
    graph = CreateMode().graph()
    edges = {(edge.source, edge.condition): edge.target for edge in graph.edges}
    assert edges[("review", "reloop")] == "route_plan"
    assert edges[("review", "proceed")] == "route_design"
    assert edges[("gate_design_review", "reloop")] == "route_redesign"
    assert edges[("scope_reloop", "document")] == "route_redesign"
    assert edges[("scope_reloop", "approach")] == "route_plan"
    assert edges[("scope_reloop", "research")] == "research_director"
    assert edges[("plan", None)] == "check_codespec"
    assert edges[("check_codespec", None)] == "review"
    assert edges[("strategy_director", None)] == "route_plan"
    assert edges[("gate_research", "proceed")] == "route_perspectives"


def test_without_perspectives_the_plan_gets_their_files_empty_and_their_job(tmp_path):
    ctx = Ctx(tmp_path, perspectives=False)
    assert _label(plan_step.route_perspectives(ctx)) == "skip"
    assert json.loads((tmp_path / "strategy-plan.json").read_text()) == []
    assert (tmp_path / "strategy").is_dir() and not any((tmp_path / "strategy").iterdir())
    plan = ctx.facts["strategy_plan"]
    assert plan == plan_step.NO_PERSPECTIVES_PLAN
    assert "at least two approaches" in plan and "what the check will not catch" in plan


def test_a_merged_plan_s_design_becomes_design_md_after_the_review(tmp_path):
    ctx = Ctx(tmp_path, plan_step="merged")
    assert _label(plan_step.route_plan(ctx)) == "merged"
    assert ctx.facts["codespec"] == "no"
    (tmp_path / plan_step.PLAN_DESIGN).write_text("# Count to a target\n")
    assert _label(plan_step.route_design(ctx)) == "merged"
    assert (tmp_path / "design.md").read_text() == "# Count to a target\n"
    assert _label(plan_step.route_plan_step(ctx)) == "merged"


@pytest.mark.parametrize("plan, spec, published", [
    ("split", False, None), ("split", True, None), ("merged", False, "no"),
    ("merged", True, "yes")])
def test_only_a_merged_plan_with_the_switch_on_writes_a_code_spec(tmp_path, plan, spec,
                                                                    published):
    ctx = Ctx(tmp_path, plan_step=plan, codespec=spec)
    plan_step.route_plan(ctx)
    assert ctx.facts.get("codespec") == published


def test_the_plan_does_both_steps_jobs_with_their_contracts():
    graph = CreateMode().graph()
    plan, synthesize, design = (graph.nodes[name] for name in
                                ("plan", "synthesize_strategy", "design"))
    # The strategy's and the design's jobs, word for word, in one prompt.
    for part in (STRATEGY_TASK, DESIGN_TASK, DESIGN_LAYOUT):
        assert part in PLAN_PROMPT
    assert STRATEGY_TASK in synthesize.prompt_template
    assert DESIGN_TASK in design.prompt_template and DESIGN_LAYOUT in design.prompt_template
    assert "Write `strategy.json` as one JSON object" in PLAN_PROMPT
    assert STRATEGY_SCHEMA.split("\n", 1)[1] in PLAN_PROMPT
    assert plan.prompt_template == PLAN_PROMPT
    # Both steps' inputs, and their files: strategy.json first (an answer is captured into
    # it), the design beside it until the review passes the strategy.
    assert set(synthesize.reads) | set(design.reads) - {"strategy.json"} <= set(plan.reads)
    assert plan.writes == ("strategy.json", plan_step.PLAN_DESIGN, plan_step.CODESPEC)
    assert plan.produces == ("strategy",)
    assert graph.nodes["route_design"].writes == ("design.md",)


def test_the_router_ops_are_the_ones_the_graph_names():
    graph = CreateMode().graph()
    for router in plan_step.ROUTERS:
        node = graph.nodes[router]
        assert node.kind == "gate" and node.evaluator.startswith("refactory_dsh.plan_step:")
        module, _, function = node.evaluator.partition(":")
        assert callable(getattr(plan_step, function))


# ── the code spec (``codespec=true`` with a merged plan) ──────────────────────────────

#: A design whose ## Changes names two files.
DESIGN = ("# Count to a target\n\n## Summary\n\nCounts.\n\n## Changes\n\n"
          "- `ops.py` — the ops.\n- `modes/counter.py` — the mode.\n\n## Tests\n\n- smoke\n")


def _spec(tmp_path: Path, files: dict[str, str], design: str = DESIGN) -> Ctx:
    ctx = Ctx(tmp_path, plan_step="merged", codespec=True)
    plan_step.route_plan(ctx)
    for name, text in files.items():
        ctx.write_text(plan_step.CODESPEC + name, text)
    ctx.write_text(plan_step.PLAN_DESIGN, design)
    return ctx


def test_a_spec_that_drafts_what_the_design_names_is_one_line_on_the_card(tmp_path):
    ctx = _spec(tmp_path, {"ops.py": "x", "modes/counter.py": "y",
                           "NOTES.md": "open: the score", "__pycache__/ops.pyc": "z"})
    facts = plan_step.check_codespec(ctx)
    assert facts["codespec_card"] == ("Code spec: 2 files, the builder's starting point; "
                                      "not reviewed (codespec/)")
    assert facts["codespec_check"] == "the spec drafts every file the design names, and no other"


def test_each_file_only_one_of_them_names_is_a_difference_never_a_send_back(tmp_path):
    ctx = _spec(tmp_path, {"ops.py": "x", "mode.py": "y", "README.md": "r"})
    facts = plan_step.check_codespec(ctx)
    lines = facts["codespec_card"].splitlines()
    assert lines[0].startswith("Code spec: 3 files")
    assert lines[1:] == [
        "- the design names `modes/counter.py`, which the spec does not draft",
        "- the spec drafts `README.md`, which the design's ## Changes does not name",
        "- the spec drafts `mode.py`, which the design's ## Changes does not name",
    ]
    assert facts["codespec_check"] == "\n".join(lines[1:])
    # An op that returns facts: there is no verdict to send anything back with.
    assert isinstance(facts, dict)


def test_no_spec_this_run_says_nothing_and_an_empty_one_says_so(tmp_path):
    off = Ctx(tmp_path / "off", plan_step="merged", codespec=False)
    plan_step.route_plan(off)
    off.write_text(plan_step.CODESPEC + plan_step.CODESPEC_NOTES, plan_step.NO_CODESPEC)
    assert plan_step.check_codespec(off) == {"codespec_card": "", "codespec_check": ""}
    empty = _spec(tmp_path / "empty", {"NOTES.md": "nothing settled"})
    assert plan_step.check_codespec(empty)["codespec_card"].startswith("Code spec: none written")


def test_the_card_shows_the_spec_line_after_the_reviews_and_only_when_there_is_one():
    facts = {"design_review_attempts_used": 1, "design_review_findings": "",
             "codespec_card": "Code spec: 2 files, the builder's starting point; not reviewed "
                              "(codespec/)\n- the spec drafts `mode.py`, which the design's "
                              "## Changes does not name"}
    card = design_card(facts, DESIGN)
    assert "Code spec: 2 files" in card and "- the spec drafts `mode.py`" in card
    assert card.index("Design review") < card.index("Code spec")
    assert "Code spec" not in design_card({**facts, "codespec_card": ""}, DESIGN)


def _rendered(template: str, tmp_path: Path, spec: str) -> str:
    ctx = RunContext(tmp_path, knobs={}, facts={"codespec": spec, "codespec_check": "CHECKED"},
                     task={})
    return render(template, ctx)


def test_the_plan_writes_the_spec_before_the_design_only_with_the_switch_on(tmp_path):
    on, off = (_rendered(PLAN_PROMPT, tmp_path, spec) for spec in ("yes", "no"))
    assert on.index("## 1. The strategy") < on.index("## 2. The code spec") < on.index(
        "## 3. The design")
    assert "complete, runnable files" in on and "never a requirement" in on
    # The built tool's guarantees hold for the spec too.
    assert "## What the built tool must guarantee" in on
    assert "## 2. The code spec" not in off
    assert f"with the one line `{plan_step.NO_CODESPEC}`" in off


def _render(template: str, tmp_path: Path, **facts: Any) -> str:
    return render(template, RunContext(tmp_path, knobs={}, facts=facts, task={}))


def test_the_builder_starts_from_the_spec_in_its_first_round_only(tmp_path):
    graph = CreateMode().graph()
    # Read by path when the run has a spec: today's builder reads what it read before.
    assert plan_step.CODESPEC not in graph.nodes["emit"].reads
    assert CODESPEC_START in CREATE_EMIT_PROMPT
    first = _render(CREATE_EMIT_PROMPT, tmp_path, codespec="yes", codespec_check="CHECKED")
    assert "## The code spec" in first and "This is your first round" in first
    assert "Copy its files into your workspace" in first
    assert "they win" in first and "never right because the spec has it" in first
    assert "How the spec compares with the design, file by file: CHECKED" in first
    # An edit's workspace already holds the package: the spec's files are edits into it.
    revision = _render(CREATE_EMIT_PROMPT, tmp_path, codespec="yes", revision_of="pkg/mode")
    assert "Your workspace holds the package as it is now" in revision
    assert "Copy its files" not in revision
    # From the first attempt on (a ``commit``), and without a spec, nothing is said.
    for facts in ({"codespec": "yes", "commit": "abc"}, {"codespec": "no"}, {}):
        assert "## The code spec" not in _render(CREATE_EMIT_PROMPT, tmp_path, **facts), facts


def test_corrections_reach_the_spec_until_the_builder_starts_in_create_only(tmp_path):
    create, design = CreateMode().graph(), DesignMode().graph()
    corrections = create.nodes["apply_corrections"]
    assert CODESPEC_CORRECTIONS in corrections.prompt_template
    # Read and corrected by path when the run has a spec; its declarations are today's.
    assert corrections.reads == design.nodes["apply_corrections"].reads == ("design.md",)
    assert plan_step.CODESPEC not in corrections.writes
    assert CODESPEC_CORRECTIONS not in design.nodes["apply_corrections"].prompt_template
    on = _render(CODESPEC_CORRECTIONS, tmp_path, codespec="yes")
    assert "Make the spec do what the corrected design says too" in on
    # After the builder's first attempt, and without a spec, nothing is said.
    assert _render(CODESPEC_CORRECTIONS, tmp_path, codespec="yes", commit="abc") == ""
    assert _render(CODESPEC_CORRECTIONS, tmp_path, codespec="no") == ""


def test_no_reviewer_takes_the_spec_for_evidence_and_the_verifier_never_reads_it():
    graph = CreateMode().graph()
    for reviewer in ("health_checker", "code_reviewer", "qa_director", "qa_director_rerun"):
        assert CODESPEC_REVIEW in graph.nodes[reviewer].prompt_template, reviewer
    verifier = graph.nodes["verifier"].prompt_template
    assert verifier.endswith(CODESPEC_BLIND)
    assert "Do not read `codespec/` either" in _render(verifier, Path("."), codespec="yes")
    assert "codespec" not in _render(verifier, Path("."), codespec="no")
    # Design mode's verifier is as it was.
    assert "codespec" not in DesignMode().graph().nodes["verifier"].prompt_template
    # Nothing a judge audits against is the spec.
    from refactory_dsh import authoring_evidence
    assert not any("codespec" in name for name in authoring_evidence.INPUTS)


def test_a_path_written_as_dot_slash_or_twice_is_one_file(tmp_path):
    design = DESIGN.replace("- `ops.py` — the ops.", "- `./ops.py` — the ops.\n- `ops.py` — again.")
    ctx = _spec(tmp_path, {"ops.py": "x"}, design)
    lines = plan_step.check_codespec(ctx)["codespec_card"].splitlines()
    assert lines == ["Code spec: 1 file, the builder's starting point; not reviewed (codespec/)",
                     "- the design names `modes/counter.py`, which the spec does not draft"]
    twice = _spec(tmp_path / "twice", {"ops.py": "x"},
                  DESIGN.replace("- `modes/counter.py` — the mode.",
                                 "- `modes/counter.py` — the mode.\n"
                                 "- `modes/counter.py` — its knobs."))
    named = [line for line in plan_step.check_codespec(twice)["codespec_card"].splitlines()
             if "modes/counter.py" in line]
    assert len(named) == 1, named


def test_every_send_back_s_reason_reaches_the_plan_in_the_facts_it_reads():
    """The routers a send-back passes return verdicts of their own: the reason travels in
    the facts the sending gate set, which the plan's prompt shows (`plan_step.route_plan`)."""
    for slot in ("{{design_review}}", "{{design_review_feedback}}", "{{gate_strategy_feedback}}",
                 "{{gate_revision_instruction}}", "{{claims_check_feedback}}"):
        assert slot in PLAN_PROMPT, slot
