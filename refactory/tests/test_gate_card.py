"""Create's approval card is human first (gate fix A).

The card a person approves at create's design gate reads top to bottom: what it will
build and how it works step by step (from the planned graph), what it needs, what it takes
and gives, how success is checked, the choices made for them, what it won't do, what they
asked for and how each ask is handled, the reviews with each finding's text, and only then
a short technical section and the pointer to design.md. The builder's instructions about
declared inputs are not on it. The fixtures are C1 rc5's real design and plan (the run
c1_rc5_1210_1246), with the brief's sample paths re-typed.
"""

from __future__ import annotations

import json
import random
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from refactory_dsh import create_ops, design_ops, package_contract, plan_walkthrough
from refactory_dsh.nn import RunContext

FIXTURES = Path(__file__).parent / "fixtures" / "gate_card"
PLAN = (FIXTURES / "c1_strategy.json").read_text()
DESIGN = (FIXTURES / "c1_design.md").read_text()
CONTRACT = json.loads((FIXTURES / "c1_design_contract.json").read_text())

#: What the builder is told about declared inputs; the person never needs it.
REQUIRES_INPUT = (
    "The brief says this mode takes these as input (from the plan): `target`, `bug_report`. "
    "It must receive each one as a declared knob named after it, or by reading a file under "
    "that name from the run directory. A mode that hardcodes a fixture instead of accepting "
    "the input is refused by validation. The smoke runs the mode with these samples from the "
    "brief, on copies: `target` = `/samples/c1/repo`, `bug_report` = "
    "`/samples/c1/reports/B1.txt`. Do not use them as knob defaults, and never change the "
    "input the mode is given in place: work on a copy inside the run directory.")

#: The card's sections, in the order a person reads them.
ORDER = (
    "What it will build:",
    plan_walkthrough.HEADING,
    "What it needs:",
    "How success is checked:",
    "Choices made for you:",
    design_ops.WONT_DO_LABEL,
    design_ops.ASK_MAPPING_LABEL,
    "Design review:",
    design_ops.TECHNICAL_HEADING,
)

#: The most lines the whole gate text may take on C1 (the old card took 55).
MAX_GATE_LINES = 60


def _c1_run(tmp_path: Path, *, design: str = DESIGN, plan: str = PLAN) -> RunContext:
    """C1 rc5's run at its gate: its design, plan, contract draft and review facts."""
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "design.md").write_text(design)
    (run / "strategy.json").write_text(plan)
    shutil.copy(FIXTURES / "c1_design_contract.json", run / package_contract.DRAFT)
    review = (FIXTURES / "c1_strategy_review.txt").read_text()
    (run / "strategy-review.txt").write_text(review)
    (run / "brief.json").write_text(json.dumps({
        "name": "c1", "requires_input": ["target", "bug_report"],
        "samples": {"target": "/samples/c1/repo", "bug_report": "/samples/c1/reports/B1.txt"}}))
    # The strategy review's advisories, as it wrote them, through the card's collapse.
    advisories = ["- " + line.strip()[2:] for line in review.splitlines()
                  if line.strip().startswith("· ")]
    success = ("Success check (from the plan): writes_test -- the generated pytest test fails "
               "on the code as it is today because of the described bug")
    facts = {
        "name": "c1", "design_review_attempts_used": 1, "design_review_blocking": "",
        "design_review_findings": "(none: nothing blocks the build)",
        "strategy_review_status": f"Strategy review: PASS\n{success}",
        "strategy_review_advisory": "\n".join(create_ops._collapsed(advisories)),
        "claims_check": {"skipped": create_ops.CLAIMS_SKIPPED},
        "pitfall_coverage": design_ops.PITFALLS_SKIPPED,
        "requires_input": REQUIRES_INPUT,
        "delivery": "the package is installed once its reviews pass",
    }
    return RunContext(run, knobs={}, facts=facts, task={})


def _card(tmp_path: Path, **kwargs) -> str:
    card = create_ops.package_card(_c1_run(tmp_path, **kwargs))
    assert card
    return card


def _paragraph(card: str, label: str) -> str:
    return next(p for p in card.split("\n\n") if p.startswith(label))


def _gate_text(card: str, facts: dict) -> str:
    """The gate's question as the terminal and the GUI show it (one template, both runtimes)."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.nn.executor import render

    notes = CreateMode().build().nodes["gate_strategy"].notes
    return render(notes, SimpleNamespace(knobs={}, facts={**facts, "design_card": card}))


# ── the order ────────────────────────────────────────────────────────────────────────


def test_the_card_reads_in_the_order_a_person_decides(tmp_path):
    card = _card(tmp_path)
    starts = [p.split("\n", 1)[0] for p in card.split("\n\n")]
    found = []
    for label in ORDER:
        at = [i for i, start in enumerate(starts) if start.startswith(label)]
        assert at, f"{label!r} missing from the card:\n{card}"
        found.append(at[0])
    assert found == sorted(found), list(zip(ORDER, found))
    assert starts[-1] == design_ops.TECHNICAL_HEADING
    assert card.endswith(f"- {design_ops.FULL_DESIGN_POINTER}")
    # The diagram sits under the steps, takes and gives under what it needs.
    walk = _paragraph(card, plan_walkthrough.HEADING)
    assert f"\n  {plan_walkthrough.FLOW_HEADING} prepare →" in walk
    needs = _paragraph(card, "What it needs:")
    assert "\n- Takes: " in needs and "\n- Gives: " in needs


def test_the_c1_gate_text_is_about_as_long_as_the_old_card(tmp_path):
    ctx = _c1_run(tmp_path)
    shown = _gate_text(create_ops.package_card(ctx), dict(ctx.facts))
    assert len(shown.splitlines()) <= MAX_GATE_LINES, len(shown.splitlines())


def test_the_real_gate_draws_the_same_card(tmp_path, monkeypatch):
    """`gate_package_design_review` sets the card `package_card` draws, every visit."""
    ctx = _c1_run(tmp_path)

    def passed(ctx, max_rewrites=None):  # the design review's pass, its checks done
        ctx.set_fact("design_card", design_ops.design_card(ctx.facts, ctx.read_text("design.md")))
        return "proceed"

    monkeypatch.setattr(design_ops, "gate_design_review", passed)
    assert create_ops.gate_package_design_review(ctx) == "proceed"
    first = ctx.facts["design_card"]
    assert first == create_ops.package_card(ctx)
    create_ops.gate_package_design_review(ctx)
    assert ctx.facts["design_card"] == first
    assert first.count("- Takes: ") == 1 and package_contract.HEADING not in first


# ── nothing the person saw is lost ──────────────────────────────────────────────────


def test_every_former_section_is_up_top_or_in_technical_details(tmp_path):
    """The old card's sections: Summary, What it needs, How it works (the file list), How
    success is checked, Choices, the reviews and advisories, Takes and gives, the pointer,
    and the gate's declared inputs. Each one's information is still on the card."""
    from refactory_dsh import design_contract

    ctx = _c1_run(tmp_path)
    card = create_ops.package_card(ctx)
    flat = " ".join(card.split())
    summary = " ".join(design_contract.parse(DESIGN).summary.split())
    assert summary in flat
    success = _paragraph(card, "How success is checked:")
    condition, *outputs = design_contract.section_body(DESIGN, "Success check").splitlines()
    assert " ".join(condition.removeprefix("Condition: ").split()) in " ".join(success.split())
    # Each output by what it is; the labels and paths are in design.md.
    for line in outputs:
        for item in re.findall(r"— ([^,`]+)", line):
            assert item.strip().rstrip(".") in success, item
    # Each choice in plain words up top; its code-level lead in the technical details.
    leads = re.findall(r"^- \*\*(.+?)\*\*", design_contract.section_body(
        DESIGN, "Decisions made for you"), re.M)
    assert len(_paragraph(card, "Choices made for you:").splitlines()) == 1 + len(leads)
    for lead in leads:
        assert lead.rstrip(".") in _paragraph(card, design_ops.TECHNICAL_HEADING), lead
    assert "- Libraries: none; Programs: git; Services: none" in card
    files = re.findall(r"^- `([^`]+)`", design_contract.section_body(DESIGN, "Changes"), re.M)
    assert len(files) == 12
    technical = _paragraph(card, design_ops.TECHNICAL_HEADING)
    for name in files:
        assert f"`{name}`" in technical, name
    # Takes and gives in words up top; their names and formats in the technical details.
    for line in package_contract.plain_lines(ctx.workdir, ["target", "bug_report"])[1:]:
        assert "- " + line[2:3].upper() + line[3:] in card, line
    for entry in CONTRACT["modes"][0]["takes"] + CONTRACT["modes"][0]["gives"]:
        assert f"{entry['name']} ({entry['format']})" in technical, entry["name"]
    assert "needs, as the design says: requirements.txt is empty" in technical
    for line in ("Design review: PASS, nothing blocks the build; Strategy review: PASS",
                 "  - wiring: repaired: emit_scope added to `prepare`'s produces"):
        assert line in card, line
    # The strategy's "Success check (from the plan)" line said the design's condition
    # again; it is said once, under "How success is checked".
    assert ("the generated pytest test fails on the code as it is today because of the "
            "described bug") in _paragraph(card, "How success is checked:")
    # The gate's declared inputs and the brief's samples, now in the technical details.
    assert "inputs it must accept: `target`, `bug_report`" in technical
    assert "/samples/c1/repo" in technical and "/samples/c1/reports/B1.txt" in technical
    assert design_ops.FULL_DESIGN_POINTER in card


# ── findings show their text ─────────────────────────────────────────────────────────


def test_findings_show_their_text_not_bare_ids(tmp_path):
    card = _card(tmp_path)
    advisories = _paragraph(card, "Design review:")
    assert "The sample repo is a plain folder (not a git repository)" in advisories
    assert "Adversarial samples must include an already_fixed case" in advisories
    # Text only: the ids stay in strategy-review.txt, which lists each with its source.
    assert "FND-" not in card
    # Whole clauses: none stops mid-word.
    assert "…" not in advisories
    # The rest are counted and pointed at, never listed as ids.
    assert "  - 4 more findings not used by the design (strategy-review.txt lists each)" in advisories
    shown = [line for line in advisories.splitlines() if ": not used by the design: “" in line]
    assert len(shown) == create_ops.SHOWN_FINDINGS


# ── no builder instructions ──────────────────────────────────────────────────────────


def test_the_gate_text_carries_no_builder_instructions(tmp_path):
    ctx = _c1_run(tmp_path)
    shown = _gate_text(create_ops.package_card(ctx), dict(ctx.facts))
    assert shown.startswith("What it will build:")
    assert "the package is installed once its reviews pass" in shown
    for builder_only in ("hardcodes a fixture", "Do not use them as knob defaults",
                         "Declared inputs", "declared knob named after it",
                         "work on a copy inside the run directory", "{{"):
        assert builder_only not in shown, builder_only


@pytest.mark.parametrize("snapshot", ["default_pack-create", "default_pack-create_smoke1800",
                                      "default_pack-edit", "default_pack-edit_smoke1800"])
def test_both_runtimes_gate_prompt_has_no_builder_input_text(snapshot):
    """The lowered graph is what the TS spine runs; the walker runs the mode's notes. Both
    ask the person with the card and the delivery, never ``{{requires_input}}``."""
    from refactory_dsh.create import CreateMode

    walker = CreateMode().build().nodes["gate_strategy"].notes
    lowered = json.loads((Path(__file__).parent / "lowering_snapshots"
                          / f"{snapshot}.graph.json").read_text())
    spine = lowered["nodes"]["gate_strategy"]["gate_prompt"]
    for prompt in (walker, spine):
        assert prompt.startswith("{{design_card}}")
        assert "{{delivery}}" in prompt
        assert "{{requires_input}}" not in prompt


# ── technical details stay short ─────────────────────────────────────────────────────


def test_technical_details_are_capped(tmp_path):
    many = "\n".join(f"- `pkg/file{i}.py` — {'a long description ' * 30}{i}"
                     for i in range(40))
    design = DESIGN.replace("## Changes\n", f"## Changes\n\n{many}\n", 1)
    lines = design_ops.technical_lines(design, [f"extra {i} " * 80 for i in range(9)])
    assert lines[0] == design_ops.TECHNICAL_HEADING
    assert len(lines) - 2 <= design_ops.TECHNICAL_MAX_LINES
    assert all(len(line) <= design_ops.TECHNICAL_LINE_MAX for line in lines)
    assert lines[-2].startswith("- … and ")
    assert lines[-1] == f"- {design_ops.FULL_DESIGN_POINTER}"
    assert lines[1].startswith("- files: `pkg/file0.py`, ")
    # C1's own stays within the cap too.
    technical = _paragraph(_card(tmp_path), design_ops.TECHNICAL_HEADING).splitlines()
    assert len(technical) - 2 <= design_ops.TECHNICAL_MAX_LINES


# ── the ask mapping ──────────────────────────────────────────────────────────────────


def test_the_ask_mapping_is_shown_when_the_design_has_one(tmp_path):
    card = _card(tmp_path)
    asks = _paragraph(card, design_ops.ASK_MAPPING_LABEL).splitlines()
    assert len(asks) == 1 + 6
    assert asks[2] == ('- "writes a pytest test that fails right now because of the bug" → '
                       "the agent writes the test file, and a check confirms the generated "
                       "pytest test fails on the code as it is today because of the described "
                       "bug; tested: yes (smoke)")
    assert asks[4] == ('- "should not fix the bug itself and must not change any existing code '
                       'or tests" → a check confirms only the new test file was added; tested: '
                       "yes (adversarial)")
    # Code would be left over: the person is pointed at the technical details.
    assert asks[3] == ('- "will pass once it\'s fixed" → see Technical details; tested: '
                       "not tested")
    assert "|" not in "\n".join(asks)
    without = DESIGN[:DESIGN.index("## Ask mapping")] + DESIGN[DESIGN.index("## Decisions"):]
    assert design_ops.ASK_MAPPING_LABEL not in _card(tmp_path / "b", design=without)


# ── the walkthrough of the planned graph ─────────────────────────────────────────────


def _node_ids(plan: str) -> list[str]:
    raw = json.loads(plan)
    return [node["id"] for node in raw["nodes"]]


def test_every_planned_step_appears_once_in_plan_order():
    steps = plan_walkthrough.step_lines(PLAN)
    ids = _node_ids(PLAN)
    assert [re.match(r"- (\d+)\. (\S+) \(", s).groups() for s in steps] == [
        (str(i + 1), node_id) for i, node_id in enumerate(ids)]
    assert steps[3].startswith("- 4. emit (AI agent): ")
    assert steps[1].startswith("- 2. reproduced (check): ")
    assert steps[0].startswith("- 1. prepare (code): ")


def test_loops_and_honest_exits_are_shown():
    steps = {re.match(r"- \d+\. (\S+)", s).group(1): s
             for s in plan_walkthrough.step_lines(PLAN, CONTRACT)}
    assert steps["judge"].endswith(
        "→ loop back to emit (at most 6) / honest exit / next: report")
    assert steps["reproduced"].endswith("→ next: emit / honest exit")
    assert steps["prepare"].endswith(" → next: reproduced")
    assert steps["honest"].endswith(" → the run ends here")
    assert steps["report"].endswith(" → the run ends here")
    flow = plan_walkthrough.diagram_lines(PLAN)
    assert flow == [
        "  flow: prepare → reproduced → emit → materialise → judge → report",
        "  also: reproduced ─honest→ honest (honest exit); judge ─reloop→ emit "
        "↺; judge ─honest→ honest (honest exit)",
    ]


def test_the_walkthrough_is_deterministic_and_calls_no_model(tmp_path, monkeypatch):
    from refactory_dsh import model

    def no_model(*args, **kwargs):
        raise AssertionError("the walkthrough asked a model")

    monkeypatch.setattr(model.DshModelClient, "complete", no_model)
    first = plan_walkthrough.card_lines(PLAN)
    # The same plan, its keys in another order and fenced as a model writes it.
    payload = json.loads(PLAN)
    shuffled = {key: payload[key] for key in random.Random(7).sample(list(payload), len(payload))}
    again = plan_walkthrough.card_lines("```json\n" + json.dumps(shuffled) + "\n```")
    assert first == again
    assert _card(tmp_path) == _card(tmp_path / "again")


def test_forks_many_exits_and_long_plans_stay_readable():
    nodes = [{"id": "start", "kind": "fork"},
             {"id": "left", "kind": "agent", "writes": ["l.txt"]},
             {"id": "right", "kind": "op", "produces": ["r"]},
             {"id": "join", "kind": "join"},
             {"id": "decide", "kind": "gate", "max_iterations": 3}]
    nodes += [{"id": f"s{i}", "kind": "op"} for i in range(12)]
    edges = [{"source": "start", "target": "left"}, {"source": "start", "target": "right"},
             {"source": "left", "target": "join"}, {"source": "right", "target": "join"},
             {"source": "join", "target": "decide"},
             {"source": "decide", "target": "s0", "condition": "proceed"},
             {"source": "decide", "target": "left", "condition": "reloop"},
             {"source": "decide", "target": "s11", "condition": "skip"}]
    edges += [{"source": f"s{i}", "target": f"s{i + 1}"} for i in range(11)]
    plan = json.dumps({"start": "start", "nodes": nodes, "edges": edges})
    steps = plan_walkthrough.step_lines(plan)
    assert len(steps) == plan_walkthrough.MAX_STEPS + 1
    assert steps[-1] == "- … (5 more steps; design.md has them all)"
    assert steps[0] == ("- 1. start (code, splits the work): starts the parallel branches "
                        "→ next, side by side: left, right")
    assert steps[4].endswith(
        "→ next: s0 / loop back to left (at most 3) / skip: s11")
    flow = plan_walkthrough.diagram_lines(plan)
    assert flow[0].endswith("→ …")
    assert flow[1] == ("  also: start ─→ right; right ─→ join; "
                       "decide ─reloop→ left ↺")
    assert flow[2] == "  also: decide ─skip→ s11 (ends)"
    assert plan_walkthrough.card_lines('{"nodes": []}') == []
    assert plan_walkthrough.card_lines("not a plan") == []


def test_steps_are_said_in_plain_words_without_code_names():
    """C1's plan predates the planner's ``does``: every step falls back to concrete words
    from the plan itself, and none carries a code, file or field name."""
    assert set(plan_walkthrough.sources(PLAN, CONTRACT).values()) == {"fallback"}
    steps = plan_walkthrough.step_lines(PLAN, CONTRACT)
    whats = [step.split("): ", 1)[1].split(" → ", 1)[0] for step in steps]
    assert whats == [
        # The notes' first clause, an input's name in words.
        "reads the bug report file to get the bug text",
        # A check that ends honestly before any loop: the plan's claim.
        "checks the claim holds: a bug exists in the target repo",
        # What it writes, as the contract names it.
        "writes the run result with verdict, test file path, and claim status",
        # The notes, with the file the step itself writes dropped.
        "writes the test file",
        # The notes, a call dropped and another step's file said as its output.
        "applies emit's output to the worktree copy",
        # The check that loops back on the work: the success condition.
        "checks the generated pytest test fails on the code as it is today because of the "
        "described bug",
        "writes the run result with verdict, test file path, and claim status, and the "
        "two-sentence explanation of what the test pins down",
    ]
    assert all(plan_walkthrough.plain_problem(what) == "" for what in whats)
    for name in ("repo_change", "claim_holds", "emit.txt", "not_reproducible", "tied_tests"):
        assert name not in "\n".join(steps)


def test_the_planners_plain_line_is_used_when_it_is_plain():
    payload = json.loads(PLAN)
    does = {"emit": "writes the new test file",
            "judge": "was only the new test file added, and do its assertions use the repo's real values?",
            "materialise": "calls `repo_change.materialise()` on emit.txt"}
    for node in payload["nodes"]:
        if node["id"] in does:
            node["does"] = does[node["id"]]
    plan = json.dumps(payload)
    source = plan_walkthrough.sources(plan, CONTRACT)
    assert (source["emit"], source["judge"], source["materialise"]) == ("plan", "plan", "fallback")
    steps = {re.match(r"- \d+\. (\S+)", s).group(1): s
             for s in plan_walkthrough.step_lines(plan, CONTRACT)}
    assert steps["emit"] == "- 4. emit (AI agent): writes the new test file → next: materialise"
    assert steps["judge"] == (
        "- 6. judge (check): was only the new test file added, and do its assertions use the "
        "repo's real values? → loop back to emit (at most 6) / honest exit / next: report")
    assert steps["materialise"].startswith(
        "- 5. materialise (code): applies emit's output to the worktree copy")


@pytest.mark.parametrize("text, problem", [
    ("writes the new test file", ""),
    ("runs `pytest`", "a backtick"),
    ("calls outcomes.record_claim(x)", "a call"),
    ("writes emit.txt", "a file name"),
    ("sets claim_holds", "a snake_case name"),
    ("uses repo.locate", "a dotted name"),
    ("", "it is empty"),
    ("word " * 40, f"it is longer than {plan_walkthrough.MAX_DOES} characters"),
])
def test_the_plain_line_check(text, problem):
    found = plan_walkthrough.plain_problem(text)
    assert (found == "") if not problem else (problem in found), found


def test_the_strategy_schema_asks_for_the_plain_line():
    assert '"does": "<what this step does, one short plain sentence' in create_ops.STRATEGY_SCHEMA


# ── what it won't do; success said once; nested inputs ───────────────────────────────


def test_what_it_wont_do_comes_from_the_plan(tmp_path):
    card = _card(tmp_path)
    wont = _paragraph(card, design_ops.WONT_DO_LABEL).splitlines()
    plan = json.loads(PLAN)
    # The plan's will_not, in order, each with its code names said in words.
    assert wont[1] == f"- {plan['will_not'][0]}"
    assert wont[2].startswith("- provide semantic verification that the test targets")
    assert wont[3].startswith("- bundle the user's invoicekit sample repo")
    # The asks that forbid something are in the ask mapping, not said twice.
    assert len(wont) == 1 + len(plan["will_not"])
    assert "- you asked:" not in card
    # A design's own Non-goals win over the plan's will_not.
    design = DESIGN.replace("## Tests", "## Non-goals\n\n- Fix the code\n\n## Tests", 1)
    wont = _paragraph(_card(tmp_path / "b", design=design), design_ops.WONT_DO_LABEL)
    assert wont.splitlines()[1] == "- Fix the code"
    assert plan["will_not"][0] not in wont


def test_the_success_check_is_said_once(tmp_path):
    card = _card(tmp_path)
    assert card.count("How success is checked:") == 1
    assert "Success check (from the plan)" not in card
    assert "; Strategy review: PASS" in card


def test_what_it_needs_is_plain_lines(tmp_path):
    needs = _paragraph(_card(tmp_path), "What it needs:")
    assert needs.splitlines()[1] == "- Libraries: none; Programs: git; Services: none"
    for code in ("ctx.knob", "input-copies", "repo_change.locate", "**"):
        assert code not in needs, code
    # Without a contract's takes (design mode) the inputs are one plain line.
    lines, _detail = design_ops.needs_lines(DESIGN, inputs_elsewhere=False)
    assert lines[-1] == (
        "- Inputs: the Python repository or plain folder containing the bug; path to a "
        "plain-text file describing the bug; optional path to a git diff-format patch that "
        "fixes the bug")


# ── plain takes and gives, outputs in words, readable phrases ────────────────────────


def test_takes_and_gives_are_plain_words(tmp_path):
    needs = _paragraph(_card(tmp_path), "What it needs:").splitlines()
    assert needs[2] == (
        "- Takes: Python repository or folder containing the bug; plain-text file describing "
        "the bug to reproduce; optionally inline bug description, path for the new test file "
        "relative to the repository root, git-diff patch that fixes the bug and how many "
        "test-writing attempts the agent may try")
    assert needs[3] == ("- Gives: run result with verdict, test file path, and claim status; "
                        "two-sentence explanation of what the test pins down; the new test "
                        "file as a git-apply patch")
    for code in ("`", "(folder)", "(text)", "bug_report"):
        assert code not in needs[2] + needs[3], code


def test_what_success_writes_is_said_in_words(tmp_path):
    success = _paragraph(_card(tmp_path), "How success is checked:").splitlines()
    assert success[1:] == [
        "- Writes: the new test as a patch; the test file itself; verdict and metadata; "
        "two-sentence explanation of what the test pins down"]
    assert "writes_test" not in "\n".join(success)


def test_the_needs_detail_is_cut_at_a_clause(tmp_path):
    technical = _paragraph(_card(tmp_path), design_ops.TECHNICAL_HEADING)
    needs = next(line for line in technical.splitlines() if line.startswith("- needs, as"))
    assert "…" not in needs
    assert needs.endswith("; writable copy")


@pytest.mark.parametrize("text, said", [
    ("reads the bug_report file to get the bug text (falls back)", "reads the bug report file to get the bug text"),
    ("repo_change.materialise_node() applies emit.txt to the copy, constrained by x", "applies emit's output to the copy"),
    ("if claim_holds is false, route to honest", ""),
    ("calls outcomes.not_reproducible(); writes result.json", ""),
    ("the agent writes the test file as a block in out.txt", "writes the test file"),
])
def test_a_notes_clause_is_made_readable_or_dropped(text, said):
    context = {"writers": {"emit.txt": "emit", "out.txt": "me"}, "knobs": {"bug_report"}}
    assert plan_walkthrough.readable(text, context, "me") == said


# ── plain asks and choices ───────────────────────────────────────────────────────────


def _plain_part(line: str) -> str:
    """A card line without the brief's quoted ask (the person's own words)."""
    return re.sub(r'^- "[^"]*" → ', "- ", line)


def test_the_asks_and_choices_carry_no_code_names(tmp_path):
    from refactory_dsh.plan_walkthrough import code_problem

    card = _card(tmp_path)
    for label in (design_ops.ASK_MAPPING_LABEL, "Choices made for you:", design_ops.WONT_DO_LABEL):
        for line in _paragraph(card, label).splitlines()[1:]:
            assert code_problem(_plain_part(line)) == "", line
    choices = _paragraph(card, "Choices made for you:").splitlines()[1:]
    # A name that cannot be said is never cut out mid-sentence: the item is reworded whole.
    assert choices[2] == "- A choice about the test file (details in Technical details)"
    assert choices[3] == "- A choice about package fixtures (details in Technical details)"
    assert choices[1] == "- The fix patch is optional"
    wont = _paragraph(card, design_ops.WONT_DO_LABEL).splitlines()[1:]
    assert "without a fix patch — a known limitation" in wont[1]
    assert wont[2] == "- bundle the user's invoicekit sample repo as a fixture"
    # A check's phrase keeps a verb.
    assert "a check confirms only the new test file was added;" in card


def test_the_originals_are_in_the_technical_details(tmp_path):
    technical = _paragraph(_card(tmp_path), design_ops.TECHNICAL_HEADING)
    asks = next(line for line in technical.splitlines() if line.startswith("- asks, as"))
    # The ask the card could not say plainly comes first, as the design maps it.
    assert asks.startswith('- asks, as the design maps them: "will pass once it\'s fixed" '
                           "→ `judge` with `fix_patch`: records AFTER, checks all_passed | ")
    assert asks.endswith("more in design.md")
    choices = next(line for line in technical.splitlines() if line.startswith("- choices and"))
    assert choices.startswith("- choices and limits, as the design words them: Test file defaults to "
                              "`tests/test_repro.py` | Package fixtures use `calc.py`")
    assert "`bug_report` is a file path, `bug` is a fallback" in choices


def test_a_designs_own_plain_words_win(tmp_path):
    design = DESIGN.replace(
        "| Ask (quoted from brief) | Design section | Test |\n|---|---|---|",
        "| Ask (quoted from brief) | Design section | Test | In plain words |\n|---|---|---|---|")
    design = design.replace(
        "| Smoke: test fails by assertion on today's code |",
        "| Smoke: test fails by assertion on today's code | the agent writes the test, and a "
        "check confirms it fails on today's code |")
    design = design.replace(
        "| Smoke: verdict.json records test run |",
        "| Smoke: verdict.json records test run | runs `pytest` |")
    design = design.replace(
        "- **`fix_patch` is optional.**",
        "- the fix patch is optional — in code: `fix_patch` knob, default empty. **x**")
    card = _card(tmp_path, design=design)
    asks = _paragraph(card, design_ops.ASK_MAPPING_LABEL)
    assert ('"writes a pytest test that fails right now because of the bug" → the agent '
            "writes the test, and a check confirms it fails on today's code; tested: yes "
            "(smoke)") in asks
    # A plain column with code in it falls back to the plan's words.
    assert ('"check its work by running the test against the current code" → a check '
            "confirms the generated pytest test") in asks
    assert "- the fix patch is optional\n" in _paragraph(card, "Choices made for you:") + "\n"


@pytest.mark.parametrize("cell, said", [
    ("Smoke: target=fixtures/c1/repo", "yes (smoke)"),
    ("Adversarial: judge rejects changes", "yes (adversarial)"),
    ("(verified structurally; fix_patch is optional)", "not tested"),
    ("", "not tested"),
    ("Empty input: refuses", "yes (empty input)"),
])
def test_how_an_ask_is_tested_in_a_word(cell, said):
    assert design_ops._tested(cell) == said


def test_the_design_prompt_asks_for_plain_words():
    from refactory_dsh import design_contract

    text = design_contract.prompt_contract(design_contract.PACKAGE_WORDING)
    assert "Test | In plain words |" in text
    assert "then ` — in code: ` and where it lives" in text
