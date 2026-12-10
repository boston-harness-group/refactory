"""Reader → file/section mapping for the human-first design document split.

design.md holds the human-first document (Summary through Tests, plus optional
sections).  design-spec.md holds the builder-only code spec (Graph, Files,
Knobs, Fixtures, Adversarial samples).  Each reader reads the file and section
it needs; this test verifies every reader's pointer is correct.
"""

from __future__ import annotations

import json

import pytest

from refactory_dsh import design_contract


# ── the mapping table ────────────────────────────────────────────────────────
#
#   Reader                           File             Section(s)
#   ─────────────────────────────    ──────────────   ──────────────────────────
#   gate_design_review               design.md        Changes (BUILD_SECTIONS)
#   gate_design_review (advisory)    design.md        Summary, Tests, Rule+sites
#   design_card (approval gate)      design.md        Summary, How it works,
#                                                     What the tool needs,
#                                                     Success check,
#                                                     Acceptance criteria,
#                                                     Decisions, Scope
#   delivery (PR body)               design.md        Summary, Changes,
#                                                     Rule+sites, Docs, Tests,
#                                                     Core, Behaviour changes
#   delivery (restore guard)         design.md        CONTRACT_SECTIONS
#   plan_step (changed paths)        design.md        Changes
#   report                           design.md        Summary (via parse)
#   builder (emit)                   design.md        full document
#   builder (emit, create mode)      design-spec.md   full document
#   design prompt                    —                prompt_contract() text
#   create design prompt             —                prompt_contract(PACKAGE)
#                                                     + builder_spec_contract()


# ── verify readers point at the correct file and section ──────────────────────


def test_gate_reads_changes_from_design_md():
    """gate_design_review blocks only on the Changes section in design.md."""
    assert design_contract.BUILD_SECTIONS == (design_contract.CHANGES,)
    text = "# T\n\n## Summary\n\nS.\n\n## Changes\n\n- tool.py\n\n## Tests\n\n- t\n"
    assert design_contract.missing_sections(text) == []
    text_no_changes = text.replace("## Changes", "## Notes")
    assert design_contract.missing_sections(text_no_changes) == ["Changes"]


def test_card_reads_human_sections_from_design_md():
    """design_card shows sections 1-7 from design.md as-is (gate_visible_text)."""
    from refactory_dsh.design_ops import design_card

    design = (
        "# Title\n\n"
        "## Summary\n\nA tool.\n\n"
        "## How it works\n\n┌─┐\n│A│\n└─┘\n\n"
        "## What the tool needs\n\nnone.\n\n"
        "## Acceptance criteria\n\n- works\n\n"
        "## Decisions for you\n\n- chose X\n\n"
        "## Scope\n\n- not Y\n\n"
        "## Changes\n\n- tool.py\n\n"
        "## Tests\n\n- test_tool\n"
    )
    facts = {"design_review_attempts_used": 1,
             "design_review_findings": "",
             "design_review_advisory": "", "design_review_blocking": ""}
    card = design_card(facts, design)
    assert "# Title" in card
    assert "## Summary" in card
    assert "A tool." in card
    assert "## How it works" in card
    assert "## What the tool needs" in card
    assert "## Acceptance criteria" in card
    assert "## Decisions for you" in card
    assert "## Scope" in card
    assert "## Changes" not in card
    assert "## Tests" not in card
    assert "Technical details: design-spec.md in the run folder." in card


def test_card_reads_numbered_sections():
    """design_card reads numbered sections (## 1. Summary) as-is."""
    from refactory_dsh.design_ops import design_card

    design = (
        "# Title\n\n"
        "## 1. Summary\n\nA numbered tool.\n\n"
        "## 2. How it works\n\nSteps.\n\n"
        "## 3. Requirements\n\n| Needs | What |\n|---|---|\n| Libraries | none |\n\n"
        "## 4. Acceptance criteria and your requests\n\n| You asked | How |\n\n"
        "## 5. Decisions for you\n\n1. A question?\n\n"
        "## 6. Scope\n\nWon't do: nothing.\n\n"
        "## Changes\n\n- tool.py\n\n"
        "## Tests\n\n- test_tool\n"
    )
    facts = {"design_review_attempts_used": 1,
             "design_review_findings": "",
             "design_review_advisory": "", "design_review_blocking": ""}
    card = design_card(facts, design)
    assert "## 1. Summary" in card
    assert "A numbered tool." in card
    assert "## 2. How it works" in card
    assert "## 3. Requirements" in card
    assert "## 4. Acceptance criteria" in card
    assert "## 5. Decisions for you" in card
    assert "## 6. Scope" in card
    assert "## Changes" not in card
    assert "Technical details: design-spec.md in the run folder." in card


def test_delivery_reads_summary_changes_from_design_md():
    """delivery.describe_changes reads Changes and Rule+sites from design.md."""
    parsed = design_contract.parse(
        "# T\n\n## Summary\n\nFix it.\n\n"
        "## Rule and sites\n\n- `a.py:1` — **[changed]**\n\n"
        "## Changes\n\n- a.py\n\n## Tests\n\n- t\n",
        "run"
    )
    assert parsed.summary == "Fix it."
    assert parsed.changes == ["a.py"]
    assert len(parsed.rule_sites) == 1
    assert parsed.rule_sites[0]["status"] == "changed"


def test_plan_step_reads_changes_from_design_md():
    """plan_step.changed_paths reads ## Changes from design.md."""
    paths = design_contract.changed_paths(
        "# T\n\n## Summary\n\nS.\n\n## Changes\n\n- `tool.py` — the tool\n"
        "- `ops.py` — the ops\n\n## Tests\n\n- t\n"
    )
    assert paths == ["tool.py", "ops.py"]


def test_builder_reads_design_spec_in_create_mode():
    """create mode's builder (CREATE_EMIT_READS) reads design-spec.md."""
    from refactory_dsh.create import CREATE_EMIT_READS

    assert design_contract.BUILDER_SPEC in CREATE_EMIT_READS


def test_builder_does_not_read_design_spec_in_design_mode():
    """design mode's builder (DESIGN_EMIT_READS) does not read design-spec.md."""
    from refactory_dsh.build_loop import DESIGN_EMIT_READS

    assert design_contract.BUILDER_SPEC not in DESIGN_EMIT_READS
    assert "design.md" in DESIGN_EMIT_READS


def test_design_prompt_carries_human_first_template():
    """The design prompt includes prompt_contract() for the human-first document."""
    text = design_contract.prompt_contract()
    assert "HUMAN-FIRST" in text
    for section in ("1. Summary", "2. How it works", "3. Requirements",
                    "4. Acceptance criteria and your requests",
                    "5. Decisions for you", "6. Scope",
                    "7. Review results", "Changes", "Tests",
                    "8. Technical details"):
        assert f"## {section}" in text, f"missing ## {section}"


def test_create_prompt_carries_builder_spec_contract():
    """Create mode's design layout includes builder_spec_contract()."""
    spec = design_contract.builder_spec_contract()
    assert "BUILDER-ONLY" in spec
    for section in ("Graph", "Files", "Knobs", "Fixtures", "Adversarial samples"):
        assert f"## {section}" in spec, f"missing ## {section} in builder spec"


def test_create_design_node_writes_both_files():
    """Create mode's design node declares writes for both design.md and design-spec.md."""
    from refactory_dsh.create import CreateMode

    graph = CreateMode().build()
    design_node = graph.nodes["design"]
    assert "design.md" in design_node.writes
    assert design_contract.BUILDER_SPEC in design_node.writes


def test_design_mode_design_node_writes_only_design_md():
    """Design mode's design node writes only design.md, not design-spec.md."""
    from refactory_dsh.design import DesignMode

    graph = DesignMode().build()
    design_node = graph.nodes["design"]
    assert "design.md" in design_node.writes
    assert design_contract.BUILDER_SPEC not in design_node.writes


def test_contract_sections_stay_in_design_md():
    """CONTRACT_SECTIONS (Summary, Changes) are in design.md, not moved out."""
    assert design_contract.CONTRACT_SECTIONS == (
        design_contract.SUMMARY, design_contract.CHANGES)


def test_required_sections_in_design_md():
    """REQUIRED_SECTIONS are all in design.md."""
    assert design_contract.REQUIRED_SECTIONS == (
        design_contract.SUMMARY, design_contract.NEEDS,
        design_contract.CHANGES, design_contract.TESTS)


def test_requirements_alias_for_needs():
    """'## 3. Requirements' satisfies the NEEDS required section check."""
    text = ("# T\n\n## 1. Summary\n\nS.\n\n"
            "## 3. Requirements\n\n| Needs | What |\n\n"
            "## Changes\n\n- tool.py\n\n## Tests\n\n- t\n")
    assert design_contract.missing_sections(
        text, design_contract.REQUIRED_SECTIONS) == []


def test_acceptance_criteria_alias():
    """'## 4. Acceptance criteria and your requests' matches 'Acceptance criteria'."""
    text = ("# T\n\n## 4. Acceptance criteria and your requests\n\n"
            "| You asked | How |\n")
    assert design_contract.has_non_empty_section(text, "Acceptance criteria")


def test_approval_footer_shows_approve_change_ask_stop():
    """The gate_strategy notes render the §2.3 approval footer with the four choices."""
    from types import SimpleNamespace
    from refactory_dsh.nn.executor import render
    from refactory_dsh.create import CreateMode

    notes = CreateMode().build().nodes["gate_strategy"].notes
    facts = {"design_card": "# Title\n\n## Summary\n\ntest",
             "delivery": "it is built and installed",
             "decisions_count": "2 (section 5)",
             "change_budget": "3"}
    rendered = render(notes, SimpleNamespace(knobs={}, facts=facts))
    assert "approve        build it as designed" in rendered
    assert "change ..." in rendered
    assert "(3 left)" in rendered
    assert "ask ..." in rendered
    assert "stop           end the run" in rendered
    assert "Decisions waiting: 2 (section 5)" in rendered
    assert "Your approval. Nothing is built until you answer." in rendered


def test_decisions_count_fact_set_by_gate():
    """gate_design_review sets the decisions_count fact from the design."""
    from test_design_contract_extensions import FakeCtx
    from refactory_dsh.design_ops import gate_design_review

    design = (
        "# Title\n\n## Summary\n\nA tool.\n\n"
        "## What the tool needs\n\nnone.\n\n"
        "## Decisions for you\n\n"
        "1. **Question one?**\n   a) Yes (recommended)  b) No\n"
        "2. **Question two?**\n   a) A  b) B (recommended)\n\n"
        "## Changes\n\n- tool.py\n\n"
        "## Tests\n\n- test_tool\n"
    )
    ctx = FakeCtx(
        files={"design.md": design,
               "brief.json": '{"brief": "a tool"}'},
        facts={"name": "test", "has_pitfalls_step": False,
               "research_scope": "full", "source": ""})
    gate_design_review(ctx)
    assert ctx.facts["decisions_count"] == "2 (section 5)"


def test_proceed_reloop_halt_still_accepted():
    """proceed, reloop and halt are still valid gate_strategy verdicts (back-compat)."""
    from refactory_dsh.reply import APPROVE, SEND_BACK
    assert APPROVE == "proceed"
    assert SEND_BACK == "reloop"
