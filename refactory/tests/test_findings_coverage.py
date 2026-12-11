"""Tests for finding coverage: research and perspective findings must be
addressed or set aside in the design.

Each test fails without the corresponding production change.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import nn
from refactory_dsh.nn import Verdict
from test_pitfalls import _contract
from tests_support import (
    DESIGN_ANSWER,
    DESIGN_DOC_ANSWER,
    FakeModel,
    PITFALLS_ANSWER,
    RESEARCH_ANSWER,
    REVIEW_ANSWERS,
    prompts_of,
    render,
    strategy_answer,
)


# ── gate integration tests (1–4) ──────────────────────────────────────────

#: A design run plans its delivery by asking gh for its login, so it asks the fake (dm-271).
pytestmark = pytest.mark.usefixtures("fake_gh")


def test_gate_records_an_uncited_research_finding_without_listing_it(tmp_path):
    """1: A finding in a research file, missing from the design, fails the gate."""
    ctx = nn.RunContext(tmp_path)
    ctx.facts.update({
        'source': str(tmp_path),
        'design_review_attempts_used': 0,
        'has_pitfalls_step': False,
    })
    ctx._declared_reads = ('reviews/design-review.md', 'design.md', 'brief.json',
                            'research/')
    (tmp_path / 'reviews').mkdir(parents=True, exist_ok=True)
    ctx.write_text('reviews/design-review.md',
                   'All confirmed.\n\nVERDICT: PASS\n')
    (tmp_path / 'research').mkdir(exist_ok=True)
    (tmp_path / 'research' / 'foo.md').write_text(
        '### FND-foo-1 \u2014 lowering op-name strings\n\n# Foo\n\nDetails.\n')
    ctx.write_text('design.md', _contract(
        body='## Research and perspective findings\n\n(empty)'))
    ctx.write_json('brief.json', {'name': 'x', 'brief': 'do a thing'})
    import refactory_dsh.design_ops as ops
    verdict = ops.gate_design_review(ctx)
    # A design cites only the findings that change a decision: an uncited one is
    # recorded for the reviewer, never listed at the gate or sent back.
    assert verdict == 'proceed'
    assert 'FND-foo-1: MISSING' in ctx.facts['finding_coverage']
    assert 'FND-foo-1' not in ctx.facts['design_review_advisory']
    assert 'FND-foo-1' not in ctx.facts['design_review_findings']


def test_gate_records_an_uncited_perspective_finding_without_listing_it(tmp_path):
    """2: A finding in a perspective file, missing from the design, fails."""
    ctx = nn.RunContext(tmp_path)
    ctx.facts.update({
        'source': str(tmp_path),
        'design_review_attempts_used': 0,
        'has_pitfalls_step': False,
    })
    ctx._declared_reads = ('reviews/design-review.md', 'design.md', 'brief.json',
                            'strategy/')
    (tmp_path / 'reviews').mkdir(parents=True, exist_ok=True)
    ctx.write_text('reviews/design-review.md',
                   'All confirmed.\n\nVERDICT: PASS\n')
    (tmp_path / 'strategy').mkdir(exist_ok=True)
    (tmp_path / 'strategy' / 'bar.md').write_text(
        '### FND-bar-1 \u2014 refactory_packages must be walked\n\n'
        '# Bar\n\nDetails.\n')
    ctx.write_text('design.md', _contract(
        body='## Research and perspective findings\n\n(empty)'))
    ctx.write_json('brief.json', {'name': 'x', 'brief': 'do a thing'})
    import refactory_dsh.design_ops as ops
    verdict = ops.gate_design_review(ctx)
    assert verdict == 'proceed'
    assert 'FND-bar-1: MISSING' in ctx.facts['finding_coverage']
    assert 'FND-bar-1' not in ctx.facts['design_review_advisory']


def test_gate_passes_when_finding_set_aside(tmp_path):
    """3: A finding set aside with a reason passes."""
    ctx = nn.RunContext(tmp_path)
    ctx.facts.update({
        'source': str(tmp_path),
        'design_review_attempts_used': 0,
        'has_pitfalls_step': False,
    })
    ctx._declared_reads = ('reviews/design-review.md', 'design.md', 'brief.json',
                            'research/')
    (tmp_path / 'reviews').mkdir(parents=True, exist_ok=True)
    ctx.write_text('reviews/design-review.md',
                   'All confirmed.\n\nVERDICT: PASS\n')
    (tmp_path / 'research').mkdir(exist_ok=True)
    (tmp_path / 'research' / 'foo.md').write_text(
        '### FND-foo-1 \u2014 some finding\n\n# Foo\n\nDetails.\n')
    ctx.write_text('design.md', _contract(
        body='## Research and perspective findings\n\n'
             '- FND-foo-1: [set-aside: not relevant to this change]'))
    ctx.write_json('brief.json', {'name': 'x', 'brief': 'do a thing'})
    import refactory_dsh.design_ops as ops
    result = ops.gate_design_review(ctx)
    assert result == 'proceed'
    assert 'set aside' in ctx.facts.get('finding_coverage', '')


def test_dropped_finding_still_reaches_coverage(tmp_path):
    """4: A finding dropped by the summary still blocks the design."""
    ctx = nn.RunContext(tmp_path)
    ctx.facts.update({
        'source': str(tmp_path),
        'design_review_attempts_used': 0,
        'has_pitfalls_step': False,
    })
    ctx._declared_reads = ('reviews/design-review.md', 'design.md', 'brief.json',
                            'research/')
    (tmp_path / 'reviews').mkdir(parents=True, exist_ok=True)
    ctx.write_text('reviews/design-review.md',
                   'All confirmed.\n\nVERDICT: PASS\n')
    (tmp_path / 'research').mkdir(exist_ok=True)
    (tmp_path / 'research' / 'foo.md').write_text(
        '### FND-foo-1 \u2014 finding A\n\n# Foo\n\nDetails.\n')
    (tmp_path / 'research' / 'bar.md').write_text(
        '### FND-bar-1 \u2014 finding B\n\n# Bar\n\nDetails.\n')
    # The design addresses foo but not bar (summary dropped bar)
    ctx.write_text('design.md', _contract(
        body='## Research and perspective findings\n\n'
             '- FND-foo-1: addressed at `file.py:1`'))
    ctx.write_json('brief.json', {'name': 'x', 'brief': 'do a thing'})
    import refactory_dsh.design_ops as ops
    verdict = ops.gate_design_review(ctx)
    assert verdict == 'proceed'
    assert 'FND-bar-1: MISSING' in ctx.facts['finding_coverage']
    assert 'FND-foo-1: addressed' in ctx.facts['finding_coverage']


# ── unit tests: finding_coverage (5–10) ────────────────────────────────────

def test_bare_id_without_site_is_not_addressed():
    """5: A bare id with no site or heading is missing."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n- FND-foo-1\n')
    findings = [{'id': 'FND-foo-1', 'source_file': 'research/foo.md',
                 'text': 'a finding'}]
    _, _, missing = finding_coverage(design, findings)
    assert 'FND-foo-1' in missing


def test_id_at_site_is_addressed():
    """6: An id with a valid site reference is addressed."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '- FND-foo-1: addressed at `file.py:1`\n')
    findings = [{'id': 'FND-foo-1', 'source_file': 'research/foo.md',
                 'text': 'a finding'}]
    addressed, _, _ = finding_coverage(design, findings)
    assert 'FND-foo-1' in addressed


def test_id_at_heading_is_addressed():
    """7: An id with a § heading reference is addressed."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '- FND-foo-1: § Changes\n')
    findings = [{'id': 'FND-foo-1', 'source_file': 'research/foo.md',
                 'text': 'a finding'}]
    addressed, _, _ = finding_coverage(design, findings)
    assert 'FND-foo-1' in addressed


def test_id_at_a_place_in_a_section_is_addressed():
    """A § reference may say where in the section, and may name a subsection."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='### Sentence insertion\n\nInsert it.\n\n'
             '## Research and perspective findings\n\n'
             '- FND-foo-1: § Changes item 3\n'
             '- FND-foo-2: § Sentence insertion, relative link path\n')
    findings = [{'id': f'FND-foo-{n}', 'source_file': 'research/foo.md',
                 'text': 'a finding'} for n in (1, 2)]
    addressed, _, _ = finding_coverage(design, findings)
    assert addressed == ['FND-foo-1', 'FND-foo-2']


def test_finding_coverage_set_aside():
    """8: A set-aside marker is recognised."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '- FND-foo-1: [set-aside: reason]\n')
    findings = [{'id': 'FND-foo-1', 'source_file': 'research/foo.md',
                 'text': 'a finding'}]
    _, set_aside, _ = finding_coverage(design, findings)
    assert 'FND-foo-1' in set_aside


def test_finding_coverage_missing():
    """9: A finding not in the section is missing."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n(nothing here)\n')
    findings = [{'id': 'FND-foo-1', 'source_file': 'research/foo.md',
                 'text': 'a finding'}]
    _, _, missing = finding_coverage(design, findings)
    assert 'FND-foo-1' in missing


def test_full_id_equality_matching():
    """10: FND-foo-10 does not satisfy FND-foo-1."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '- FND-foo-10: addressed at `file.py:1`\n')
    findings = [
        {'id': 'FND-foo-1', 'source_file': 'research/foo.md', 'text': 'first'},
        {'id': 'FND-foo-10', 'source_file': 'research/foo.md', 'text': 'tenth'}]
    addressed, _, missing = finding_coverage(design, findings)
    assert 'FND-foo-1' in missing
    assert 'FND-foo-10' in addressed


# ── unit tests: collect_findings and definitions (11–17) ───────────────────

def test_collect_findings_dashed_slugs(tmp_path):
    """11: Slugs with dashes (api-surface, adversarial-gaps, step-2) parse."""
    from refactory_dsh.findings_coverage import collect_findings
    (tmp_path / 'research').mkdir()
    (tmp_path / 'research' / 'api-surface.md').write_text(
        '### FND-api-surface-1 \u2014 first finding\n')
    (tmp_path / 'strategy').mkdir()
    (tmp_path / 'strategy' / 'adversarial-gaps.md').write_text(
        '### FND-adversarial-gaps-1 \u2014 a gap\n')
    (tmp_path / 'research' / 'step-2.md').write_text(
        '### FND-step-2-3 \u2014 third finding of step-2\n')
    findings, blocking = collect_findings(tmp_path, ['research/', 'strategy/'])
    ids = {f['id']: f for f in findings}
    assert 'FND-api-surface-1' in ids
    assert ids['FND-api-surface-1']['slug'] == 'api-surface'
    assert 'FND-adversarial-gaps-1' in ids
    assert ids['FND-adversarial-gaps-1']['slug'] == 'adversarial-gaps'
    assert 'FND-step-2-3' in ids
    assert ids['FND-step-2-3']['slug'] == 'step-2'
    assert not blocking


def test_research_problems_name_files_with_no_ids(tmp_path):
    """12: a research file with no FND ids is a research problem (advice at design's
    research gate, which create uses too)."""
    from refactory_dsh import create_ops
    workdir = tmp_path / 'run'
    workdir.mkdir()
    entries = [{'focus': 'question', 'slug': 'foo', 'finding': 'an answer'}]
    (workdir / 'research-plan.json').write_text(json.dumps(entries))
    (workdir / 'research').mkdir()
    (workdir / 'research' / 'foo.md').write_text(
        '# Question\n\nAn answer with no ids.\n')
    facts: dict[str, Any] = {
        'research_scope': 'scoped', 'research_attempts_used': 0}
    ctx = type('Ctx', (), {
        'workdir': workdir,
        'knob': lambda self, name, default='': default,
        'read_text': lambda self, name: (workdir / name).read_text()
            if (workdir / name).exists() else '',
        'exists': lambda self, name: (workdir / name).exists(),
        'write_text': lambda self, name, text: (workdir / name).write_text(text),
        'set_fact': lambda self, name, value: facts.update({name: value}),
        'facts': facts,
    })()
    problems = create_ops.research_problems(
        ctx, (workdir / 'research-plan.json').read_text(), 'scoped')
    assert any('no FND' in p or 'finding ids' in p for p in problems)


def test_file_with_no_ids_becomes_path_finding(tmp_path):
    """13: A strategy file with no ids becomes a finding whose id is its path."""
    from refactory_dsh.findings_coverage import collect_findings
    (tmp_path / 'strategy').mkdir()
    (tmp_path / 'strategy' / 'bar.md').write_text(
        '# A strategy file\n\nNo ids here.\n')
    findings, blocking = collect_findings(tmp_path, ['strategy/'])
    assert len(findings) == 1
    assert findings[0]['id'] == 'strategy/bar.md'


def test_slug_mismatch_is_blocking(tmp_path):
    """14: An id whose slug does not match its file is blocking."""
    from refactory_dsh.findings_coverage import collect_findings
    (tmp_path / 'research').mkdir()
    (tmp_path / 'research' / 'foo.md').write_text(
        '### FND-bar-1 \u2014 something\n')
    findings, blocking = collect_findings(tmp_path, ['research/'])
    assert any('slug' in p and 'bar' in p for p in blocking)


def test_slug_mismatches_are_grouped_per_file(tmp_path):
    """A file whose ids carry another slug is one problem with the count and an example id,
    in collecting the findings and in create's research check, not one line per id (a real
    run got 100 identical lines)."""
    from refactory_dsh import create_ops
    from refactory_dsh.findings_coverage import collect_findings
    (tmp_path / 'research').mkdir()
    (tmp_path / 'research' / 'foo.md').write_text(
        ''.join(f'### FND-bar-{n} — finding {n}\n' for n in range(1, 101))
        + '### FND-foo-101 — a right one\n')
    _findings, blocking = collect_findings(tmp_path, ['research/'])
    slug_lines = [p for p in blocking if 'slug' in p]
    assert slug_lines == ["research/foo.md has 100 id(s) whose slug is not the file's slug "
                          "'foo' (slug 'bar'; for example FND-bar-1)"]

    ctx = nn.RunContext(tmp_path)
    plan = json.dumps([{'focus': f'q{n}', 'slug': slug, 'finding': 'an answer'}
                       for n, slug in enumerate(('foo', 'baz', 'qux'))])
    for slug in ('baz', 'qux'):
        (tmp_path / 'research' / f'{slug}.md').write_text(f'### FND-{slug}-1 — fine\n')
    problems = [p for p in create_ops.research_problems(ctx, plan, 'full') if 'slug' in p]
    assert problems == ["foo: research/foo.md has 100 id(s) whose slug is not the file's "
                        "slug 'foo' (slug 'bar'; for example FND-bar-1)"]


def test_duplicate_id_is_blocking(tmp_path):
    """15: Duplicate ids are blocking."""
    from refactory_dsh.findings_coverage import collect_findings
    (tmp_path / 'research').mkdir()
    (tmp_path / 'research' / 'foo.md').write_text(
        '### FND-foo-1 \u2014 first\n### FND-foo-1 \u2014 second\n')
    findings, blocking = collect_findings(tmp_path, ['research/'])
    assert any('duplicate' in p.lower() and 'FND-foo-1' in p for p in blocking)


def test_definition_vs_reference(tmp_path):
    """16: A mid-line reference is not a definition (no slug check)."""
    from refactory_dsh.findings_coverage import collect_findings
    (tmp_path / 'strategy').mkdir()
    (tmp_path / 'strategy' / 'adversarial-gaps.md').write_text(
        '### FND-adversarial-gaps-1 \u2014 a gap\n\n'
        'see FND-api-surface-1 from the research\n')
    findings, blocking = collect_findings(tmp_path, ['strategy/'])
    ids = {f['id'] for f in findings}
    assert 'FND-adversarial-gaps-1' in ids
    # No slug mismatch for the mid-line reference
    assert not any('api-surface' in p and 'slug' in p for p in blocking)


def test_definitions_with_markdown_decoration():
    """17: A bulleted bold definition is parsed."""
    from refactory_dsh.findings_coverage import definitions
    defs = definitions('- **FND-api-1** \u2014 bulleted finding\n')
    assert len(defs) == 1
    assert defs[0][0] == 'FND-api-1'


# ── scripted run tests (18–20) ────────────────────────────────────────────

def test_scripted_design_run_dropped_finding(tmp_path):
    """18: A finding dropped by the summary still reaches the coverage check, which
    records it for the reviewer instead of sending the design back."""
    from refactory_dsh.design import DesignMode

    answers = [
        RESEARCH_ANSWER,
        "one plan",
        DESIGN_DOC_ANSWER,      # does not mention FND-extra-1
        render({"tool.py": "print('built')\n"}),
        *REVIEW_ANSWERS[:2],

        REVIEW_ANSWERS[2]]
    model = FakeModel(answers)
    model._write_extra_research = True

    result = DesignMode().run(
        tmp_path / "run",
        model=model,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "my_tool", "brief": "a tool", "check": "python tool.py"},
    )
    assert result.exit_ok, result.error

    # One design round: the uncovered finding did not send the design back.
    design_prompts = [
        p for p in model.prompts if 'What the design checks found' in p
    ]
    assert len(design_prompts) == 1
    assert 'FND-extra-1: MISSING' in result.facts['finding_coverage']
    assert 'FND-extra-1' not in result.facts['design_review_advisory']
    assert result.facts['design_review_status'].startswith('Design review: PASS')


def test_scripted_create_run_finding_coverage(tmp_path, monkeypatch):
    """19: A create run whose strategy drops a finding is not sent back for it (C34):
    one strategy pass reaches the person's gate, whose card lists the finding as an
    advisory, as design's card lists what its research gate let through."""
    project = tmp_path / "project"  # a create run refuses refactory's checkout (C1)
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    from refactory_dsh.create import CreateConfig, CreateMode, create

    def bad_strategy(name: str) -> str:
        ops = f"refactory_packages.{name}.ops"
        return json.dumps({
            "considered": [
                {"approach": "count up", "why_not": ""},
                {"approach": "compute", "why_not": "too complex"}],
            "chosen": "count up",
            "why": "simplest",
            "will_not": ["threads"],
            "closest_existing": "circle_packing/adaptive",
            "knobs": [{"name": "target", "kind": "int", "default": 3,
                        "lo": 1, "hi": 9, "description": "where to stop"}],
            "nodes": [
                {"id": "start", "kind": "op", "call": f"{ops}:start",
                 "writes": ["state.json"], "produces": ["value"],
                 "knobs": ["target"]},
                {"id": "step", "kind": "op", "call": f"{ops}:step",
                 "reads": ["state.json"], "writes": ["state.json"],
                 "produces": ["value"]},
                {"id": "check", "kind": "gate", "evaluator": f"{ops}:check",
                 "reads": ["state.json"], "produces": ["done"],
                 "max_iterations": 20},
                {"id": "finish", "kind": "op", "call": f"{ops}:finish",
                 "reads": ["state.json"], "writes": ["best.json"],
                 "produces": ["best"]}],
            "edges": [
                {"source": "start", "target": "step"},
                {"source": "step", "target": "check"},
                {"source": "check", "target": "step", "condition": "retry"},
                {"source": "check", "target": "finish", "condition": "proceed"}],
            "start": "start",
            "score": "best",
            "findings": {
                # Deliberately drop FND-api-surface-1
                "FND-existing-modes-1": "step node handles existing modes",
                "FND-acceptance-1": "check node handles acceptance",
                "FND-simplest-1": "step node handles simplest",
                "FND-criteria-1": "check node handles criteria",
            },
        })

    name = "test_pkg"
    answers = [
        RESEARCH_ANSWER,
        bad_strategy(name),   # the one strategy pass — drops FND-api-surface-1
        DESIGN_ANSWER]
    model = FakeModel(answers)

    result = create(
        CreateConfig(
            name=name,
            brief="count to a target and score how close",
            single_shot=True,
            workdir=tmp_path / "create",
        ),
        client=model,
    )

    # No verdict was given, so the run stops at the person's gate, not at the review.
    assert result.gate_stop == "gate_strategy", result.error
    strategy_prompts = prompts_of(model.prompts, CreateMode().build(), "synthesize_strategy")
    assert len(strategy_prompts) == 1, "an unmapped finding cost a strategy pass"

    review_text = (tmp_path / "create" / "strategy-review.txt").read_text()
    assert review_text.startswith("ok\n") and 'FND-api-surface-1' in review_text

    from refactory_dsh.nn.executor import RunContext, render
    workdir = tmp_path / "create"
    ctx = RunContext(workdir)
    ctx.facts = json.loads((workdir / "facts.json").read_text())
    question = render(CreateMode().build().nodes["gate_strategy"].notes, ctx)
    # Design's card, after the design (C36-3): the summary, both reviews, the advisory.
    assert "counts up to a target" in question, question
    assert "| Design review | passed | nothing blocks the build |" in question
    assert "design-spec.md in the run folder" in question
    assert "| Notes |" in question
    assert "Your approval. Nothing is built until you answer." in question


def _create_review_ctx(tmp_path, findings: dict, *, considered: int = 2, unwired: bool = False):
    """A create review gate's context: one research finding and one perspective finding
    on disk, and a strategy whose ``findings`` field maps them as *findings* says. With
    *unwired*, an agent node needs a fact no earlier step produces (V15, a wiring problem)."""
    ctx = nn.RunContext(tmp_path, facts={"name": "x", "requires_input": ""})
    ctx._declared_reads = ("strategy.json", "brief.json", "research/", "strategy/")
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "api.md").write_text("### FND-api-1 \u2014 the API is nn.Mode\n")
    (tmp_path / "strategy").mkdir()
    (tmp_path / "strategy" / "simple.md").write_text("### FND-simple-1 \u2014 one node will do\n")
    ctx.write_json("brief.json", {"name": "x", "brief": "analyse plates", "requires_input": []})
    ctx.write_text("strategy.json", json.dumps({
        "considered": [{"approach": f"a{n}", "why_not": ""} for n in range(considered)],
        "chosen": "a0", "why": "simpler", "will_not": [], "closest_existing": "none",
        "knobs": [{"name": "input_dir", "kind": "str", "default": "",
                   "description": "folder of CSVs"}],
        "nodes": [{"id": "analyse", "kind": "op", "call": "ops:analyse",
                   "knobs": ["input_dir"], "writes": ["report.json"], "produces": ["rows"]},
                  *([{"id": "explain", "kind": "agent", "prompt_template": "Explain {{plan_notes}}",
                      "writes": ["explain.md"], "produces": ["explanation"]}] if unwired else [])],
        "edges": [{"source": "analyse", "target": "explain"}] if unwired else [],
        "start": "analyse", "score": "rows",
        "findings": findings,
    }))
    return ctx


#: The wiring problem `_create_review_ctx(unwired=True)` has (V15): a real gap, which
#: no node of the strategy produces (C46: only a platform op's own output is declared in code).
UNWIRED = "- V15 [explain]: needs {{plan_notes}}"


def _card(facts: dict) -> list[str]:
    """Design's card status (`design_review_status`) once a design review has passed,
    with the create facts *facts* (C36-3)."""
    from refactory_dsh.design_ops import design_review_status
    return design_review_status({"design_review_attempts_used": 1,
                                 "design_review_findings": "(none: nothing blocks the build)",
                                 "design_review_blocking": "", **facts}).splitlines()


@pytest.mark.parametrize("findings", [
    {},                                                     # c1_1129_2130: none mapped
    {"FND-api-1": "the API is used as documented",          # d2_1130_0244: free text
     "FND-simple-1": "we keep it simple"}])
def test_create_review_lists_unmapped_findings_on_the_card_instead_of_relooping(
        tmp_path, findings):
    """C34: a strategy whose findings are unmapped, or mapped in free text rather than to a
    node, a knob or ``[set-aside: reason]``, proceeds on its first pass; the person's card
    lists each finding as a ``research:`` advisory, as design's card does."""
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, findings)
    assert create_ops.review_design(ctx) == "proceed"
    assert "design_attempts_used" not in ctx.facts
    assert ctx.facts["design_review"] == "(the intended design is coherent)"
    assert "FND-api-1: MISSING" in ctx.facts["finding_coverage"]
    lines = _card(ctx.facts)
    assert lines[:4] == ["Design review: PASS", "Strategy review: PASS",
                         "Success check: none declared; the built mode's verifier will judge its output against the brief alone", "Other advisories: 2"]
    # One line per source, short (C42); strategy-review.txt lists each finding.
    assert lines[4] == ("- research: 1 finding not mapped to a node or knob, nor set aside "
                        "(FND-api-1; strategy-review.txt lists each)")
    # Labelled by source: FND-simple-1 is a perspective's (strategy/simple.md).
    assert lines[5] == ("- perspective: 1 finding not mapped to a node or knob, nor set aside "
                        "(FND-simple-1; strategy-review.txt lists each)")
    assert "FND-api-1" in ctx.read_text("strategy-review.txt")


def test_create_review_card_has_no_advisories_when_every_finding_is_mapped(tmp_path):
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, {"FND-api-1": "analyse",
                                        "FND-simple-1": "[set-aside: out of scope]"})
    assert create_ops.review_design(ctx) == "proceed"
    assert _card(ctx.facts) == ["Design review: PASS", "Strategy review: PASS", "Success check: none declared; the built mode's verifier will judge its output against the brief alone"]


def test_create_review_still_reloops_a_wiring_problem(tmp_path):
    """C42: the graph validator is a code check and stays binding: a V-rule problem sends
    the strategy back (once by default), and only the problems are the reason; the
    unmapped findings ride along as advisory for the rewrite."""
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, {}, unwired=True)
    # C46: first one small repair; it answered the strategy unchanged, so the send-back.
    assert create_ops.review_design(ctx) == "repair"
    verdict = create_ops.review_design(ctx)
    assert verdict == "reloop"
    assert verdict.reason.startswith(UNWIRED)
    assert ctx.facts["design_attempts_used"] == 1
    assert ctx.facts["strategy_review_status"] == ""
    feedback = ctx.facts["design_review"]
    assert feedback.startswith(verdict.reason + "\n\n## Advisory")
    assert "FND-api-1" in feedback and "FND-api-1" in ctx.read_text("strategy-review.txt")
    # Out of its one send-back, it goes on, FAIL on the card.
    assert create_ops.review_design(ctx) == "proceed"
    assert _card(ctx.facts)[1:3] == ["Strategy review: FAIL, 1 unresolved",
                                     _card(ctx.facts)[2]]
    assert _card(ctx.facts)[2].startswith(UNWIRED)


def test_a_form_problem_goes_on_the_card_and_is_not_sent_back_by_default(tmp_path):
    """C42, the owner: reviews before the gate advise. A form problem (one approach
    considered) goes on at once, FAIL on the card; the knob raised sends it back again."""
    from refactory_dsh import create_ops

    problem = "- only 1 approach was considered; a choice needs at least two"
    ctx = _create_review_ctx(tmp_path, {}, considered=1)
    assert create_ops.review_design(ctx) == "proceed"
    assert "design_attempts_used" not in ctx.facts
    lines = _card(ctx.facts)
    assert lines[:5] == ["Design review: PASS", "Strategy review: FAIL, 1 unresolved", problem,
                         "Success check: none declared; the built mode's verifier will judge its output against the brief alone",
                         "Other advisories: 2"]
    raised = _create_review_ctx(tmp_path / "raised", {}, considered=1)
    raised.knobs["design_attempts"] = 1
    assert [create_ops.review_design(raised) for _ in range(2)] == ["reloop", "proceed"]
    assert raised.facts["strategy_review_status"] == ("Strategy review: FAIL, 1 unresolved\n" + problem
                                                      + "\nSuccess check: none declared; the built mode's verifier will judge its output against the brief alone")


def test_create_review_allows_two_sends_back_when_asked(tmp_path):
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, {}, considered=1)
    ctx.knobs["design_attempts"] = 2
    assert [create_ops.review_design(ctx) for _ in range(3)] == ["reloop", "reloop", "proceed"]
    assert ctx.facts["strategy_review_status"].startswith("Strategy review: FAIL, 1 unresolved")


def test_the_hard_cap_holds_when_the_knob_bound_is_bypassed(tmp_path):
    """`STRATEGY_SENDBACKS_CAP` holds even for a value the knob's bound would refuse (a
    hand-written knobs file, a direct call): never more than two sends-back."""
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, {}, considered=1)
    ctx.knobs["design_attempts"] = 5
    assert [create_ops.review_design(ctx) for _ in range(4)] == [
        "reloop", "reloop", "proceed", "proceed"]
    assert ctx.facts["design_attempts_used"] == create_ops.STRATEGY_SENDBACKS_CAP == 2


def test_a_strategy_that_failed_review_still_has_its_inputs_adopted(tmp_path):
    """Deliberate: a strategy that goes on with problems (C42: at once, by default) has its
    declared inputs adopted, so the design and the person's gate read them; the person
    approves or corrects them there, with the review's FAIL on the card."""
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, {}, considered=1)
    strategy = json.loads(ctx.read_text("strategy.json"))
    # The input has its sample, so only the form problem (one approach) is left (V22).
    ctx.write_json("brief.json", {"name": "x", "brief": "analyse the plates in /data/plates",
                                  "requires_input": []})
    ctx.write_text("strategy.json", json.dumps({**strategy, "inputs": ["input_dir"],
                                                "samples": {"input_dir": "/data/plates"}}))
    assert create_ops.review_design(ctx) == "proceed"
    assert ctx.facts["strategy_review_status"].startswith("Strategy review: FAIL")
    assert ctx.read_json("brief.json", {})["requires_input"] == ["input_dir"]


def _malformed_strategies() -> list:
    good = {"considered": [{"approach": "a"}, {"approach": "b"}], "chosen": "a",
            "why": "simpler", "score": "rows", "closest_existing": "none",
            "knobs": [{"name": "input_dir", "kind": "str", "default": ""}],
            "nodes": [{"id": "analyse", "kind": "op", "call": "ops:analyse",
                       "knobs": ["input_dir"], "produces": ["rows"]}],
            "edges": [], "start": "analyse", "findings": {}}
    wrong = [3, "text", ["x"], {"k": 1}, None, True, 1.5]
    cases = ["not json at all", "[1, 2, 3]", "{", "{} trailing {", json.dumps({})]
    for field in good:
        for value in wrong:
            cases.append(json.dumps({**good, field: value}))
        cases.append(json.dumps({k: v for k, v in good.items() if k != field}))
    cases += [json.dumps({**good, "knobs": ["input_dir"]}),           # review: AttributeError
              json.dumps({**good, "considered": 3}),                  # review: TypeError
              json.dumps({**good, "nodes": [{"kind": "op"}]}),
              json.dumps({**good, "nodes": ["analyse"]}),
              json.dumps({**good, "edges": [{"source": 1}], "start": ["x"]}),
              json.dumps({**good, "inputs": "input_dir", "samples": ["x"]})]
    return cases


def test_no_strategy_shape_crashes_the_review(tmp_path, monkeypatch):
    """C34 review: any malformed strategy is a structural problem, sent back within the cap
    and then shown on the card -- never an exception the driver would restart."""
    from refactory_dsh import create_ops

    # The installed modes, read once: the fuzz is about the strategy's shape.
    installed = create_ops.ctx_existing()
    monkeypatch.setattr(create_ops, "ctx_existing", lambda: installed)

    for index, raw in enumerate(_malformed_strategies()):
        ctx = _create_review_ctx(tmp_path / str(index), {})
        ctx.write_text("strategy.json", raw)
        problems = create_ops._review(raw)
        assert isinstance(problems, list) and all(isinstance(p, str) for p in problems), raw
        # Sent back, or repaired (C46), at most a few times, then on: never a raise.
        verdicts = []
        for _ in range(4):
            verdict = create_ops.review_design(ctx)
            assert verdict in ("reloop", "repair", "proceed"), raw
            verdicts.append(str(verdict))
            if verdict == "proceed":
                break
        assert verdicts[-1] == "proceed" and len(verdicts) <= 3, (raw, verdicts)
        if problems:
            assert ctx.facts["strategy_review_status"].startswith("Strategy review: FAIL"), raw
    named = create_ops._review(json.dumps({"knobs": ["input_dir"], "considered": 3}))
    assert "`considered` must be a list, not int" in named
    assert any("`knobs` entry 1 must be an object, not str" in p for p in named)


def test_a_research_send_back_moves_the_old_research_and_perspectives_aside(tmp_path):
    """A send-back for new research supersedes the old round's notes and plans, so a stale
    finding cannot show as unmapped in the next strategy."""
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, {})
    ctx.write_text("research-plan.json", "[]")
    ctx.write_text("strategy-plan.json", "[]")
    ctx.write_text("reloop-scope.json", '{"scope": "research", "reason": "r"}')
    assert create_ops.scope_strategy_reloop(ctx) == "research"
    old = tmp_path / create_ops.RESEARCH_SUPERSEDED / "1"
    assert sorted(p.relative_to(old).as_posix() for p in old.rglob("*") if p.is_file()) == [
        "research-plan.json", "research/api.md", "strategy-plan.json", "strategy/simple.md"]
    assert not list((tmp_path / "research").glob("*.md"))
    assert not list((tmp_path / "strategy").glob("*.md"))
    # The new strategy maps nothing, and no old finding is listed as unmapped.
    assert create_ops.review_design(ctx) == "proceed"
    assert ctx.facts["strategy_review_advisory"] == ""
    ctx.write_text("reloop-scope.json", '{"scope": "approach", "reason": "a"}')
    assert create_ops.scope_strategy_reloop(ctx) == "approach"
    assert not (tmp_path / create_ops.RESEARCH_SUPERSEDED / "2").exists()


def test_many_problems_and_findings_stay_short_on_the_card(tmp_path):
    """C42: the card stays short. Past three, the strategy's problems point at
    strategy-review.txt; past six, the advisories point at the files that hold them."""
    from refactory_dsh import create_ops, design_ops

    status = create_ops.strategy_review_status([f"problem {n}" for n in range(1, 6)])
    assert status.splitlines() == ["Strategy review: FAIL, 5 unresolved", "- problem 1",
                                   "- problem 2", "- problem 3",
                                   "- … and 2 more in strategy-review.txt"]
    many = "\n".join(f"- research thing {n}" for n in range(1, 9))
    lines = _card({"research_advisory": many, "strategy_review_advisory": "- one\n- two"})
    assert lines[1] == "Other advisories: 10"
    assert lines[2:] == ["- one", "- two", "- research: research thing 1",
                         "- research: research thing 2", "- research: research thing 3",
                         "- … and 5 more in strategy-review.txt, research-review.txt"]
    assert design_ops.SHOWN_ADVISORIES == 6


@pytest.mark.parametrize("change, problem", [
    (lambda s: s.update(start="nowhere"), "start node 'nowhere' does not exist"),
    (lambda s: s["nodes"].append({"id": "x", "kind": "banana"}), "unknown kind 'banana'"),
    (lambda s: s["edges"].append({"source": "nowhere", "target": "analyse"}),
     "edge references unknown node 'nowhere'")])
def test_a_graph_that_does_not_build_is_sent_back_not_advised(tmp_path, change, problem):
    """C42 review: a plan whose graph does not build is a wiring problem, binding (sent
    back), never advice, though form problems are; nor is it a repair (C46)."""
    from refactory_dsh import create_ops

    ctx = _create_review_ctx(tmp_path, {})
    strategy = json.loads(ctx.read_text("strategy.json"))
    change(strategy)
    ctx.write_text("strategy.json", json.dumps(strategy))
    verdict = create_ops.review_design(ctx)
    assert verdict == "reloop" and "the declared graph does not build" in verdict.reason
    assert problem in verdict.reason


def test_a_review_that_crashes_is_sent_back_not_advised(tmp_path, monkeypatch):
    """C42 review: a strategy whose review crashed (a shape no check foresaw) is a wiring
    problem: sent back, never advice."""
    from refactory_dsh import create_ops

    def crash(raw):
        raise KeyError("nodes")

    monkeypatch.setattr(create_ops, "_structural_problems", crash)
    ctx = _create_review_ctx(tmp_path, {})
    verdict = create_ops.review_design(ctx)
    assert verdict == "reloop"
    assert "the strategy could not be reviewed: KeyError" in verdict.reason


def test_unmapped_findings_collapse_to_the_first_three_ids():
    from refactory_dsh import create_ops

    unmapped = ": finding not mapped to a node or knob, nor [set-aside: reason]: "
    lines = [f"- research{unmapped}FND-a-{n} \"x\" (from research/a.md)" for n in range(1, 6)]
    lines += ["- research: the findings could not be checked",
              f"- perspective{unmapped}FND-p-1 \"y\" (from strategy/p.md)"]
    assert create_ops._collapsed(lines) == [
        "- research: 5 findings not mapped to a node or knob, nor set aside (FND-a-1, FND-a-2, "
        "FND-a-3 and 2 more; strategy-review.txt lists each)",
        "- research: the findings could not be checked",
        "- perspective: 1 finding not mapped to a node or knob, nor set aside (FND-p-1; "
        "strategy-review.txt lists each)"]


def test_exactly_three_claims_are_listed_whole():
    lines = _card({"claims_check": {"unverified": ["c1", "c2", "c3"], "notes": []}})
    assert lines[1:5] == ["Unverified claims (high, advisory): 3", "- unverified claim: c1",
                          "- unverified claim: c2", "- unverified claim: c3"]
    assert not any("more in facts.json" in line for line in lines)


def test_many_claims_stay_short_on_the_card():
    """C42 review: unverified claims and the claims check's notes collapse past three."""
    lines = _card({"claims_check": {"unverified": [f"claim {n}" for n in range(1, 6)],
                                    "notes": [f"note {n}" for n in range(1, 5)]}})
    assert lines[1:10] == ["Unverified claims (high, advisory): 5", "- unverified claim: claim 1",
                           "- unverified claim: claim 2", "- unverified claim: claim 3",
                           "- … and 2 more in facts.json (claims_check)",
                           "Claims check (advisory): 4 notes", "- note 1", "- note 2", "- note 3"]
    assert lines[10] == "- … and 1 more in facts.json (claims_check)"


def test_create_refuses_more_than_two_strategy_sends_back(tmp_path, monkeypatch):
    """The owner: never more than two sends-back; the person reads the strategy at the gate."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    from refactory_dsh.create import CreateConfig, CreateError, CreateMode, create

    knob = CreateMode.declare()["design_attempts"]
    assert (knob.default, knob.coerce(2)) == (0, 2)
    model = FakeModel([])
    with pytest.raises(CreateError, match="above the upper bound 2"):
        create(CreateConfig(name="test_pkg", brief="count", single_shot=True,
                            workdir=tmp_path / "create", knobs=["design_attempts=3"]),
               client=model)
    assert model.prompts == []


def test_an_exhausted_create_review_reaches_the_gate_instead_of_stopping_the_run(
        tmp_path, monkeypatch):
    """c1_m2_1130_0516: the review raised when its attempts ran out, the driver restarted
    the node, and four strategy passes ran. Now the walker reaches the person's gate after
    two passes, with the unresolved problem on the card and status."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    from refactory_dsh.create import CreateConfig, CreateMode, create
    from refactory_dsh.nn.executor import RunContext, render

    # A wiring problem (V15), which stays binding (C42): sent back once, then it goes on.
    good = json.loads(strategy_answer("test_pkg"))
    unwired = json.dumps({**good, "nodes": [*good["nodes"], {
        "id": "explain", "kind": "agent", "prompt_template": "Explain {{plan_notes}}",
        "writes": ["explain.md"], "produces": ["explanation"]}],
        "edges": [*good["edges"], {"source": "finish", "target": "explain"}]})
    # The repair (C46) answers it unchanged, so it is sent back once; then it goes on.
    model = FakeModel([RESEARCH_ANSWER, unwired, unwired, unwired, DESIGN_ANSWER])
    result = create(CreateConfig(name="test_pkg", brief="count", single_shot=True,
                                 workdir=tmp_path / "create"), client=model)
    assert result.gate_stop == "gate_strategy", result.error
    assert len(prompts_of(model.prompts, CreateMode().build(), "synthesize_strategy")) == 2
    workdir = tmp_path / "create"
    ctx = RunContext(workdir)
    ctx.facts = json.loads((workdir / "facts.json").read_text())
    question = render(CreateMode().build().nodes["gate_strategy"].notes, ctx)
    assert "| Approach review | gaps |" in question, question


def test_status_shows_the_create_strategy_review_at_the_gate(tmp_path):
    """`refactory status` shows create's strategy review while the gate waits, in design's
    review status (C36-3)."""
    run_root = tmp_path / "run"
    (run_root / ".refactory").mkdir(parents=True)
    (run_root / "facts.json").write_text(json.dumps({
        "design_review_attempts_used": 1, "design_review_blocking": "",
        "design_review_findings": "(none: nothing blocks the build)",
        "strategy_review_status": "Strategy review: FAIL, 1 unresolved\n- a problem"}))
    (run_root / ".refactory" / "spine-status.json").write_text(json.dumps({
        "status": "refused", "nodes": ["gate_strategy"], "completed": ["prepare", "review"]}))
    (run_root / "graphs").mkdir()
    (run_root / "graphs" / "test.graph.json").write_text(json.dumps({
        "nodes": {"gate_strategy": {"_type": "GateNode", "evaluator_type": "user",
                                    "gate_prompt": "{{design_card}}\n\nApprove?"}},
        "edges": [{"source": "gate_strategy", "target": "emit", "condition": "proceed"}],
    }))
    from refactory_dsh import console, readable
    text = readable.format_status(console.status(run_root))
    assert "Design review: PASS\nStrategy review: FAIL, 1 unresolved\n- a problem" in text


def test_dsh_run_node_reports_missing_finding(tmp_path):
    """20: gate_design_review reports a missing finding on DSH."""
    from refactory_dsh.design import DesignMode
    from refactory_dsh import lowering

    state = DesignMode().state_dict()
    d = tmp_path / 'run'
    d.mkdir()
    lowering.write_declarations(state, d)

    (d / 'research').mkdir()
    (d / 'research' / 'foo.md').write_text(
        '### FND-foo-1 \u2014 important finding\n\n# Foo\n\nDetails.\n')

    (d / 'reviews').mkdir()
    (d / 'reviews' / 'design-review.md').write_text(
        'All confirmed.\n\nVERDICT: PASS\n')

    (d / 'design.md').write_text(_contract(
        body='## Research and perspective findings\n\n(nothing)\n'))
    (d / 'brief.json').write_text(json.dumps(
        {'name': 'x', 'brief': 'do a thing'}))

    (d / '.refactory').mkdir(exist_ok=True)
    facts_data = {
        'source': str(tmp_path),
        'design_review_attempts_used': 0,
    }
    (d / '.refactory' / 'facts.json').write_text(json.dumps(facts_data))

    from refactory_dsh.run import run_node
    result = run_node(
        'refactory_dsh.design_ops:gate_design_review',
        workdir=d,
        node_id='gate_design_review',
    )

    assert result == 'proceed'
    feedback = (d / 'reviews' / 'design-review-feedback.txt').read_text()
    assert feedback.startswith('nothing blocks the build')
    assert 'FND-foo-1' not in feedback


# ── code spans (dm-146) and entries under a heading (dm-219) ───────────────

def _finding(n: int = 1) -> dict:
    return {'id': f'FND-foo-{n}', 'source_file': 'research/foo.md', 'text': 'a finding'}


def test_a_double_backtick_span_in_the_rule_does_not_shift_the_sites_after_it():
    """dm-146: a run of N backticks closes only on a run of N, so a double-backtick span
    holding a single backtick leaves every later site path where it is."""
    from refactory_dsh import coverage_helpers
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '- FND-foo-1: the ``===FILE: `x` ===`` header is parsed at `other.py:2`\n'
    ).replace('- `file.py:1` — **[changed]**\n',
              'Rule: a header reads ``===FILE: `path` ===``, the path in backticks.\n'
              '- `file.py:1` — **[changed]**\n- `other.py:2` — **[changed]**\n')
    assert coverage_helpers.site_paths(design) == [
        '===FILE: `path` ===', 'file.py:1', 'other.py:2']
    assert finding_coverage(design, [_finding()]) == (['FND-foo-1'], [], [])


def test_a_double_backtick_span_does_not_shift_citations_in_a_design_without_a_rule_section():
    """The same for a design that names its sites where it uses them."""
    from refactory_dsh import coverage_helpers
    design = _contract(body='Rule: ``a `b` c`` stays one span; the fix is at `file.py:3`.\n')
    design = design.replace('## Rule and sites\n\n- `file.py:1` — **[changed]**\n\n', '')
    assert coverage_helpers.site_paths(design) == ['file.py:3']


def test_code_spans_are_read_the_commonmark_way():
    from refactory_dsh.coverage_helpers import code_spans
    assert code_spans('``a `b` c`` then `d`') == ['a `b` c', 'd']
    assert code_spans('`` ` `` and ` e `') == ['`', 'e']
    # A run nothing closes is literal; an escaped backtick opens nothing.
    assert code_spans('a ``` b `c`') == ['c']
    assert code_spans(r'\`not a span` but `this`') == ['but']
    # A blank line ends any span still open.
    assert code_spans('a `open\n\nclosed `x` b') == ['x']


def test_a_finding_answered_under_its_own_heading_is_addressed():
    """dm-219: an entry written as a heading reads on through the block under it, up to the
    next heading of its level or the next line naming another finding."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '### FND-foo-1 (the cache key)\n\n'
             'The base is read once, so the key holds:\n\n- at `file.py:1`\n\n'
             '### FND-foo-2\n\nNothing cited here.\n\n'
             '### Notes\n\nThe key is at `file.py:1`.\n\n'
             '### FND-foo-3\n\n- FND-foo-4 is answered at `file.py:1`\n')
    addressed, _, missing = finding_coverage(design, [_finding(n) for n in (1, 2, 3, 4)])
    assert addressed == ['FND-foo-1', 'FND-foo-4']
    assert missing == ['FND-foo-2', 'FND-foo-3']


def test_a_cross_reference_inside_a_headings_block_does_not_end_the_entry():
    """Review of #519: a line that mentions another finding stays in the block; only a line
    that starts with one (or a heading) begins the next entry."""
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '### FND-foo-1\n\nSee also FND-foo-2 for context.\n\nAddressed at `file.py:1`.\n\n'
             '### FND-foo-2\n\nNothing.\n')
    addressed, _, missing = finding_coverage(design, [_finding(1), _finding(2)])
    assert addressed == ['FND-foo-1'] and missing == ['FND-foo-2']


def test_a_hash_line_in_a_code_fence_does_not_end_a_headings_entry():
    from refactory_dsh.findings_coverage import finding_coverage
    design = _contract(
        body='## Research and perspective findings\n\n'
             '### FND-foo-1\n\n```python\n# the key is read once\nkey = read()\n```\n\n'
             'Addressed at `file.py:1`.\n')
    assert finding_coverage(design, [_finding()]) == (['FND-foo-1'], [], [])


# ── human-first gate checks ─────────────────────────────────────────────────

def _gate_design(body: str,
                 title: str = "# My tool — design for your approval",
                 status: str = "Status: ready to build · no decisions for you · (not yet reviewed)") -> str:
    return (f"{title}\n\n{status}\n\n{body}\n\n"
            "## Changes\n\n- file.py\n\n"
            "## Tests\n\n- test_it.py::test_ok — it works\n")


# ── _internals_in_gate_sections ──────────────────────────────────────────────

class TestInternalsInGateSections:
    def test_flags_pit_id(self):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design("## 1. Summary\n\nFixes PIT-001 and moves on.")
        assert any("PIT-001" in h for h in _internals_in_gate_sections(d))

    def test_flags_fnd_id(self):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design("## 1. Summary\n\nAddresses FND-explicit-framing-2.")
        assert any("FND-explicit-framing-2" in h for h in _internals_in_gate_sections(d))

    def test_flags_file_line_citation(self):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design("## 2. How it works\n\nSee tool.py:42 for the entry point.")
        assert any("tool.py:42" in h for h in _internals_in_gate_sections(d))

    @pytest.mark.parametrize("word", ["reloop", "emit", "materialise", "smoke",
                                       "adversarial", "knob", "spine", "walker", "dsh"])
    def test_flags_principle_4_banned_word(self, word):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design(f"## 2. How it works\n\nThe {word} step runs next.")
        found = _internals_in_gate_sections(d)
        assert any(word.lower() in h.lower() for h in found), f"{word} not flagged in {found}"

    def test_banned_word_in_code_block_skipped(self):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design("## 2. How it works\n\n```\nreloop runs here\n```\n\nPlain text.")
        found = _internals_in_gate_sections(d)
        assert not any("reloop" in h for h in found)

    def test_banned_word_outside_code_block_flagged(self):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design("## 2. How it works\n\nThe reloop sends it back.\n\n"
                         "```\nemit runs here\n```")
        found = _internals_in_gate_sections(d)
        assert any("reloop" in h for h in found)

    def test_clean_plain_text_passes(self):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design("## 1. Summary\n\nA tool that counts to a target.\n\n"
                         "## 2. How it works\n\nStep 1 reads the input. Step 2 writes the output.")
        assert _internals_in_gate_sections(d) == []

    def test_does_not_flag_after_technical_details(self):
        from refactory_dsh.design_ops import _internals_in_gate_sections
        d = _gate_design("## 1. Summary\n\nA clean summary.")
        assert _internals_in_gate_sections(d) == []


# ── _length_width_problems ───────────────────────────────────────────────────

class TestLengthWidthProblems:
    def test_flags_over_120_lines(self):
        from refactory_dsh.design_ops import _length_width_problems
        body = "\n".join(f"Line {i}" for i in range(130))
        d = _gate_design(f"## 1. Summary\n\n{body}")
        problems = _length_width_problems(d)
        assert any("lines" in p and "budget" in p for p in problems)

    def test_flags_over_100_columns(self):
        from refactory_dsh.design_ops import _length_width_problems
        long_line = "x" * 150
        d = _gate_design(f"## 1. Summary\n\n{long_line}")
        problems = _length_width_problems(d)
        assert any("columns" in p for p in problems)

    def test_clean_design_passes(self):
        from refactory_dsh.design_ops import _length_width_problems
        d = _gate_design("## 1. Summary\n\nShort and clean.")
        assert _length_width_problems(d) == []


# ── _untested_claims ─────────────────────────────────────────────────────────

class TestUntestedClaims:
    def test_flags_test_not_in_tests_section(self):
        from refactory_dsh.design_ops import _untested_claims
        d = ("# T — design for your approval\n\n"
             "Status: ready · no decisions · reviews passed\n\n"
             "## 4. Acceptance criteria and your requests\n\n"
             "| You asked | How | How tested | Why |\n"
             "|---|---|---|---|\n"
             "| do it | done | test_missing.py::test_foo | matters |\n\n"
             "## Tests\n\n- test_real.py::test_bar — it works\n\n"
             "## Changes\n\n- file.py\n")
        problems = _untested_claims(d)
        assert "test_missing.py::test_foo" in problems

    def test_not_tested_with_decision_passes(self):
        from refactory_dsh.design_ops import _untested_claims
        d = ("# T — design for your approval\n\n"
             "Status: ready · no decisions · reviews passed\n\n"
             "## 4. Acceptance criteria and your requests\n\n"
             "| You asked | How | How tested | Why |\n"
             "|---|---|---|---|\n"
             "| do it | done | NOT TESTED (decision 1) | matters |\n\n"
             "## 5. Decisions for you\n\n1. Should we test this?\n\n"
             "## Tests\n\n- test_ok.py — it works\n\n"
             "## Changes\n\n- file.py\n")
        assert _untested_claims(d) == []

    def test_listed_test_passes(self):
        from refactory_dsh.design_ops import _untested_claims
        d = ("# T — design for your approval\n\n"
             "Status: ready · no decisions · reviews passed\n\n"
             "## 4. Acceptance criteria and your requests\n\n"
             "| You asked | How | How tested | Why |\n"
             "|---|---|---|---|\n"
             "| do it | done | test_ok.py::test_bar | matters |\n\n"
             "## Tests\n\n- test_ok.py::test_bar — it works\n\n"
             "## Changes\n\n- file.py\n")
        assert _untested_claims(d) == []


# ── gate_visible_text: status line agrees with section 7 ─────────────────────

@pytest.mark.parametrize("review,expected_fragment", [
    ("| Review | Result | In plain words |\n|--|--|--|\n| Design review | passed | ok |",
     "reviews passed"),
    ("| Review | Result | In plain words |\n|--|--|--|\n| Design review | gaps | 1 unresolved |",
     "review found gaps"),
    ("", "(not yet reviewed)"),
])
def test_status_line_agrees_with_section_7(review, expected_fragment):
    from refactory_dsh.design_contract import gate_visible_text
    text = ("# My tool — design for your approval\n\n"
            "Status: ready to build · 2 decisions · old review text\n\n"
            "## 1. Summary\n\nSummary.\n\n"
            "## 7. Review results\n\n(not yet reviewed)\n\n"
            "## Changes\n\n- file.py\n")
    result = gate_visible_text(text, review_results=review)
    status_line = [l for l in result.splitlines() if l.startswith("Status:")][0]
    assert expected_fragment in status_line, f"Expected '{expected_fragment}' in '{status_line}'"
    assert "2 decisions" in status_line, "Decision count must be preserved"


# ── footer checks ────────────────────────────────────────────────────────────

def test_footer_no_delivery_md_suffix_and_no_stray_trailing_approval():
    import re
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode
    for mode_cls in [CreateMode, DesignMode]:
        graph = mode_cls().build()
        node = graph.nodes["gate_strategy"]
        notes = node.notes
        assert "delivery.md there says more" not in notes, f"{mode_cls.__name__} still has delivery.md suffix"
        assert not notes.rstrip().endswith("?"), f"{mode_cls.__name__} still has trailing question"
        paragraphs = re.split(r'\n[ \t]*\n', notes.strip())
        assert paragraphs[-1].strip() != "Your approval.", (
            f"{mode_cls.__name__} notes still end with a stray 'Your approval.' paragraph")
        assert notes.count("Your approval.") == 1, (
            f"{mode_cls.__name__} notes should have exactly one 'Your approval.' (the header)")
        assert node.gate_ask == "Your approval.", (
            f"{mode_cls.__name__} gate_ask should be 'Your approval.'")
        assert notes.startswith("{{design_card}}"), f"{mode_cls.__name__} notes must start with design_card"


# ── title prompt carries "— design for your approval" in both modes ──────────

def test_both_modes_require_design_for_your_approval_title():
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode
    for mode_cls in [CreateMode, DesignMode]:
        graph = mode_cls().build()
        prompt = graph.nodes["design"].prompt_template
        assert "design for your approval" in prompt, f"{mode_cls.__name__} design prompt missing title suffix"


# ── _review_results_table: no duplicates, notes count, no Scale ──────────────

class TestReviewResultsTable:
    def _facts(self, **overrides):
        base = {
            "design_review_attempts_used": 1,
            "design_review_blocking": "",
            "design_review_findings": "(none: nothing blocks the build)",
            "design_review_advisory": "- sections 1-7 internals\n- 5 lines over 100 columns",
        }
        base.update(overrides)
        return base

    def test_no_duplicate_notes(self):
        from refactory_dsh.design_ops import _review_results_table
        facts = self._facts()
        table = _review_results_table(facts)
        note_rows = [r for r in table.splitlines() if r.startswith("| Notes")]
        assert len(note_rows) == 1, f"Expected 1 Notes row, got {len(note_rows)}: {note_rows}"

    def test_notes_show_count(self):
        from refactory_dsh.design_ops import _review_results_table
        facts = self._facts()
        table = _review_results_table(facts)
        assert "| Notes | 2 |" in table

    def test_no_scale_row(self):
        from refactory_dsh.design_ops import _review_results_table
        facts = self._facts(research_scope_reason="touches 1 function")
        table = _review_results_table(facts)
        assert "Scale" not in table

    def test_no_rule_ids_in_strategy_gaps(self):
        from refactory_dsh.design_ops import _review_results_table
        facts = self._facts(
            strategy_review_status="Strategy review: FAIL, 1 unresolved\n- closest_existing names 'X'")
        table = _review_results_table(facts)
        assert "PIT-" not in table
        assert "FND-" not in table
        assert "| Approach review | gaps |" in table

    def test_strategy_pass_renamed_to_approach(self):
        from refactory_dsh.design_ops import _review_results_table
        facts = self._facts(strategy_review_status="Strategy review: PASS")
        table = _review_results_table(facts)
        assert "| Approach review | passed |" in table
        assert "Strategy review" not in table

    def test_design_fail_shows_blocking_detail(self):
        from refactory_dsh.design_ops import _review_results_table
        facts = self._facts(
            design_review_blocking="- missing ## Changes",
            design_review_findings="- missing ## Changes")
        table = _review_results_table(facts)
        assert "missing ## Changes" in table


# ── delivery text: relative path, no jargon ──────────────────────────────────

def test_package_delivery_plan_uses_relative_path():
    from pathlib import Path
    from refactory_dsh.package_delivery import plan
    text = plan(Path("/some/project"), "my_pkg", "")
    assert ".factory/packages/my_pkg" in text
    assert "/some/project" not in text
    assert "No pull request is opened" in text


def test_delivery_pr_off_no_jargon():
    from refactory_dsh.delivery import plan as delivery_plan
    from pathlib import Path
    result = delivery_plan(Path("/tmp/repo"), base="abc", branch="b", enabled=False)
    assert "`pr` is off" not in result["summary"]
    assert "--no-pr" not in result["summary"]


# ── unattended-stop line ─────────────────────────────────────────────────────

def test_unattended_stop_line_has_read_and_approve(tmp_path):
    import json as _json
    from refactory_dsh import narration
    run_dir = tmp_path / "run"
    (run_dir / ".refactory").mkdir(parents=True)
    (run_dir / ".refactory" / "run-config.json").write_text(_json.dumps(
        {"mode": "default_pack/create", "runtime": "spine",
         "resume_command": f"refactory graph-control resume --run {run_dir}"}))
    narrator = narration.Narrator(run_dir)
    design_rec = {"kind": "graph_state", "status": "executing",
                  "nodes": ["design"], "running_nodes": [{"id": "design", "kind": "agent"}],
                  "at": "2026-01-01T00:03:00Z"}
    narrator.feed(design_rec)
    wait_rec = {"kind": "graph_state", "status": "waiting_user",
                "nodes": ["gate_strategy"],
                "running_nodes": [{"id": "gate_strategy", "kind": "gate"}],
                "at": "2026-01-01T00:12:00Z"}
    lines = narrator.feed(wait_rec)
    assert len(lines) == 1
    assert "Waiting for your approval" in lines[0]
    assert "design.md" in lines[0]
    assert "gate_strategy=proceed" in lines[0]
    assert "gate gate_strategy" not in lines[0]


# ── technical details line ───────────────────────────────────────────────────

def test_technical_details_not_doubled():
    from refactory_dsh.design_contract import gate_visible_text
    text = ("# T — design for your approval\n\n"
            "Status: ready · no decisions · (not yet reviewed)\n\n"
            "## 1. Summary\n\nShort.\n\n"
            "## Changes\n\n- file.py\n")
    result = gate_visible_text(text)
    assert result.count("Technical details") == 1
    assert "Not shown here" in result


# ── _optional_input_claims: fix 2 ────────────────────────────────────────────

_C1_CONTRACT = {
    "modes": [{
        "mode": "write_test",
        "takes": [
            {"name": "target", "what": "the Python repository or folder with the bug", "format": "folder"},
            {"name": "bug_report", "what": "a plain-English bug report file", "format": "text"},
            {"name": "test_file", "what": "where the new test goes", "format": "text"},
            {"name": "fix_patch", "what": "optional: a patch file that fixes the bug; when given, the test must also pass on fixed code", "format": "text"},
        ],
        "gives": [
            {"name": "result.json", "what": "test result", "format": "json"},
        ],
    }],
}

_C1_ACCEPTANCE = (
    "## 4. Acceptance criteria and your requests\n\n"
    "| You asked | Met by | Tested by | Why |\n"
    "|---|---|---|---|\n"
    '| "takes a python repo and a bug report" | target + bug_report settings | Check: sample inputs | Core |\n'
    '| "writes a pytest test that fails now" | Agent writes; judge checks failure | Check: test fails | ≠ crash |\n'
    '| "will pass once it\'s fixed" | With fix patch, judge checks pass | Check: with fix | Specific |\n'
    '| "must not change existing code or tests" | Judge: diff = one new file only | Check: no extras | Protect |\n'
    '| "check its work by running the test" | Judge runs pytest, records result | Check: run recorded | Verified |\n'
    '| "explain what the test pins down" | Agent reply stored in result.json | Check: has explanation | Clarity |\n'
)

_C1_DESIGN = (
    "# Write a regression test from a bug report — design for your approval\n\n"
    "Status: ready to build · no decisions for you · (not yet reviewed)\n\n"
    "## 1. Summary\n\nBuilds a package.\n\n"
    "## 2. How it works\n\nSteps.\n\n"
    "## 3. Requirements\n\n| Needs | What |\n|---|---|\n| Libraries | pytest |\n\n"
    + _C1_ACCEPTANCE + "\n"
    "## 5. Decisions for you\n\n"
    "No decisions needed — the design follows the brief directly.\n\n"
    "Chosen for you (say so if you disagree):\n"
    "- An optional `fix_patch` setting lets you provide a fix.\n\n"
    "## 6. Scope\n\nWon't do:\n- Fix the bug.\n\n"
    "## 7. Review results\n\n(not yet reviewed)\n\n"
    "## Changes\n\n- mode.py — the mode\n- ops.py — the ops\n\n"
    "## Tests\n\n- test_it.py::test_ok — it works\n"
)

_CANARY_ACCEPTANCE = (
    "## 4. Acceptance criteria and your requests\n\n"
    "| You asked | How it is met | How it is tested | Why it matters |\n"
    "|-----------|---------------|------------------|----------------|\n"
    '| "add one sentence pointing a reader to the spine\'s README section \'Known Limitations and Deferred Work\'" '
    "| A sentence starting with \"See the\" links to that heading with the exact title text "
    "| `grep -q 'Known Limitations' refactory/docs/live-control.md` in the check command "
    "| The cross-reference must name the target heading so readers can find it |\n"
    '| "at the end of the \'Incomplete cursor drain\' section" '
    "| The sentence is inserted after the last paragraph line of that section "
    "| Visual inspection: the sentence sits between the section body and the next heading "
    "| Placing it elsewhere would break document structure |\n"
    '| "for the scheduler limits that can leave a run\'s cursor empty early" '
    '| The sentence text says "for the scheduler limits that can leave a run\'s cursor empty early" '
    "| Sentence wording checked during review "
    "| Tells the reader why to follow the link |\n"
    '| "Change nothing else" '
    "| Only one line is added; no other text is modified or removed "
    "| `pnpm test` and `pytest` pass unchanged; diff shows exactly one added line "
    "| The brief explicitly forbids other changes |\n"
)

_CANARY_DESIGN = (
    "# Add cross-reference — design for your approval\n\n"
    "Status: ready to build · no decisions for you · reviews passed\n\n"
    "## 1. Summary\n\nOne sentence is appended.\n\n"
    "## 2. How it works\n\nInsert one line.\n\n"
    "## 3. Requirements\n\n| Needs | What |\n|---|---|\n| Libraries | none |\n\n"
    + _CANARY_ACCEPTANCE + "\n"
    "## 5. Decisions for you\n\nNone. Approving builds exactly this.\n\n"
    "## 6. Scope\n\nWon't do: modify any code.\n\n"
    "## 7. Review results\n\n(not yet reviewed)\n\n"
    "## Changes\n\n- `refactory/docs/live-control.md` — append one sentence after the last\n"
    "  content line of the \"Incomplete cursor drain\" section.\n"
)


class TestOptionalInputClaims:
    def test_flags_fix_patch_row_in_c1(self):
        from refactory_dsh.design_ops import _optional_input_claims
        claims = _optional_input_claims(_C1_DESIGN, _C1_CONTRACT, {"target", "bug_report"})
        assert len(claims) >= 1
        reqs = [r for r, _ in claims]
        assert any("fix" in r.lower() for r in reqs)
        inputs = [i for _, i in claims]
        assert "fix_patch" in inputs

    def test_given_optional_passes(self):
        from refactory_dsh.design_ops import _optional_input_claims
        claims = _optional_input_claims(_C1_DESIGN, _C1_CONTRACT,
                                        {"target", "bug_report", "fix_patch"})
        assert claims == []

    def test_no_contract_passes(self):
        from refactory_dsh.design_ops import _optional_input_claims
        assert _optional_input_claims("anything", None, set()) == []


class TestRewriteOptionalUntested:
    def test_rewrites_tested_by_and_adds_decision(self):
        from refactory_dsh.design_ops import _rewrite_optional_untested
        claims = [("will pass once it's fixed", "fix_patch")]
        result = _rewrite_optional_untested(_C1_DESIGN, claims)
        assert "NOT TESTED" in result
        assert 'Should "will pass once it\'s fixed" be tested?' in result
        assert "fix_patch" in result

    def test_no_claims_returns_original(self):
        from refactory_dsh.design_ops import _rewrite_optional_untested
        d = "some text"
        assert _rewrite_optional_untested(d, []) is d


# ── acceptance table: fix 3 ──────────────────────────────────────────────────

class TestAcceptanceTableHeaders:
    def test_prompt_uses_spec_headers(self):
        from refactory_dsh.design_contract import prompt_contract
        text = prompt_contract()
        assert "| You asked | Met by | Tested by | Why |" in text

    def test_create_prompt_uses_spec_headers(self):
        from refactory_dsh.design_contract import prompt_contract, PACKAGE_WORDING
        text = prompt_contract(PACKAGE_WORDING)
        assert "| You asked | Met by | Tested by | Why |" in text

    def test_prompt_says_40_char_cell_limit(self):
        from refactory_dsh.design_contract import prompt_contract
        text = prompt_contract()
        assert "40" in text and "cell" in text.lower()

    def test_prompt_says_optional_input_untested(self):
        from refactory_dsh.design_contract import prompt_contract
        text = prompt_contract()
        assert "optional" in text.lower() and "NOT TESTED" in text


class TestAcceptanceCellWidth:
    def test_flags_wide_cells(self):
        from refactory_dsh.design_ops import _acceptance_cell_width_problems
        problems = _acceptance_cell_width_problems(_CANARY_DESIGN)
        assert len(problems) >= 1
        assert "over 40 chars" in problems[0]

    def test_short_cells_pass(self):
        from refactory_dsh.design_ops import _acceptance_cell_width_problems
        d = ("# T — design for your approval\n\n"
             "Status: ready · no decisions · (not yet reviewed)\n\n"
             "## 4. Acceptance criteria and your requests\n\n"
             "| You asked | Met by | Tested by | Why |\n"
             "|---|---|---|---|\n"
             '| "do it" | done | test | core |\n\n'
             "## Changes\n\n- file.py\n")
        assert _acceptance_cell_width_problems(d) == []


class TestBriefCoverage:
    def test_flags_missing_request(self):
        from refactory_dsh.design_ops import _brief_coverage_problems
        brief = ("i'd like a tool that takes a python repo and a plain-english bug "
                 "report and writes a pytest test that fails right now because of "
                 "the bug and will pass once it's fixed. it should not fix the bug "
                 "itself, must not change existing code or tests, check its work by "
                 "running the test, and explain what the test pins down")
        problems = _brief_coverage_problems(_C1_DESIGN, brief)
        assert len(problems) >= 1
        assert "not fix the bug" in problems[0].lower() or "should not fix" in problems[0].lower()

    def test_fully_covered_passes(self):
        from refactory_dsh.design_ops import _brief_coverage_problems
        d = ("# T — design for your approval\n\n"
             "Status: ready · no decisions · (not yet reviewed)\n\n"
             "## 4. Acceptance criteria and your requests\n\n"
             "| You asked | Met by | Tested by | Why |\n"
             "|---|---|---|---|\n"
             '| "do the thing" | done | test | core |\n\n'
             "## Changes\n\n- file.py\n")
        assert _brief_coverage_problems(d, "do the thing") == []


# ── small change detection: fix 5 ────────────────────────────────────────────

class TestSmallChangeDetection:
    def test_canary_is_small_change(self):
        from refactory_dsh.design_ops import _is_small_change
        assert _is_small_change(_CANARY_DESIGN)

    def test_c1_is_not_small_change(self):
        from refactory_dsh.design_ops import _is_small_change
        assert not _is_small_change(_C1_DESIGN)

    def test_small_change_uses_50_line_budget(self):
        from refactory_dsh.design_ops import _length_width_problems
        body = "\n".join(f"Line {i}" for i in range(60))
        d = ("# T — design for your approval\n\n"
             "Status: ready · no decisions · (not yet reviewed)\n\n"
             f"## 1. Summary\n\n{body}\n\n"
             "## Changes\n\n- `file.md` — append one sentence after the last line.\n")
        problems = _length_width_problems(d)
        assert any("budget: 50" in p for p in problems)

    def test_non_small_uses_120_line_budget(self):
        from refactory_dsh.design_ops import _length_width_problems
        body = "\n".join(f"Line {i}" for i in range(60))
        d = ("# T — design for your approval\n\n"
             "Status: ready · no decisions · (not yet reviewed)\n\n"
             f"## 1. Summary\n\n{body}\n\n"
             "## Changes\n\n- mode.py — the mode\n- ops.py — ops\n")
        problems = _length_width_problems(d)
        assert not any("budget: 50" in p for p in problems)

    def test_design_prompt_has_before_after_for_small(self):
        from refactory_dsh.design_contract import prompt_contract
        text = prompt_contract()
        assert "Before:" in text and "After:" in text
        assert "50" in text

    def test_design_prompt_no_line_numbers_for_small(self):
        from refactory_dsh.design_contract import prompt_contract
        text = prompt_contract()
        assert "No line numbers" in text


# ── fix A: gate_ask field, no stray trailing approval ──────────────────────

_C1_GATE_REVIEW_LINE = (
    "| Approach review | passed | Success check (from the plan): writes_test -- "
    "the written test fails on the code as it is today by an assertion about a value "
    "the repository's code produced (reproducing the bug), and will pass once the "
    "bug is fixed |"
)

_C1_GATE_FOOTER = (
    "──────────────────────────────────────────────────────────────────────────\n"
    "Your approval. Nothing is built until you answer.\n"
    "\n"
    "  Decisions waiting: 1 (section 5). Approving accepts the recommended answers.\n"
    "  After you approve: it is built, reviewed, then installed in this project "
    "(.factory/packages/dd2_c1_1211). No pull request is opened.\n"
    "\n"
    "  approve        build it as designed       "
    "(add a note to answer a decision: approve 1b)\n"
    "  change ...     say what to change; the design is revised and shown again (4 left)\n"
    "  ask ...        ask anything about the design; asking decides nothing\n"
    "  stop           end the run; nothing is built or installed\n"
    "\n"
    "Your approval."
)


def test_fixture_has_stray_trailing_approval():
    """The real C1 gate output at f3ed8c7d4d ends with a stray 'Your approval.' line;
    this test proves the problem exists in the fixture."""
    assert _C1_GATE_FOOTER.strip().endswith("Your approval.")
    paragraphs = _C1_GATE_FOOTER.strip().split("\n\n")
    assert paragraphs[-1].strip() == "Your approval."


def test_gate_ask_keeps_approval_out_of_notes():
    """After fix A, the graph's notes must NOT end with a stray 'Your approval.'
    paragraph; instead gate_ask carries it."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.design import DesignMode
    for mode_cls in [CreateMode, DesignMode]:
        node = mode_cls().build().nodes["gate_strategy"]
        assert node.gate_ask == "Your approval."
        paragraphs = node.notes.strip().split("\n\n")
        assert paragraphs[-1].strip() != "Your approval.", (
            f"{mode_cls.__name__} notes still end with stray 'Your approval.'")


def test_gate_ask_is_lowered_to_the_graph():
    """The lowered graph carries gate_ask so the spine can use it."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh import lowering
    state = CreateMode().state_dict()
    workflow = lowering.to_workflow(state, name="test")
    gate_node = workflow.nodes["gate_strategy"]
    assert gate_node.gate_ask == "Your approval."


# ── fix B: unattended-stop prints approval line ──────────────────────────────

def test_spine_refusal_prints_approval_line(tmp_path):
    """When the spine records 'refused' with 'is answered by a person',
    ending.py prints the approval line, not 'Halted'."""
    run_dir = tmp_path / "run"
    (run_dir / ".refactory").mkdir(parents=True)
    (run_dir / ".refactory" / "spine-status.json").write_text(json.dumps({
        "status": "refused",
        "error": "gate gate_strategy is answered by a person and could not be asked: "
                 "no user-questions answerer accepted the request",
        "nodes": ["gate_strategy"],
        "running_nodes": [{"id": "gate_strategy", "kind": "gate"}],
    }))
    (run_dir / "facts.json").write_text("{}")
    (run_dir / ".refactory" / "run-config.json").write_text(json.dumps(
        {"mode": "default_pack/create"}))
    from refactory_dsh.ending import ending
    text = ending(run_dir)
    assert "Waiting for your approval" in text
    assert "design.md" in text
    assert "gate_strategy=proceed" in text
    assert "Halted" not in text


def test_narration_catches_spine_refused_as_waiting(tmp_path):
    """The narrator recognises the spine's 'refused + answered by a person' as a
    user gate wait, and prints the approval line."""
    from refactory_dsh import narration
    run_dir = tmp_path / "run"
    (run_dir / ".refactory").mkdir(parents=True)
    narrator = narration.Narrator(run_dir)
    rec = {"kind": "graph_state", "status": "refused",
           "error": "gate gate_strategy is answered by a person and could not be asked",
           "nodes": ["gate_strategy"],
           "running_nodes": [{"id": "gate_strategy", "kind": "gate"}],
           "at": "2026-01-01T00:12:00Z"}
    lines = narrator.feed(rec)
    assert len(lines) >= 1
    assert "Waiting for your approval" in lines[0]
    assert "gate_strategy=proceed" in lines[0]


# ── fix C: approach review plain words ────────────────────────────────────────

def test_fixture_has_raw_approach_text():
    """The real C1 fixture has raw 'Success check (from the plan)' text."""
    assert "Success check (from the plan)" in _C1_GATE_REVIEW_LINE
    assert "writes_test" in _C1_GATE_REVIEW_LINE


def test_approach_review_pass_uses_plain_phrase():
    """After fix C, a passed approach review says a short plain phrase."""
    from refactory_dsh.design_ops import _review_results_table
    facts = {
        "design_review_attempts_used": 1,
        "design_review_blocking": "",
        "design_review_findings": "(none: nothing blocks the build)",
        "strategy_review_status": (
            "Strategy review: PASS\n"
            "Success check (from the plan): writes_test -- the written test fails"
        ),
    }
    table = _review_results_table(facts)
    assert "| Approach review | passed | the plan covers every request |" in table
    assert "writes_test" not in table
    assert "Success check" not in table


# ── fix D: length check counts wrapped lines ─────────────────────────────────

def test_length_check_counts_wrapped_lines():
    """A line wider than 100 columns counts as multiple rendered lines."""
    from refactory_dsh.design_ops import _rendered_line_count
    lines = ["x" * 200, "short", "y" * 101]
    assert _rendered_line_count(lines, 100) == 2 + 1 + 2  # 5 rendered lines


def test_length_check_flags_wrapped_design():
    """A design with wrapped table rows exceeds the budget when counted correctly."""
    from refactory_dsh.design_ops import _length_width_problems
    wide_row = "| " + "x" * 120 + " |"
    body = "\n".join(f"Line {i}" for i in range(110))
    d = ("# T — design for your approval\n\n"
         "Status: ready · no decisions · (not yet reviewed)\n\n"
         f"## 1. Summary\n\n{body}\n\n"
         "## 4. Acceptance criteria\n\n"
         f"| A | B |\n|--|--|\n{wide_row}\n{wide_row}\n{wide_row}\n\n"
         "## Changes\n\n- mode.py — the mode\n- ops.py — ops\n")
    problems = _length_width_problems(d)
    assert any("rendered lines" in p for p in problems)


def test_prompt_says_one_line_rows():
    """The prompt tells the model each acceptance row must fit on one line."""
    from refactory_dsh.design_contract import prompt_contract
    text = prompt_contract()
    assert "ONE line" in text
    assert "100 columns" in text


def test_prompt_says_compact_diagram():
    """The prompt tells the model diagrams must be at most 15 lines."""
    from refactory_dsh.design_contract import prompt_contract
    text = prompt_contract()
    assert "15 lines" in text
