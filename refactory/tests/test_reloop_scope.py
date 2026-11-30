"""Tests for the scope_reloop evaluator and gate_design_review fact clearing.

Each test fails when the scope_reloop function or the clearing code is reverted,
because the function will not exist, and the clearing lines will be absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh.design_ops import scope_reloop, _gate_reloop_feedback, gate_design_review
from refactory_dsh.nn import Verdict
from refactory_dsh.steering import LEDGER


# ── helpers ───────────────────────────────────────────────────────────────────

class FakeCtx:
    """Minimal context for evaluator unit tests."""

    def __init__(self, files=None, facts=None, workdir=None):
        self._files = dict(files or {})
        self.facts = dict(facts or {})
        self.workdir = workdir or Path(".")
        self._knobs = {"design_review_attempts": 1}
        self.knobs = self._knobs

    def exists(self, name):
        return name in self._files

    def read_text(self, name):
        if name not in self._files:
            raise FileNotFoundError(name)
        return self._files[name]

    def read_json(self, name, default=None):
        text = self._files.get(name)
        if text is None:
            return default
        return json.loads(text)

    def write_text(self, name, text):
        self._files[name] = text

    def set_fact(self, name, value):
        self.facts[name] = value

    def knob(self, name, default=""):
        return self._knobs.get(name, default)

    def path(self, name):
        return self.workdir / name


LEDGER_WITH_RELOOP = """\
# User Intent Ledger

## [2026-01-01T00:00:00+00:00] Initial Idea
Build a thing.

## [2026-01-01T01:00:00+00:00] verdict
id: abc123
gate: gate_strategy
verdict: reloop
scope: somehash
source: steer
consumed: used

## [2026-01-01T01:01:00+00:00] correction
fix the typo
"""


def _make_ctx(scope_json: str | None, ledger_text: str = LEDGER_WITH_RELOOP,
              tmp_path: Path | None = None) -> FakeCtx:
    """Build a FakeCtx with the given scope json and a ledger on disk."""
    workdir = tmp_path or Path(".")
    if tmp_path is not None:
        (tmp_path / LEDGER).write_text(ledger_text)
    files = {}
    if scope_json is not None:
        files["reloop-scope.json"] = scope_json
    return FakeCtx(files=files, workdir=workdir)


# ── scope_reloop evaluator tests ─────────────────────────────────────────────

def test_scope_reloop_document(tmp_path):
    ctx = _make_ctx('{"scope": "document", "reason": "wording fix"}', tmp_path=tmp_path)
    verdict = scope_reloop(ctx)
    assert str(verdict) == "document"
    assert verdict.reason == "wording fix"
    assert ctx.facts["reloop_scope"] == "document"
    assert ctx.facts["reloop_scope_reason"] == "wording fix"
    assert ctx.facts["gate_strategy_feedback"] == "fix the typo"
    assert "Do not reconsider the strategy" in ctx.facts["gate_revision_instruction"]


def test_scope_reloop_approach(tmp_path):
    ctx = _make_ctx('{"scope": "approach", "reason": "wrong algorithm"}', tmp_path=tmp_path)
    verdict = scope_reloop(ctx)
    assert str(verdict) == "approach"
    assert ctx.facts["reloop_scope"] == "approach"
    assert ctx.facts["gate_strategy_feedback"] == "fix the typo"
    assert ctx.facts["gate_revision_instruction"] == ""


def test_classifier_paraphrase_does_not_affect_feedback(tmp_path):
    """The classifier's JSON can paraphrase/truncate — feedback comes from the ledger."""
    ledger = """\
# User Intent Ledger

## [2026-01-01T00:00:00+00:00] Initial Idea
Build a thing.

## [2026-01-01T01:00:00+00:00] verdict
id: abc123
gate: gate_strategy
verdict: reloop
scope: somehash
source: steer
consumed: used

## [2026-01-01T01:01:00+00:00] correction
Add the missing test for edge case X
"""
    ctx = _make_ctx('{"scope": "document", "reason": "missing test"}',
                    ledger_text=ledger, tmp_path=tmp_path)
    scope_reloop(ctx)
    assert ctx.facts["gate_strategy_feedback"] == "Add the missing test for edge case X"


def test_scope_reloop_malformed_json(tmp_path):
    ctx = _make_ctx("not json at all {}", tmp_path=tmp_path)
    verdict = scope_reloop(ctx)
    assert str(verdict) == "approach"
    assert "defaulting to approach" in verdict.reason


def test_scope_reloop_missing_file(tmp_path):
    ctx = _make_ctx(None, tmp_path=tmp_path)
    verdict = scope_reloop(ctx)
    assert str(verdict) == "approach"


def test_scope_reloop_unrecognised_scope(tmp_path):
    ctx = _make_ctx('{"scope": "skip", "reason": "want to skip"}', tmp_path=tmp_path)
    verdict = scope_reloop(ctx)
    assert str(verdict) == "approach"


def test_scope_reloop_sets_all_facts(tmp_path):
    ctx = _make_ctx('{"scope": "document", "reason": "fix typo"}', tmp_path=tmp_path)
    scope_reloop(ctx)
    assert "reloop_scope" in ctx.facts
    assert "reloop_scope_reason" in ctx.facts
    assert "gate_strategy_feedback" in ctx.facts
    assert "gate_revision_instruction" in ctx.facts


# ── gate_design_review clearing tests ────────────────────────────────────────

def test_gate_design_review_clears_reloop_facts(tmp_path):
    design = ("# Fix\n\n## Summary\n\nFix.\n\n## Changes\n\n- tool.py\n\n"
              "## Tests\n\n- test.py\n")
    ctx = FakeCtx(
        files={"design.md": design, "brief.json": json.dumps({"brief": "a tool"})},
        facts={
            "name": "test",
            "has_pitfalls_step": False,
            "gate_strategy_feedback": "old feedback",
            "reloop_scope": "document",
            "reloop_scope_reason": "old reason",
            "gate_revision_instruction": "old instruction",
        },
        workdir=tmp_path,
    )
    gate_design_review(ctx)
    assert ctx.facts["gate_strategy_feedback"] == ""
    assert ctx.facts["reloop_scope"] == ""
    assert ctx.facts["reloop_scope_reason"] == ""
    assert ctx.facts["gate_revision_instruction"] == ""


def test_document_reloop_then_design_review_reloop(tmp_path):
    """After a document reloop followed by gate_design_review, the facts are cleared."""
    # Step 1: simulate scope_reloop setting facts for document scope
    (tmp_path / LEDGER).write_text(LEDGER_WITH_RELOOP)
    ctx_scope = _make_ctx('{"scope": "document", "reason": "fix typo"}', tmp_path=tmp_path)
    scope_reloop(ctx_scope)
    assert ctx_scope.facts["gate_strategy_feedback"] == "fix the typo"
    assert "Do not reconsider the strategy" in ctx_scope.facts["gate_revision_instruction"]

    # Step 2: simulate gate_design_review clearing the facts
    design = ("# Fix\n\n## Summary\n\nFix.\n\n## Changes\n\n- tool.py\n\n"
              "## Tests\n\n- test.py\n")
    ctx_review = FakeCtx(
        files={"design.md": design, "brief.json": json.dumps({"brief": "a tool"})},
        facts={
            "name": "test",
            "has_pitfalls_step": False,
            **{k: ctx_scope.facts[k] for k in (
                "gate_strategy_feedback", "reloop_scope",
                "reloop_scope_reason", "gate_revision_instruction")},
        },
        workdir=tmp_path,
    )
    gate_design_review(ctx_review)

    # Step 3: all four facts are empty — a subsequent design_doc prompt sees nothing
    assert ctx_review.facts["gate_strategy_feedback"] == ""
    assert ctx_review.facts["reloop_scope"] == ""
    assert ctx_review.facts["reloop_scope_reason"] == ""
    assert ctx_review.facts["gate_revision_instruction"] == ""

    # Rendering design_doc's prompt section with empty facts gives empty sections
    template = "\n## Strategy gate feedback\n{{gate_strategy_feedback}}\n\n{{gate_revision_instruction}}\n\n"
    rendered = template.replace("{{gate_strategy_feedback}}", ctx_review.facts["gate_strategy_feedback"])
    rendered = rendered.replace("{{gate_revision_instruction}}", ctx_review.facts["gate_revision_instruction"])
    assert "fix the typo" not in rendered
    assert "Do not reconsider the strategy" not in rendered


# ── C26: feedback said while the gate asked, before the reloop ──────────────


def _asked_run(tmp_path: Path):
    from refactory_dsh.steering import Ledger

    (tmp_path / "design.md").write_text("# a design\n")
    (tmp_path / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(tmp_path, "Build a thing.")
    return ledger, ["delivery.md", "design.md"]


def test_feedback_said_before_the_reloop_verdict_reaches_the_reloop(tmp_path):
    """The person types what is wrong while the gate asks, then answers reloop: the
    words reach design_doc's feedback, beside what they said after the verdict."""
    import os
    import time

    ledger, reads = _asked_run(tmp_path)
    ledger.note("correction", "said while the design was drafted")
    later = time.time() + 5  # the design is written after the note
    os.utime(tmp_path / "design.md", (later, later))
    review = ledger.visit("gate_strategy", reads)
    ledger.note("correction", "split the module")
    ledger.verdict("gate_strategy", "reloop", review=review, answered=True)
    ledger.note("constraint", "and keep the CLI")
    assert _gate_reloop_feedback(tmp_path, "gate_strategy") == "split the module\nand keep the CLI"
    ctx = _make_ctx('{"scope": "approach", "reason": "r"}', tmp_path=None)
    ctx.workdir = tmp_path
    scope_reloop(ctx)
    assert ctx.facts["gate_strategy_feedback"] == "split the module\nand keep the CLI"


def test_each_reloop_gets_only_what_was_said_for_it(tmp_path):
    """A second reloop's feedback is what the person said from the gate's next ask, not
    the first reloop's words; another gate's note and process/CEO notes are not it; a
    gate asked again with no answer between keeps what was said at the first ask."""
    ledger, reads = _asked_run(tmp_path)
    review = ledger.visit("gate_strategy", reads)
    ledger.verdict("gate_strategy", "reloop", review=review, answered=True)
    ledger.note("correction", "first reloop's words")
    (tmp_path / "design.md").write_text("# redone\n")
    ledger.visit("delivery_gate", ["design.md"])
    ledger.note("correction", "said at another gate")
    review = ledger.visit("gate_strategy", reads)
    ledger.note("correction", "use Decimal")
    ledger.note("correction", "process thing", scope="process")
    ledger.note("correction", "ceo thing", source="ceo")
    review = ledger.visit("gate_strategy", reads)  # asked again: same question
    ledger.verdict("gate_strategy", "reloop", review=review, answered=True)
    assert _gate_reloop_feedback(tmp_path, "gate_strategy") == "use Decimal"


def test_a_proceed_after_the_ask_does_not_turn_its_note_into_reloop_feedback(tmp_path):
    ledger, reads = _asked_run(tmp_path)
    review = ledger.visit("gate_strategy", reads)
    ledger.verdict("gate_strategy", "reloop", review=review, answered=True)
    ledger.note("correction", "split the module")
    review = ledger.visit("gate_strategy", reads)
    ledger.note("correction", "use Decimal")
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    # The latest reloop's feedback is still its own; the proceed's note is a correction.
    assert _gate_reloop_feedback(tmp_path, "gate_strategy") == "split the module"


@pytest.mark.usefixtures("fake_gh")
def test_on_the_walker_design_feedback_before_the_reloop_reaches_design_doc(tmp_path, monkeypatch):
    """design stops at gate_strategy; the person says what is wrong, then answers reloop,
    then resumes: the redesign's prompt carries it under the strategy gate's feedback."""
    from refactory_dsh import console, design
    from test_walker_gate_core import POST_GATE_RELOOP, PRE_GATE, _patch_model
    from tests_support import FakeModel

    run = tmp_path / "probe_run"
    fake = FakeModel(list(PRE_GATE))
    _patch_model(monkeypatch, fake)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--name", "probe_tool", "--brief", "a tool", "--check", "python tool.py",
                        "--no-worktree", "--workdir", str(run)]) == 2
    assert console.main(["steer", "--run", str(run), "--kind", "correction",
                         "--note", "PROBE split the module"]) == 0
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=reloop"]) == 0
    fake.answers = list(POST_GATE_RELOOP)
    assert design.main(["--resume", str(run)]) == 2  # back at the gate with the redesign
    redesigns = [p for p in fake.prompts if "## Strategy gate feedback\n" in p][1:]
    assert redesigns and "## Strategy gate feedback\nPROBE split the module\n" in redesigns[-1]


def test_on_create_feedback_before_the_reloop_reaches_the_replanned_strategy(tmp_path, monkeypatch):
    """create sorts a send-back as design does (C36-8): an approach send-back plans again
    at synthesize_strategy. What the person said while the gate asked, before the reloop
    verdict, reaches the classifier and the new plan's gate feedback section (C26), not
    only the run's steering block."""
    from refactory_dsh import console, create
    from refactory_dsh.create import CreateMode
    from test_walker_gate_core import _patch_model
    from tests_support import (DESIGN_ANSWER, FakeModel, PERSPECTIVES_ANSWER, RESEARCH_ANSWER,
                               prompts_of, strategy_answer)

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    run = tmp_path / "run"
    fake = FakeModel([RESEARCH_ANSWER, PERSPECTIVES_ANSWER, strategy_answer("probe_pkg"),
                      DESIGN_ANSWER])
    _patch_model(monkeypatch, fake)
    assert create.main(["--name", "probe_pkg", "--brief", "count to a target", "--single",
                        "--workdir", str(run)]) == 2
    assert console.main(["steer", "--run", str(run), "--kind", "correction",
                         "--note", "PROBE count in steps of two"]) == 0
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=reloop"]) == 0
    fake.answers = [json.dumps({"scope": "approach", "reason": "the plan"}),
                    strategy_answer("probe_pkg"), DESIGN_ANSWER]
    assert create.main(["--resume", str(run)]) == 2  # back at the gate with a new strategy
    graph = CreateMode().build()
    [classify] = prompts_of(fake.prompts, graph, "classify_reloop")
    assert "PROBE count in steps of two" in classify
    plans = prompts_of(fake.prompts, graph, "synthesize_strategy")
    assert len(plans) == 2
    assert "PROBE count in steps of two" not in plans[0]
    assert "## Approval gate feedback\nPROBE count in steps of two" in plans[1]
    # The perspectives were not fanned out again: the approach is planned from them.
    assert len(prompts_of(fake.prompts, graph, "strategy_director")) == 1
