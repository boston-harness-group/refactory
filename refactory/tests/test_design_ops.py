"""Tests for the steer → pick_gate_corrections → apply_corrections pipeline.

Each test that pins a fix fails without its corresponding change:
- T1: one-call verdict+correction through ``_steer`` is collected.
- T3b: two-call form (verdict first, note second) still works.
- T4: process-scoped, CEO-source, info-kind and another-gate corrections are
  not collected.
- T5: the card's command (no ``--kind``) auto-derives constraint via
  ``NOTE_KINDS`` and is collected.
- Bridge: bridge ``answer`` with feedback is collected (passes on main).
- Empty note: an empty ``--note`` in one call records neither verdict nor note.
- Two corrections: two correction notes before resume are both collected.
- Multi-line: a correction containing a ``## `` heading survives whole.
- Escaped boundary: a ``\\## [`` line reaches apply_corrections unescaped.
- C26: verdict, note and ``--resume`` in one steer call; a proceed's note is a
  correction on the CLI and the bridge; a correction given after the gate asked and
  before the proceed is collected on both runtimes, one given before it asked is not.
"""
from __future__ import annotations

from pathlib import Path

import pytest


# ── helpers ──────────────────────────────────────────────────────────────


class _Ctx:
    """Minimal stand-in for the gate evaluator's ctx argument."""

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.facts: dict[str, str] = {}

    def set_fact(self, name: str, value: str) -> None:
        self.facts[name] = value


def _written_later(path: Path, seconds: int = 5) -> None:
    """The file was written after what came before: its time moved ahead, as a design
    written after a note is (the ledger's times are whole seconds)."""
    import os
    import time

    later = time.time() + seconds
    os.utime(path, (later, later))


def _setup_run(tmp_path: Path) -> Path:
    """Create a minimal run directory with seeded ledger and gate visit."""
    run = tmp_path / "run"
    run.mkdir()
    # Create the files gate_strategy reads so the review hash is stable.
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery placeholder\n")
    from refactory_dsh.steering import Ledger
    ledger = Ledger.seed(run, "Build a tool.")
    ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    return run


# ── T1: single steer call with verdict + correction ─────────────────────


def test_single_steer_call_correction_collected(tmp_path):
    """One _steer call with verdict and correction collects the correction.

    Pins the one-call path end to end: the note is recorded with the verdict and
    pick_gate_corrections hands it to apply_corrections. (The note's place before or
    after the verdict no longer decides this since C26; the order itself is pinned by
    test_verdict_note_and_resume_in_one_command.)
    """
    from refactory_dsh.console import _steer
    from refactory_dsh.design_ops import pick_gate_corrections

    run = _setup_run(tmp_path)
    _steer(run, verdicts=["gate_strategy=proceed"], kind="correction", note="X")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    assert "X" in ctx.facts["gate_corrections"]
    assert "1" in ctx.facts["design_corrections_applied"]


# ── T3b: two-call form ──────────────────────────────────────────────────


def test_two_call_correction_collected(tmp_path):
    """A verdict in one call, then a correction in a later call, is collected.

    Passes on main: this pins the existing two-call behaviour.
    """
    from refactory_dsh.console import _steer
    from refactory_dsh.design_ops import pick_gate_corrections

    run = _setup_run(tmp_path)
    # First call: verdict only.
    _steer(run, verdicts=["gate_strategy=proceed"])
    # Second call: correction only.
    _steer(run, kind="constraint", note="use websockets")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    assert "use websockets" in ctx.facts["gate_corrections"]
    assert "1" in ctx.facts["design_corrections_applied"]


# ── T4: negative cases ──────────────────────────────────────────────────


def test_non_gate_corrections_not_collected(tmp_path):
    """Process-scoped, CEO-source, info-kind, and another-gate corrections
    are not collected.

    Sub-cases (a), (b), (c) pass on main (existing filtering).
    Sub-case (d) — another gate — catches a regression and fails on main.
    """
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    # (a) Process-scoped constraint after proceed verdict.
    run_a = tmp_path / "run_a"
    run_a.mkdir()
    (run_a / "design.md").write_text("# placeholder\n")
    (run_a / "delivery.md").write_text("delivery\n")
    ledger_a = Ledger.seed(run_a, "Build a tool.")
    ledger_a.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger_a.verdict("gate_strategy", "proceed", approval=True)
    ledger_a.note("constraint", "process thing", scope="process")
    ctx_a = _Ctx(run_a)
    assert pick_gate_corrections(ctx_a) == "skip"
    assert "0" in ctx_a.facts["design_corrections_applied"]

    # (b) Info note after proceed verdict.
    run_b = tmp_path / "run_b"
    run_b.mkdir()
    (run_b / "design.md").write_text("# placeholder\n")
    (run_b / "delivery.md").write_text("delivery\n")
    ledger_b = Ledger.seed(run_b, "Build a tool.")
    ledger_b.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger_b.verdict("gate_strategy", "proceed", approval=True)
    ledger_b.note("info", "just info")
    ctx_b = _Ctx(run_b)
    assert pick_gate_corrections(ctx_b) == "skip"
    assert "0" in ctx_b.facts["design_corrections_applied"]

    # (c) Correction after a non-gate_strategy verdict.
    run_c = tmp_path / "run_c"
    run_c.mkdir()
    (run_c / "design.md").write_text("# placeholder\n")
    (run_c / "delivery.md").write_text("delivery\n")
    ledger_c = Ledger.seed(run_c, "Build a tool.")
    ledger_c.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger_c.verdict("gate_design_review", "proceed", approval=True)
    ledger_c.note("correction", "fix the review")
    ctx_c = _Ctx(run_c)
    assert pick_gate_corrections(ctx_c) == "skip"
    assert "0" in ctx_c.facts["design_corrections_applied"]

    # (d) Correction written before the gate asked (an earlier step's), then a proceed.
    # One written after the gate asked is the approval's (C26), tested below.
    run_d = tmp_path / "run_d"
    run_d.mkdir()
    (run_d / "design.md").write_text("# placeholder\n")
    (run_d / "delivery.md").write_text("delivery\n")
    ledger_d = Ledger.seed(run_d, "Build a tool.")
    ledger_d.note("correction", "stale correction")
    _written_later(run_d / "design.md")
    ledger_d.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger_d.verdict("gate_strategy", "proceed", approval=True)
    ctx_d = _Ctx(run_d)
    assert pick_gate_corrections(ctx_d) == "skip"
    assert "0" in ctx_d.facts["design_corrections_applied"]


# ── T5: card command (no --kind) auto-derives kind ───────────────────────


def test_card_command_note_collected_without_explicit_kind(tmp_path):
    """The card's command omits --kind; NOTE_KINDS maps proceed→correction,
    which pick_gate_corrections collects.

    Pins the kind a note given with a proceed and no --kind records, and that
    pick_gate_corrections collects a note recorded that way.
    """
    from refactory_dsh.console import _steer
    from refactory_dsh.design_ops import pick_gate_corrections

    run = _setup_run(tmp_path)
    # kind="info" is the default when --kind is not given.
    _steer(run, verdicts=["gate_strategy=proceed"], kind="info",
           note="use websockets")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    assert "use websockets" in ctx.facts["gate_corrections"]
    assert "1" in ctx.facts["design_corrections_applied"]


# ── Bridge answer test ───────────────────────────────────────────────────


def test_bridge_answer_correction_collected(tmp_path):
    """The bridge's ``answer`` action writes verdict then note; pick collects it.

    Passes on main — the bridge already writes verdict before note.
    """
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    review = ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    # The bridge writes verdict then note, as steering.py main() does.
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    ledger.note("constraint", "use websockets")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    assert "use websockets" in ctx.facts["gate_corrections"]


# ── Empty note guard ─────────────────────────────────────────────────────


def test_empty_note_records_nothing(tmp_path):
    """An empty --note with a verdict records neither the verdict nor the note.

    Fails without the empty-note guard: with the reorder, the verdict would be
    written first and then Ledger.note would raise on the empty body, leaving a
    verdict without its paired note.
    """
    from refactory_dsh.console import _steer
    from refactory_dsh.steering import Ledger, SteeringError

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    entries_before = len(ledger.entries())

    with pytest.raises(SteeringError):
        _steer(run, verdicts=["gate_strategy=proceed"], kind="correction",
               note="   ")

    # Nothing was written.
    entries_after = len(ledger.entries())
    assert entries_after == entries_before


# ── Two corrections before resume ────────────────────────────────────────


def test_two_corrections_both_collected(tmp_path):
    """Two correction notes given between proceed and resume are both collected.

    Fails without the collect-all change: the old collector only grabs the
    first entry after the verdict.
    """
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.verdict("gate_strategy", "proceed", approval=True)
    ledger.note("correction", "first fix")
    ledger.note("correction", "second fix")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    assert "first fix" in ctx.facts["gate_corrections"]
    assert "second fix" in ctx.facts["gate_corrections"]
    assert "2" in ctx.facts["design_corrections_applied"]


# ── Multi-line correction with heading ───────────────────────────────────


def test_multiline_correction_survives_heading(tmp_path):
    """A correction whose body contains a ``## `` heading is not cut.

    Fails without parse_entries: the raw ``^## `` split treats the heading
    inside the note as a new entry boundary.
    """
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.verdict("gate_strategy", "proceed", approval=True)
    ledger.note("correction", "line one\n## Heading inside note\nline three")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    assert "line one" in ctx.facts["gate_corrections"]
    assert "## Heading inside note" in ctx.facts["gate_corrections"]
    assert "line three" in ctx.facts["gate_corrections"]


# ── Escaped boundary line ────────────────────────────────────────────────


def test_escaped_boundary_unescaped(tmp_path):
    r"""An escaped ``\## [`` line in a correction reaches gate_corrections unescaped.

    Fails without parse_entries: the raw split returns the escaped text verbatim.
    """
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.verdict("gate_strategy", "proceed", approval=True)
    ledger.note("correction", "fix this\n## [looks like a boundary] but is not\nand more")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    # The escaped line should be unescaped by parse_entries.
    assert "## [looks like a boundary] but is not" in ctx.facts["gate_corrections"]


# ── CEO-source correction not collected ──────────────────────────────────


def test_ceo_source_correction_not_collected(tmp_path):
    """A CEO-source correction is not a gate correction.

    Passes on main — tests the parse_entries-based collector's source filter.
    """
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.verdict("gate_strategy", "proceed", approval=True)
    ledger.note("correction", "ceo wants this", source="ceo")

    ctx = _Ctx(run)
    assert pick_gate_corrections(ctx) == "skip"
    assert "0" in ctx.facts["design_corrections_applied"]


# ── Fact count on proceed path (DSH-level) ───────────────────────────────


def test_count_fact_survives_on_proceed(tmp_path):
    """pick_gate_corrections sets '1 correction(s)' and apply_corrections
    does not overwrite it (produces entry removed).

    Fails without removing produces from apply_corrections: the executor
    overwrites the count with the full design.md text.
    """
    from refactory_dsh.console import _steer
    from refactory_dsh.design_ops import pick_gate_corrections

    run = _setup_run(tmp_path)
    _steer(run, verdicts=["gate_strategy=proceed"], kind="correction",
           note="fix the API")

    ctx = _Ctx(run)
    result = pick_gate_corrections(ctx)
    assert result == "proceed"
    assert ctx.facts["design_corrections_applied"] == "1 correction(s)"


def test_apply_corrections_updates_every_part_a_correction_touches():
    """The builder reads the whole design, so a correction must not leave ## Changes or
    ## Docs stating what it overrides (a lab run's corrected design kept a stale Changes
    entry). The prompt asks for every touched part -- the light template's sections and
    any optional one the design has -- keeps the untouched sections and the structure,
    and records the corrections in their own section."""
    from refactory_dsh.design import DesignMode

    prompt = " ".join(DesignMode().build().nodes["apply_corrections"].prompt_template.split())
    assert "Do not change the ## Docs section" not in prompt
    assert "## Summary, ## Changes and ## Tests, and any optional section" in prompt
    assert "(such as ## Rule and sites or ## Docs)" in prompt
    assert "add a `## Corrections at approval` section" in prompt
    assert "Leave no part stating what a correction overrides" in prompt
    assert "keep the document's section headings and structure" in prompt


# ── dm-226: a correction given after the gate is applied, never dropped ──────


def _approved(tmp_path: Path, *corrections: str) -> tuple[Path, "_Ctx"]:
    """A run whose design gate_strategy approved (the answer used, as the gate uses it),
    with ``corrections`` given before the gate went on, and pick_corrections run once."""
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    entry = ledger.verdict("gate_strategy", "proceed")
    for text in corrections:
        ledger.note("correction", text)
    ledger.take_verdict("gate_strategy", entry["scope"], ["proceed", "reloop"])
    ctx = _Ctx(run)
    pick_gate_corrections(ctx)
    return run, ctx


def test_a_correction_after_the_gate_went_on_is_picked_and_applied_on_the_next_visit(tmp_path):
    """dm-226: the gate used its answer (verdict-use) and pick_corrections ran; a correction
    given then is picked the next time a send-back passes pick_corrections, beside the ones
    already applied, and only once."""
    from refactory_dsh.design_ops import (CORRECTIONS_PICKED, pick_gate_corrections,
                                          unapplied_corrections)
    from refactory_dsh.steering import Ledger

    run, ctx = _approved(tmp_path, "use websockets")
    assert ctx.facts["gate_corrections"] == "- use websockets"
    assert unapplied_corrections(run, ctx.facts) == []
    (run / "design.md").write_text("# corrected once\n")
    Ledger(run).note("correction", "log every reconnect")
    assert unapplied_corrections(run, ctx.facts) == ["log every reconnect"]

    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use websockets\n\n- log every reconnect"
    assert ctx.facts["design_corrections_applied"] == "2 correction(s)"
    # The backup keeps the design as it was approved, before any correction.
    assert (run / "design.md.pre_corrections").read_text() == "# placeholder\n"
    assert unapplied_corrections(run, ctx.facts) == []
    # Nothing new: the next send-back skips the agent and keeps every correction.
    assert pick_gate_corrections(ctx) == "skip"
    assert ctx.facts["gate_corrections"] == "- use websockets\n\n- log every reconnect"
    assert CORRECTIONS_PICKED in ctx.facts


def test_a_correction_after_the_answer_was_used_but_before_the_pick_is_picked(tmp_path):
    """The gate's answer used (verdict-use) used to close the window, so a correction given
    between it and pick_corrections was dropped."""
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    entry = ledger.verdict("gate_strategy", "proceed")
    ledger.take_verdict("gate_strategy", entry["scope"], ["proceed", "reloop"])
    ledger.note("correction", "late but before the pick")
    ctx = _Ctx(run)
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- late but before the pick"


def test_a_design_approved_again_has_every_correction_applied_again(tmp_path):
    """A reloop at gate_strategy rewrites design.md: the next approval applies its
    corrections from scratch, not only the new ones."""
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run, ctx = _approved(tmp_path, "use websockets")
    assert pick_gate_corrections(ctx) == "skip"
    # Reapproved with no new correction: the rewritten design still needs the old one.
    Ledger(run).verdict("gate_strategy", "proceed", approval=True)
    (run / "design.md").write_text("# redone\n")
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use websockets"
    assert (run / "design.md.pre_corrections").read_text() == "# redone\n"
    Ledger(run).note("correction", "and log reconnects")
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use websockets\n\n- and log reconnects"


@pytest.mark.parametrize("where, applies", [({"status": "executing", "nodes": ["qa_director"]}, True),
                                            ({"status": "executing", "nodes": ["deliver"]}, False),
                                            ({"status": "executing", "nodes": [],
                                              "running_nodes": [{"id": "deliver", "kind": "operation"}]},
                                             False),
                                            ({"status": "done"}, False)])
def test_steer_says_what_becomes_of_a_correction_given_after_the_gate(tmp_path, where, applies):
    """Steer no longer answers a bare "Note recorded" for a correction the gate's pick has
    passed: it says the correction is applied before the builder's next round, or that a
    run past its final review will not build it."""
    import json as _json

    from refactory_dsh import readable
    from refactory_dsh.console import _steer

    run, ctx = _approved(tmp_path, "use websockets")
    (run / "facts.json").write_text(_json.dumps(ctx.facts))
    (run / ".refactory").mkdir(exist_ok=True)
    (run / ".refactory/spine-status.json").write_text(_json.dumps(where))
    payload = _steer(run, kind="correction", note="log every reconnect")
    payload["recorded_note"], payload["recorded_kind"] = "log every reconnect", "correction"
    text = readable.format_steer(payload)
    assert payload["late_correction"]["applied"] is applies
    assert payload["late_correction"]["pending"] == ["log every reconnect"]
    assert ("applied the next time the builder is sent back" in text) is applies
    assert ("will not build this correction" in text) is (not applies)
    # Before the gate's pick, and for a note that is not a correction, it says nothing more.
    assert "late_correction" not in _steer(run, kind="info", note="fyi")
    (run / "facts.json").write_text("{}")
    assert "late_correction" not in _steer(run, kind="correction", note="another")


#: The send-backs to the builder: each goes through pick_corrections (dm-226).
SEND_BACKS = ("prepare_check", "gate_check", "gate_judges", "delivery_gate")
LATE = "name the reconnect counter reconnects"


def test_every_send_back_to_the_builder_goes_through_pick_corrections_on_both_runtimes():
    from refactory_dsh import lowering
    from refactory_dsh.design import DesignMode

    for edges in (DesignMode().build().edges,
                  lowering.to_workflow(DesignMode().state_dict()).edges):
        found = {(edge.source, edge.target, edge.condition) for edge in edges}
        assert {(gate, "pick_corrections", "reloop") for gate in SEND_BACKS} <= found
        assert {(s, c) for s, t, c in found if t == "emit"} == {
            ("pick_corrections", "skip"), ("show_corrections", None),
            ("prepare_check", "fixup")}


@pytest.mark.usefixtures("fake_gh")
def test_on_the_walker_a_correction_given_during_the_reviews_is_built_before_delivery(
        tmp_path, monkeypatch):
    """dm-226 on the walker: the person corrects the approved design while the first
    attempt is built. The overwatch's gate does not pass the attempt built without it;
    the send-back goes through pick_corrections, apply_corrections writes it into
    design.md, the builder builds it, and the pull request lists it."""
    import test_self_check as T
    from refactory_dsh.steering import Ledger
    from tests_support import (DESIGN_DOC_ANSWER, REVIEW_ANSWERS,
                               FakeModel, render)

    T._Chunks(monkeypatch, fails=set())
    run = tmp_path / "run"
    run.mkdir()
    Ledger.seed(run, "a tool")
    Ledger(run).verdict("gate_strategy", "proceed", approval=True)
    corrected = DESIGN_DOC_ANSWER + f'\n## Corrections at approval\n\n- "{LATE}" — § Changes\n'

    class Steered(FakeModel):
        steered = False

        def complete(self, prompt, *, system="", workdir=None, **workspace):
            if T.EMIT in prompt and not self.steered:
                self.steered = True
                Ledger(run).note("correction", LATE)
            return super().complete(prompt, system=system, workdir=workdir, **workspace)

    second = render({"tool.py": "VERSION = 1\nNAME = 'tool'\nreconnects = 0\n"})
    first = render({"tool.py": "VERSION = 1\nNAME = 'tool'\n"})
    model = Steered([*T._answers(first), corrected, second, *REVIEW_ANSWERS[:2],
                     REVIEW_ANSWERS[2]])
    result = T._design(run, model, T._target(tmp_path / "repo", T.PINNED))
    assert result.exit_ok, result.error
    applied = [p for p in model.prompts if "corrections when approving the design, or since" in p]
    assert len(applied) == 1 and LATE in applied[0]
    assert sum(T.EMIT in p for p in model.prompts) == 2
    assert sum("You are the judge." in p for p in model.prompts) == 2
    assert LATE in result.facts["gate_corrections"]
    assert LATE in (run / "design.md").read_text()
    assert f"- {LATE}" in (run / "pull-request.md").read_text()


@pytest.mark.usefixtures("fake_gh")
def test_on_the_spine_steer_then_the_overwatch_gate_then_pick_corrections_apply_it(
        tmp_path, monkeypatch):
    """dm-226 on the spine, node by node and through the CLI: pick_corrections has run;
    `refactory steer --kind correction` says the correction is applied before the
    builder's next round; gate_judges sends the attempt back; pick_corrections, the
    send-back's next node, picks it for apply_corrections."""
    import json as _json
    import subprocess

    import test_self_check as T
    from refactory_dsh.design_ops import CORRECTIONS_PICKED, __name__ as ops
    from refactory_dsh.paths import REPO_ROOT
    from refactory_dsh.steering import Ledger

    run = T._spine_run(T._target(tmp_path / "repo", T.PINNED), tmp_path, monkeypatch,
                       "abcdef700070")
    ledger = Ledger.seed(run, "a tool")
    ledger.verdict("gate_strategy", "proceed", approval=True)
    (run / "design.md").write_text("# placeholder\n")
    code, out, err = T._node(run, f"{ops}:pick_gate_corrections", "pick_corrections", "gate",
                             monkeypatch)
    assert code == 0 and T._label(out) == "skip", err
    assert CORRECTIONS_PICKED in T._facts(run)
    (run / ".refactory").mkdir(exist_ok=True)
    (run / ".refactory/spine-status.json").write_text(_json.dumps(
        {"status": "executing", "nodes": ["qa_director"]}))

    said = subprocess.run([str(REPO_ROOT / ".venv/bin/refactory"), "steer", "--run", str(run),
                           "--note", LATE, "--kind", "correction"],
                          capture_output=True, text=True, timeout=300)
    assert said.returncode == 0, said.stderr
    assert "Note recorded (correction)." in said.stdout
    assert "applied the next time the builder is sent back" in said.stdout

    code, out, err = T._node(run, f"{ops}:gate_judges", "gate_judges", "gate", monkeypatch)
    assert code == 0 and T._label(out) == "reloop", (out, err)
    assert LATE in out and LATE in T._facts(run)["qa_gate"]
    code, out, err = T._node(run, f"{ops}:pick_gate_corrections", "pick_corrections", "gate",
                             monkeypatch)
    assert code == 0 and T._label(out) == "proceed", err
    assert T._facts(run)["gate_corrections"] == f"- {LATE}"


# ── a send-back reopens exactly its cycle, on both runtimes (dm-226 review) ──


def _nested():
    """``S → H{proceed: H2, skip: B, reloop: S}``, ``H2{a: A, b: B}``, ``A → B → X{reloop: H,
    proceed: E}``: a send-back from X onto the gate H, which routes through another gate."""
    from refactory_dsh import nn

    graph = nn.Graph()
    for node in ("S", "A", "B", "E"):
        graph.add(nn.Node(node, "op", call="m:f"))
    for gate in ("H", "H2", "X"):
        graph.add(nn.Node(gate, "gate", evaluator="m:g", max_iterations=3))
    for source, target, condition in [("S", "H", None), ("H", "H2", "proceed"), ("H", "B", "skip"),
                                      ("H", "S", "reloop"), ("H2", "A", "a"), ("H2", "B", "b"),
                                      ("A", "B", None), ("B", "X", None), ("X", "H", "reloop"),
                                      ("X", "E", "proceed")]:
        graph.connect(source, target, condition)
    return graph


def _reopened(graph, completed: list[str], gate: str, target: str) -> list[str]:
    from refactory_dsh.nn.record import RunRecord

    record = RunRecord(completed=list(completed))
    record.gate(graph, gate, "reloop", target=target, retry=True, reason="why")
    return [node for node in completed if node not in record.completed]


def test_on_the_walker_a_send_back_reopens_the_cycle_through_nested_gates_and_nothing_else():
    """A, behind the head gate's route through H2, is reopened; S, which the head gate's
    own retry reaches, and E, outside the cycle, are not."""
    graph = _nested()
    done = ["S", "H", "H2", "A", "B", "E"]
    assert sorted(_reopened(graph, done, "X", "H")) == ["A", "B", "H", "H2"]


def test_on_the_walker_design_send_backs_reopen_the_whole_round_and_only_it():
    from refactory_dsh.design import DesignMode

    graph = DesignMode().build()
    before = ["gate_strategy", "pick_corrections", "apply_corrections", "emit", "materialise",
              "prepare_check", "fork_qa", "code_reviewer", "check", "join_qa", "gate_check",
              "synthesize_qa", "audit_corrections",
              "overwatch", "read_overwatch", "gate_judges", "report", "deliver"]
    after_check = _reopened(graph, before, "gate_check", "pick_corrections")
    assert {"fork_qa", "code_reviewer", "check", "join_qa", "emit"} <= set(after_check)
    assert not {"gate_strategy", "report", "deliver", "synthesize_qa"} & set(after_check)
    after_delivery = _reopened(graph, before, "delivery_gate", "pick_corrections")
    assert {"report", "deliver", "emit", "gate_judges", "overwatch"} <= set(after_delivery)
    assert "gate_strategy" not in after_delivery


def test_a_gates_visit_feedback_is_spent_when_it_decides_on_the_walker():
    from refactory_dsh.nn.record import RunRecord

    graph = _nested()
    record = RunRecord(completed=["S", "H", "H2", "A", "B"])
    record.gate(graph, "X", "reloop", target="H", retry=True, reason="sent back")
    assert record.feedback == {"H": "sent back"}
    record.gate(graph, "H", "skip", target="B", retry=False)
    assert record.feedback == {}


def test_a_pending_verdict_after_the_approval_neither_unapplies_nor_drops_corrections(tmp_path):
    """A steered gate_strategy answer given mid-build, never used by the gate, is not a new
    approval: proceed does not re-apply the corrections (or overwrite the backup), and a
    stray reloop does not drop the ones given after it."""
    from refactory_dsh.design_ops import pick_gate_corrections, unapplied_corrections
    from refactory_dsh.steering import Ledger

    run, ctx = _approved(tmp_path, "use websockets")
    (run / "design.md").write_text("# corrected\n")
    Ledger(run).verdict("gate_strategy", "proceed")
    assert unapplied_corrections(run, ctx.facts) == []
    assert pick_gate_corrections(ctx) == "skip"
    assert (run / "design.md.pre_corrections").read_text() == "# placeholder\n"
    Ledger(run).verdict("gate_strategy", "reloop")
    Ledger(run).note("correction", "log every reconnect")
    assert unapplied_corrections(run, ctx.facts) == ["log every reconnect"]
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use websockets\n\n- log every reconnect"


def test_the_same_correction_given_again_is_applied_again(tmp_path):
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run, ctx = _approved(tmp_path, "use websockets")
    Ledger(run).note("correction", "use websockets")
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use websockets\n\n- use websockets"


@pytest.mark.usefixtures("fake_gh")
def test_steer_on_a_finished_walker_run_says_it_will_not_build_the_correction(tmp_path, monkeypatch):
    """The walker records where it stands as the spine does, so steer answers alike."""
    import test_self_check as T
    from refactory_dsh import readable
    from refactory_dsh.console import _steer
    from refactory_dsh.steering import Ledger
    from tests_support import FakeModel, render

    T._Chunks(monkeypatch, fails=set())
    run = tmp_path / "run"
    run.mkdir()
    Ledger.seed(run, "a tool")
    Ledger(run).verdict("gate_strategy", "proceed", approval=True)
    model = FakeModel(T._answers(render({"tool.py": "VERSION = 1\nNAME = 'tool'\n"})))
    assert T._design(run, model, T._target(tmp_path / "repo", T.PINNED)).exit_ok
    payload = _steer(run, kind="correction", note=LATE)
    payload["recorded_note"], payload["recorded_kind"] = LATE, "correction"
    assert payload["late_correction"]["applied"] is False
    assert "will not build this correction" in readable.format_steer(payload)


# ── inactivity / backstop timeout tests ──────────────────────────────────


def test_check_failure_kind_returns_check_timeout_for_inactivity():
    """check_failure_kind returns 'check_timeout' for inactivity timeouts, not 'uncertain'."""
    from refactory_dsh.authoring_evidence import check_failure_kind
    from refactory_dsh.sandbox import SandboxResult

    result = SandboxResult(ok=False, timed_out=True, returncode=124, timeout_kind="inactivity")
    assert check_failure_kind(result) == "check_timeout"


def test_check_failure_kind_returns_check_timeout_for_backstop():
    """check_failure_kind returns 'check_timeout' for backstop timeouts."""
    from refactory_dsh.authoring_evidence import check_failure_kind
    from refactory_dsh.sandbox import SandboxResult

    result = SandboxResult(ok=False, timed_out=True, returncode=124, timeout_kind="backstop")
    assert check_failure_kind(result) == "check_timeout"


def test_check_failure_kind_returns_uncertain_for_budget_timeout():
    """check_failure_kind returns 'uncertain' for budget-exhaustion timeouts (no timeout_kind)."""
    from refactory_dsh.authoring_evidence import check_failure_kind
    from refactory_dsh.sandbox import SandboxResult

    result = SandboxResult(ok=False, timed_out=True, returncode=124, timeout_kind=None)
    assert check_failure_kind(result) == "uncertain"


class _FullCtx(_Ctx):
    """Extended ctx for _full_check tests with write_text, write_json, knob, etc.

    Enforces the same write guard as the production ``OpContext._note_write``:
    ``write_text`` and ``write_json`` raise when the file is not in
    ``declared_writes``.  Tests must pass the same declared writes as the
    graph node uses (``check_writes`` from ``design.py``), so removing a
    file from the declaration breaks the test.
    """

    def __init__(self, workdir: Path, *, declared_writes: tuple[str, ...] = ()) -> None:
        super().__init__(workdir)
        self.knobs_dict: dict[str, int | str] = {}
        self.budget = None
        self._written: dict[str, str] = {}
        self._declared_writes = declared_writes

    def _check_write(self, name: str) -> None:
        if not self._declared_writes:
            return
        for declared in self._declared_writes:
            if name == declared or name.startswith(declared.rstrip("/") + "/"):
                return
        raise RuntimeError(
            f"write guard: {name!r} is not in declared writes {list(self._declared_writes)}"
        )

    def knob(self, name: str, default: int | str = 0) -> int | str:
        return self.knobs_dict.get(name, default)

    def write_text(self, name: str, text: str) -> None:
        self._check_write(name)
        (self.workdir / name).write_text(text)
        self._written[name] = text

    def write_json(self, name: str, data: object) -> None:
        import json
        self._check_write(name)
        (self.workdir / name).write_text(json.dumps(data))

    def read_json(self, name: str, default: object = None) -> object:
        import json
        try:
            return json.loads((self.workdir / name).read_text())
        except (OSError, json.JSONDecodeError):
            return default

    def path(self, name: str) -> Path:
        return self.workdir / name


def _check_writes_tuple() -> tuple[str, ...]:
    """The declared writes for the check node, read from the design graph.

    Kept here so the tests exercise the same write guard the production
    ``OpContext._note_write`` enforces.  If a file is removed from the
    declaration, the test that writes it fails with a write-guard error.
    """
    from refactory_dsh.design import DesignMode
    mode = DesignMode()
    graph = mode.build()
    # The "check" node has the check_writes tuple in its writes.
    check_node = graph.nodes["check"]
    return tuple(check_node.writes)


def test_timed_out_check_stops_the_build_loop_for_a_draft(tmp_path, monkeypatch):
    """A check returning SandboxResult(timed_out=True, timeout_kind='inactivity') stops
    the build loop (BuildLoopStop, which its callers make a draft through
    `_draft_for_stop`), not stop_unrepairable; the check's last output is the validation.

    Uses the production check_writes as the write guard, so removing
    timeout-output.txt from the declaration crashes the test.
    """
    from refactory_dsh.run import BuildLoopStop
    from refactory_dsh.sandbox import SandboxResult
    from refactory_dsh.design_ops import _full_check
    from refactory_dsh import authoring_evidence as evidence
    from refactory_dsh import worktree

    ctx = _FullCtx(tmp_path, declared_writes=_check_writes_tuple())
    ctx.facts["check"] = "echo test"
    ctx.facts["name"] = "test-run"
    ctx.facts["commit"] = ""
    ctx.facts["attempts_used"] = 1
    ctx.knobs_dict = {"check_timeout_s": 180}

    # Mock run_check to return a timed-out result
    monkeypatch.setattr("refactory_dsh.repo_change.run_check",
        lambda ctx_arg, command, timeout, **kw: SandboxResult(
            ok=False, timed_out=True, returncode=124,
            timeout_kind="inactivity", timeout_s=180,
            stdout="test output line 1\ntest output line 2\n",
            stderr="", elapsed_s=180.0,
        ))
    # Mock evidence.record (needs artifact dir) and worktree.recorded
    monkeypatch.setattr(evidence, "record", lambda ctx, outcome: outcome)
    monkeypatch.setattr(worktree, "recorded", lambda workdir: None)

    with pytest.raises(BuildLoopStop, match="Check did not finish.*inactivity"):
        _full_check(ctx, "echo test", 180, {}, None, beside_reviews=False)

    # The check node declares no draft_delivery: the gates after it set that.
    assert "draft_delivery" not in ctx.facts
    assert "inactivity" in ctx.facts["validation"]
    assert "[stdout] test output line 2" in ctx.facts["validation"]


def test_timeout_output_txt_written_next_to_check(tmp_path, monkeypatch):
    """When a check times out with timeout_kind, timeout-output.txt is written.

    Uses the production check_writes write guard so removing timeout-output.txt
    from design.py check_writes crashes this test with a write-guard error.
    """
    from refactory_dsh.sandbox import SandboxResult
    from refactory_dsh.design_ops import _full_check
    from refactory_dsh import authoring_evidence as evidence
    from refactory_dsh import worktree

    ctx = _FullCtx(tmp_path, declared_writes=_check_writes_tuple())
    ctx.facts["check"] = "echo test"
    ctx.facts["name"] = "test-run"
    ctx.facts["commit"] = ""
    ctx.facts["attempts_used"] = 1
    ctx.knobs_dict = {"check_timeout_s": 180}

    monkeypatch.setattr("refactory_dsh.repo_change.run_check",
        lambda ctx_arg, command, timeout, **kw: SandboxResult(
            ok=False, timed_out=True, returncode=124,
            timeout_kind="inactivity", timeout_s=180,
            stdout="line_1\nline_2\nline_3\n",
            stderr="err_line\n", elapsed_s=180.0,
        ))
    monkeypatch.setattr(evidence, "record", lambda ctx, outcome: outcome)
    monkeypatch.setattr(worktree, "recorded", lambda workdir: None)

    from refactory_dsh.run import BuildLoopStop

    with pytest.raises(BuildLoopStop):
        _full_check(ctx, "echo test", 180, {}, None, beside_reviews=False)

    timeout_output = (tmp_path / "timeout-output.txt").read_text()
    assert "[stdout] line_1" in timeout_output
    assert "[stderr] err_line" in timeout_output
    assert "inactivity" in timeout_output


# ── C26: one command at the gate, and one kind for a proceed's note ──────────


def _graph_run(tmp_path: Path) -> Path:
    """A spine run stopped at gate_strategy, as `steer --resume` finds one."""
    import json as _json

    run = _setup_run(tmp_path)
    (run / ".refactory").mkdir()
    (run / ".refactory/spine-status.json").write_text(_json.dumps(
        {"status": "refused", "nodes": ["gate_strategy"]}))
    return run


def test_verdict_note_and_resume_in_one_command(tmp_path, monkeypatch, capsys):
    """`steer --verdict gate_strategy=proceed --note ... --resume` is the whole answer: the
    verdict, then the note, are in the ledger before the run is resumed, the note is a
    correction, and the output does not tell the person to resume again."""
    import json as _json

    from refactory_dsh import console, graph_control
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = _graph_run(tmp_path)
    resumed: list[tuple[Path, str, list[str]]] = []

    def request(root, action, **_):
        resumed.append((Path(root), action, [e["kind"] for e in Ledger(root).entries()]))
        return {"action": action, "status": "queued", "message": "Recovery requested."}

    monkeypatch.setattr(graph_control, "request", request)
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=proceed",
                         "--note", "use Decimal", "--resume"]) == 0
    out = _json.loads(capsys.readouterr().out)["text"]
    [(root, action, kinds)] = resumed
    assert (root, action) == (run, "resume")
    assert kinds[-2:] == ["verdict", "correction"], kinds
    assert "Recorded verdict gate_strategy=proceed" in out
    assert "Note recorded (correction)." in out
    assert "Resumed the run: Recovery requested." in out
    assert "Continue the run" not in out
    ctx = _Ctx(run)
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use Decimal"


def test_a_verdict_without_resume_still_says_how_to_continue(tmp_path, monkeypatch, capsys):
    import json as _json

    from refactory_dsh import console

    run = _graph_run(tmp_path)
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=proceed"]) == 0
    out = _json.loads(capsys.readouterr().out)["text"]
    assert f"Continue the run:\n  refactory graph-control resume --run {run}" in out
    assert "Resumed the run" not in out


def test_a_verdict_a_live_run_waiting_at_the_gate_reads_says_nothing_to_resume(tmp_path, capsys):
    """A live run waiting at the gate reads `steer --verdict` itself within a second, so
    telling the person to resume it sends them to a command the run does not need."""
    import json as _json
    import os

    from refactory_dsh import console

    run = _graph_run(tmp_path)
    (run / ".refactory/spine-status.json").write_text(_json.dumps(
        {"status": "waiting_user", "nodes": ["gate_strategy"], "owner_pid": os.getpid()}))
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=proceed"]) == 0
    payload = _json.loads(capsys.readouterr().out)
    assert payload["read_by_run"] is True
    assert "reads the answer itself; nothing to resume" in payload["text"]
    assert "Continue the run" not in payload["text"]


def _gate_graph(run: Path) -> None:
    """The run's lowered graph: one `user` gate routing reloop or proceed."""
    import json as _json

    (run / "graphs").mkdir(exist_ok=True)
    (run / "graphs/design.graph.json").write_text(_json.dumps({
        "nodes": {"gate_strategy": {"_type": "GateNode", "evaluator_type": "user", "gate_prompt": "approve?"},
                  "redo": {"_type": "OpNode"}, "build": {"_type": "OpNode"}},
        "edges": [{"source": "gate_strategy", "target": "redo", "condition": "reloop"},
                  {"source": "gate_strategy", "target": "build", "condition": "proceed"}],
    }))


def test_steer_gates_names_the_waiting_gate_and_the_command_that_answers_it(tmp_path, capsys):
    """`steer --gates` printed only the ledger's size: the gate list was in the JSON alone."""
    import json as _json

    from refactory_dsh import console

    run = _graph_run(tmp_path)
    _gate_graph(run)
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "--gates"]) == 0
    payload = _json.loads(capsys.readouterr().out)
    assert [gate["id"] for gate in payload["gates"]] == ["gate_strategy"]
    assert "Waiting for your answer at gate_strategy (verdicts: reloop, proceed)." in payload["text"]
    assert (f'refactory steer --run {run} --verdict gate_strategy=<reloop|proceed> [--note "..."]'
            in payload["text"])


def test_steer_gates_says_when_no_gate_waits(tmp_path, capsys):
    import json as _json

    from refactory_dsh import console

    run = _graph_run(tmp_path)
    _gate_graph(run)
    (run / ".refactory/spine-status.json").write_text(_json.dumps({"status": "executing", "nodes": ["build"]}))
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "--gates"]) == 0
    assert "No gate is waiting for your answer." in _json.loads(capsys.readouterr().out)["text"]


def _bridge(run: Path, monkeypatch, capsys, **request) -> dict:
    """One call of the gate bridge the spine (GUI, panel, terminal) answers through."""
    import io
    import json as _json

    from refactory_dsh import steering

    reads = ["delivery.md", "design.md"]
    body = {"gate": "gate_strategy", "reads": reads, "labels": ["proceed", "reloop"], **request}
    if "review" not in body:
        body["review"] = steering.Ledger(run).review("gate_strategy", reads)
    monkeypatch.chdir(run)
    monkeypatch.setattr("sys.stdin", io.StringIO(_json.dumps(body)))
    capsys.readouterr()
    assert steering.main() == 0, capsys.readouterr().err
    return _json.loads(capsys.readouterr().out)


def test_a_proceeds_note_is_a_correction_on_the_cli_and_the_bridge(tmp_path, monkeypatch, capsys):
    """The same answer records the same kind on both gate-answer paths: before, the CLI
    recorded a proceed's note as a constraint and the bridge as a correction."""
    from refactory_dsh.console import _steer
    from refactory_dsh.steering import Ledger

    (tmp_path / "cli").mkdir()
    (tmp_path / "bridge").mkdir()
    cli = _setup_run(tmp_path / "cli")
    payload = _steer(cli, verdicts=["gate_strategy=proceed"], kind="info", note="use Decimal")
    assert payload["_effective_kind"] == "correction"
    assert Ledger(cli).entries()[-1]["kind"] == "correction"

    bridge = _setup_run(tmp_path / "bridge")
    _bridge(bridge, monkeypatch, capsys, action="answer", verdict="proceed",
            feedback="use Decimal")
    assert Ledger(bridge).entries()[-1]["kind"] == "correction"
    assert Ledger(bridge).entries()[-1]["text"] == "use Decimal"


# ── C26: a correction given while the gate asks, before the proceed ─────────


def test_a_correction_given_before_the_proceed_is_collected(tmp_path):
    """The person types the correction first and approves after (`steer --note`, then
    `steer --verdict`): the correction is the approval's, not dropped."""
    from refactory_dsh.console import _steer
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    _steer(run, kind="correction", note="use Decimal")
    entry = _steer(run, verdicts=["gate_strategy=proceed"])
    # As the gate uses the answer when the run resumes.
    scope = entry["recorded_scopes"]["gate_strategy=proceed"]
    assert Ledger(run).take_verdict("gate_strategy", scope, ["proceed", "reloop"]) == "proceed"
    ctx = _Ctx(run)
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use Decimal"
    assert ctx.facts["design_corrections_applied"] == "1 correction(s)"


def test_a_correction_given_before_the_gate_asked_is_not_collected(tmp_path):
    """A note recorded before the gate's visit belongs to an earlier step."""
    from refactory_dsh.design_ops import gate_corrections_due, pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, "Build a tool.")
    ledger.note("correction", "said while the design was drafted")
    _written_later(run / "design.md")
    review = ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.note("correction", "use Decimal")
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    assert [text for _, text in gate_corrections_due(run)[1]] == ["use Decimal"]
    ctx = _Ctx(run)
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use Decimal"


def test_a_gate_asked_again_without_an_answer_keeps_what_was_said(tmp_path):
    """A walked run resumed with no verdict, or a spine gate asked again after the person's
    text was a reply, visits the gate again: it is the same question, so the correction
    given at the first ask still counts."""
    from refactory_dsh.design_ops import gate_corrections_due
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    ledger.note("correction", "use Decimal")
    review = ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    assert [e["kind"] for e in ledger.entries()].count("gate-visit") == 2
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    assert [text for _, text in gate_corrections_due(run)[1]] == ["use Decimal"]


def test_a_reloop_closes_the_window_and_its_note_is_not_reapplied(tmp_path):
    """Said before a reloop, it was that reloop's feedback: the redesign took it, and the
    next approval does not collect it again. Nor does a note on another gate's visit."""
    from refactory_dsh.design_ops import gate_corrections_due
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    ledger.note("correction", "rethink the storage")
    review = ledger.review("gate_strategy", ["design.md", "delivery.md"])
    ledger.verdict("gate_strategy", "reloop", review=review, answered=True)
    (run / "design.md").write_text("# redone\n")
    ledger.visit("delivery_gate", ["design.md"])
    ledger.note("correction", "said at another gate")
    review = ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    ledger.note("correction", "use Decimal")
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    assert [text for _, text in gate_corrections_due(run)[1]] == ["use Decimal"]


def test_process_and_ceo_notes_while_the_gate_asks_are_not_collected(tmp_path):
    from refactory_dsh.design_ops import gate_corrections_due
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    ledger.note("correction", "process thing", scope="process")
    ledger.note("correction", "ceo thing", source="ceo")
    ledger.note("info", "just info")
    ledger.note("constraint", "no new dependencies")
    review = ledger.review("gate_strategy", ["design.md", "delivery.md"])
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    assert [text for _, text in gate_corrections_due(run)[1]] == ["no new dependencies"]


@pytest.mark.parametrize("answer", ["bridge", "panel"])
def test_on_the_spine_a_correction_before_the_answer_is_collected(tmp_path, monkeypatch, capsys,
                                                                  answer):
    """The spine's gate asks through the bridge (`begin` records the visit); the person's
    note box or typed text records a correction; then the person approves, through the
    question (`answer`) or the panel's steer verdict the gate polls for (`poll`)."""
    from refactory_dsh.console import _steer
    from refactory_dsh.design_ops import pick_gate_corrections
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# placeholder\n")
    (run / "delivery.md").write_text("delivery\n")
    Ledger.seed(run, "Build a tool.")
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    assert begun["verdict"] == ""
    _steer(run, kind="correction", note="use Decimal")
    if answer == "bridge":
        _bridge(run, monkeypatch, capsys, action="answer", review=begun["review"], verdict="proceed")
    else:
        _steer(run, verdicts=["gate_strategy=proceed"])
        polled = _bridge(run, monkeypatch, capsys, action="poll", review=begun["review"])
        assert polled["verdict"] == "proceed"
    ctx = _Ctx(run)
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use Decimal"


@pytest.mark.usefixtures("fake_gh")
def test_on_the_walker_a_correction_before_the_proceed_reaches_apply_corrections(
        tmp_path, monkeypatch, capsys):
    """design stops at gate_strategy; the person says the correction, then approves, then
    resumes: apply_corrections gets it and the pull request lists it."""
    from refactory_dsh import console, design
    from test_walker_gate_core import POST_GATE_PROCEED, PRE_GATE, _patch_model
    from tests_support import DESIGN_DOC_ANSWER, FakeModel

    run = tmp_path / "probe_run"
    fake = FakeModel(list(PRE_GATE))
    _patch_model(monkeypatch, fake)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--name", "probe_tool", "--brief", "a tool", "--check", "python tool.py",
                        "--no-worktree", "--workdir", str(run)]) == 2
    assert console.main(["steer", "--run", str(run), "--kind", "correction",
                         "--note", "PROBE use Decimal"]) == 0
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=proceed"]) == 0
    fake.answers = [DESIGN_DOC_ANSWER, *POST_GATE_PROCEED]
    assert design.main(["--resume", str(run)]) == 0
    applied = [p for p in fake.prompts if "corrections when approving the design, or since" in p]
    assert len(applied) == 1 and "- PROBE use Decimal" in applied[0]
    import json as _json
    assert _json.loads((run / "facts.json").read_text())["gate_corrections"] == "- PROBE use Decimal"


# ── review follow-ups: what closes the window, and a retried answer ──────────


def test_an_expired_steered_verdict_drops_what_was_said_before_it(tmp_path):
    """A steered proceed whose review changed before the gate used it expires: it closes
    the window, so a note typed before it is not the next approval's correction. The gate
    asks again (a new visit: the pending answer no longer matches), and what is said
    then is."""
    from refactory_dsh.design_ops import gate_corrections_due
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    ledger.note("correction", "said before the expired answer")
    entry = ledger.verdict("gate_strategy", "proceed")
    (run / "design.md").write_text("# changed under the answer\n")
    review = ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    assert ledger.take_verdict("gate_strategy", review, ["proceed", "reloop"]) == ""
    assert entry["id"] in ledger.path.read_text() and "consumed: expired" in ledger.path.read_text()
    ledger.note("correction", "use Decimal")
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    assert [text for _, text in gate_corrections_due(run)[1]] == ["use Decimal"]


def test_a_verdict_on_another_gate_closes_the_window(tmp_path):
    from refactory_dsh.design_ops import gate_corrections_due
    from refactory_dsh.steering import Ledger

    run = _setup_run(tmp_path)
    ledger = Ledger(run)
    ledger.note("correction", "said before the other gate's answer")
    ledger.verdict("delivery_gate", "proceed", approval=True)
    ledger.note("correction", "use Decimal")
    ledger.verdict("gate_strategy", "proceed", approval=True)
    assert [text for _, text in gate_corrections_due(run)[1]] == []


def test_a_retried_steer_call_collects_its_correction_once(tmp_path):
    """`steer --verdict ... --note ... --resume` records the answer before it resumes; a
    refused resume and the same command again record it twice. Collected once; and a note
    typed first, then repeated with the verdict, is one correction too."""
    from refactory_dsh.console import _steer
    from refactory_dsh.design_ops import gate_corrections_due, pick_gate_corrections

    run = _setup_run(tmp_path)
    for _ in range(2):
        _steer(run, verdicts=["gate_strategy=proceed"], kind="correction", note="use Decimal")
    assert [text for _, text in gate_corrections_due(run)[1]] == ["use Decimal"]
    ctx = _Ctx(run)
    assert pick_gate_corrections(ctx) == "proceed"
    assert ctx.facts["gate_corrections"] == "- use Decimal"

    typed_first = _setup_run(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    _steer(typed_first, kind="correction", note="use Decimal")
    _steer(typed_first, kind="correction", note="use Decimal")  # typed twice while asked
    _steer(typed_first, verdicts=["gate_strategy=proceed"], kind="correction", note="use Decimal")
    _steer(typed_first, kind="correction", note="and log reconnects")
    assert [text for _, text in gate_corrections_due(typed_first)[1]] == [
        "use Decimal", "and log reconnects"]
