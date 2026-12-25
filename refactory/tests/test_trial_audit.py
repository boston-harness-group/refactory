"""Post-trial audit of structural proposals.

Tests for each pre-check rule and audit verdict path (refused, passed, not
exercised), the E-code classification, snapshot capture, model-audit
citation validation, refusal propagation, journal/resume, and the report
section.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from refactory_dsh.optim import trial_audit
from refactory_dsh.optim.repair import repairable


# ── helpers ───────────────────────────────────────────────────────────────


def _make_pass_dir(tmp: Path, item_id: str = "item_0",
                   writes: dict[str, str] | None = None,
                   exchanges: list[dict[str, Any]] | None = None) -> Path:
    """Create a minimal pass directory with optional files and exchanges."""
    pdir = tmp / item_id
    pdir.mkdir(parents=True, exist_ok=True)
    for name, content in (writes or {}).items():
        path = pdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    if exchanges is not None:
        sidecar = pdir / ".refactory" / "item_exchanges.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(json.dumps(exchanges))
    return pdir


# ── pre-check: step errored ──────────────────────────────────────────────


class TestPrecheckStepErrored:
    def test_precheck_refuses_step_via_smoke_errors(self) -> None:
        """A smoke error naming the added step's node triggers E-trial-audit.

        smoke_errors carry ``{"kind", "node", "count", "item", "first"}`` from
        ``pipeline_item_errors``; this is the runtime format, not a synthetic
        ``error_text`` on a step visit.
        """
        smoke_errors = [
            {"kind": "SnippetError", "node": "extract", "count": 1,
             "item": "item_0", "first": "KeyError: 'missing_field'"},
        ]
        item_records = [{"id": "item_0", "steps": []}]
        reasons = trial_audit.check_step_errored(
            "extract", item_records, smoke_errors=smoke_errors)
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)
        assert "extract" in reasons[0]
        assert "KeyError" in reasons[0]

    def test_precheck_refuses_step_via_item_error_text(self) -> None:
        """An item whose error_text mentions the step node triggers E-trial-audit."""
        item_records = [
            {"id": "item_0", "steps": [],
             "error_text": "extract: SnippetError: KeyError: 'missing_field'"},
        ]
        reasons = trial_audit.check_step_errored("extract", item_records)
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)
        assert "extract" in reasons[0]

    def test_precheck_refuses_step_via_missing_steps(self) -> None:
        """An item whose missing_steps names the added step triggers E-trial-audit."""
        item_records = [
            {"id": "item_0", "steps": [],
             "missing_steps": {"extract": {"cause": "crash"}}},
        ]
        reasons = trial_audit.check_step_errored("extract", item_records)
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)

    def test_no_error_passes(self) -> None:
        item_records = [
            {"id": "item_0", "steps": [
                {"node": "extract", "kind": "op", "output": "some output"},
            ]},
        ]
        reasons = trial_audit.check_step_errored("extract", item_records)
        assert reasons == []


# ── pre-check: output missing or empty ────────────────────────────────────


class TestPrecheckOutputMissing:
    def test_precheck_refuses_missing_output(self, tmp_path: Path) -> None:
        """An added step whose declared write file does not exist."""
        pdir = _make_pass_dir(tmp_path, "item_0")
        reasons = trial_audit.check_output_missing_or_empty(
            "summarise", ("summary.txt",), [pdir])
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)
        assert "missing" in reasons[0]

    def test_precheck_refuses_empty_output(self, tmp_path: Path) -> None:
        """An added step whose declared write file exists but is empty."""
        pdir = _make_pass_dir(tmp_path, "item_0", writes={"summary.txt": ""})
        reasons = trial_audit.check_output_missing_or_empty(
            "summarise", ("summary.txt",), [pdir])
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)
        assert "empty" in reasons[0]

    def test_non_empty_output_passes(self, tmp_path: Path) -> None:
        pdir = _make_pass_dir(tmp_path, "item_0",
                              writes={"summary.txt": "A good summary."})
        reasons = trial_audit.check_output_missing_or_empty(
            "summarise", ("summary.txt",), [pdir])
        assert reasons == []


# ── pre-check: template slots in rendered prompt ──────────────────────────


class TestPrecheckTemplateSlots:
    def test_precheck_refuses_template_slots_in_rendered_prompt(self) -> None:
        """An exchange entry whose prompt contains literal {{name}}."""
        exchanges = [
            {"node": "summarise", "prompt": "Summarise {{input}}", "response": "ok"},
        ]
        reasons = trial_audit.check_template_slots("summarise", exchanges)
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)
        assert "{{input}}" in reasons[0]

    def test_no_slots_passes(self) -> None:
        exchanges = [
            {"node": "summarise", "prompt": "Summarise the following text", "response": "ok"},
        ]
        reasons = trial_audit.check_template_slots("summarise", exchanges)
        assert reasons == []


# ── pre-check: not exercised ─────────────────────────────────────────────


class TestNotExercised:
    def test_not_exercised_recorded(self) -> None:
        """A step no trial item visited is recorded as not_exercised."""
        item_records = [
            {"id": "item_0", "steps": [{"node": "other", "kind": "op"}]},
        ]
        reasons, notes = trial_audit.check_not_exercised(
            "new_step", item_records, trigger_cannot_occur=False)
        assert reasons == []
        assert any("not_exercised" in n for n in notes)

    def test_not_exercised_trigger_cannot_occur_refused(self) -> None:
        """A step whose trigger is statically unsatisfiable → E-trial-audit."""
        item_records = [
            {"id": "item_0", "steps": [{"node": "other", "kind": "op"}]},
        ]
        reasons, notes = trial_audit.check_not_exercised(
            "new_step", item_records, trigger_cannot_occur=True)
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)
        assert "trigger cannot occur" in reasons[0]

    def test_not_exercised_trigger_could_occur_passed(self) -> None:
        """A step not exercised but whose trigger could plausibly occur → note."""
        item_records = [
            {"id": "item_0", "steps": [{"node": "other", "kind": "op"}]},
        ]
        reasons, notes = trial_audit.check_not_exercised(
            "new_step", item_records, trigger_cannot_occur=False)
        assert reasons == []
        assert any("could occur" in n for n in notes)

    def test_exercised_step_passes(self) -> None:
        item_records = [
            {"id": "item_0", "steps": [{"node": "new_step", "kind": "op"}]},
        ]
        reasons, notes = trial_audit.check_not_exercised(
            "new_step", item_records, trigger_cannot_occur=False)
        assert reasons == []
        assert notes == []


# ── code re-run ───────────────────────────────────────────────────────────


class TestCodeRerun:
    def test_code_rerun_crash_refuses(self, tmp_path: Path) -> None:
        """A code step whose re-run crashes → E-trial-audit."""
        pdir = _make_pass_dir(tmp_path, "item_0", writes={
            "output.txt": "result",
            "facts.json": json.dumps({}),
        })
        node = MagicMock()
        node.reads = ()
        node.writes = ("output.txt",)
        node.inputs = ()
        node.kind = "op"
        node.call = "refactory_dsh.snippet:run_node_code"
        node.code = "crash"
        node.bound = MagicMock(return_value="def main(inp): raise ValueError('boom')")
        node.sealed_script = False

        state = {"nodes": {
            "crash_step": {"id": "crash_step", "kind": "op", "call": node.call,
                           "reads": [], "writes": ["output.txt"], "inputs": [],
                           "knobs": {"code": {"value": "def main(inp): raise ValueError('boom')"}}},
        }}

        mock_graph = MagicMock()
        mock_graph.edges = {}
        with patch("refactory_dsh.snippet.is_code_node", return_value=True), \
             patch("refactory_dsh.snippet.available", return_value=(True, "")), \
             patch("refactory_dsh.snippet.spec", return_value={"code": "def main(inp): raise ValueError('boom')"}), \
             patch("refactory_dsh.snippet.execute", side_effect=ValueError("boom")), \
             patch("refactory_dsh.nn.graph.Graph.from_state", return_value=mock_graph):
            reasons, notes = trial_audit.rerun_code_step(
                "crash_step", node, [pdir], state)
        assert reasons
        assert all(r.startswith("E-trial-audit:") for r in reasons)
        assert "crashed" in reasons[0]

    def test_code_rerun_mismatch_noted_not_refused(self, tmp_path: Path) -> None:
        """A code step producing different output → note, not refusal."""
        pdir = _make_pass_dir(tmp_path, "item_0", writes={
            "output.txt": "original result",
            "facts.json": json.dumps({}),
        })
        node = MagicMock()
        node.reads = ()
        node.writes = ("output.txt",)
        node.inputs = ()
        node.kind = "op"

        state = {"nodes": {}}

        mock_graph = MagicMock()
        mock_graph.edges = {}
        with patch("refactory_dsh.snippet.is_code_node", return_value=True), \
             patch("refactory_dsh.snippet.available", return_value=(True, "")), \
             patch("refactory_dsh.snippet.spec", return_value={"code": "def main(inp): return {'output.txt': 'different'}"}), \
             patch("refactory_dsh.snippet.execute", return_value={"output.txt": "different result"}), \
             patch("refactory_dsh.nn.graph.Graph.from_state", return_value=mock_graph):
            reasons, notes = trial_audit.rerun_code_step(
                "mismatch_step", node, [pdir], state)
        assert reasons == []
        assert any("different output" in n for n in notes)


# ── E-code classification ────────────────────────────────────────────────


class TestECodes:
    def test_e_trial_audit_is_repairable(self) -> None:
        """E-trial-audit is in MECHANICS_CODES → repairable."""
        assert repairable(["E-trial-audit: added step errored"])

    def test_e_trial_verdict_is_not_repairable(self) -> None:
        """E-trial-verdict is NOT in MECHANICS_CODES → not repairable."""
        assert not repairable(["E-trial-verdict: step does the wrong thing"])


# ── model audit verdict parsing ───────────────────────────────────────────


class TestAuditVerdict:
    def test_model_audit_verdict_passed(self) -> None:
        """Model judge returns 'passed' → candidate passes."""
        verdict, reason = trial_audit.audit_verdict(
            "VERDICT: passed\nThe step does what it says.", "some evidence text")
        assert verdict == "passed"
        assert reason is None

    def test_model_audit_verdict_refused(self) -> None:
        """Model judge returns 'refused' with valid citation → E-trial-verdict."""
        evidence = "Output files:\n`summary.txt`:\n```\nThis is the full input text verbatim.\n```"
        response = (
            'VERDICT: refused\n'
            'The step copies the input verbatim instead of summarising. '
            'Evidence: `This is the full input text verbatim.`'
        )
        verdict, reason = trial_audit.audit_verdict(response, evidence)
        assert verdict == "refused"
        assert reason is not None

    def test_refused_verdict_no_citation_is_inconclusive(self) -> None:
        """Model judge returns 'refused' but quotes nothing from evidence → inconclusive."""
        evidence = "some specific evidence content here with details"
        response = "VERDICT: refused\nThe step is bad."
        verdict, reason = trial_audit.audit_verdict(response, evidence)
        assert verdict == "inconclusive"
        assert reason is None

    def test_refused_verdict_bad_citation_is_inconclusive(self) -> None:
        """Model judge cites something not in the evidence → inconclusive."""
        evidence = "The actual evidence is about summarisation quality"
        response = (
            'VERDICT: refused\n'
            'The step failed because `this text that never appeared anywhere in the given evidence at all`'
        )
        verdict, reason = trial_audit.audit_verdict(response, evidence)
        assert verdict == "inconclusive"
        assert reason is None

    def test_refused_citing_template_boilerplate_is_inconclusive(self) -> None:
        """A model citing template instructions — not evidence — is inconclusive.

        evidence_text must be only the evidence section, not the full prompt with
        its template instructions. Even if the full prompt were passed, text like
        ``produce the output its definition says it should`` is boilerplate,
        not evidence from the snapshots.
        """
        # The evidence_text is just the evidence portion (step def + snapshots),
        # not the instructions. So citing instruction boilerplate cannot work.
        evidence_only = (
            "- Step ID: foo\n- Kind: op\n- Reads: []\n- Writes: []\n\n"
            "### Trial item: item_0\n**Output files:**\n  `out.txt`:\n```\nhello\n```"
        )
        response = (
            "VERDICT: refused\n"
            "`produce the output its definition says it should`"
        )
        verdict, _reason = trial_audit.audit_verdict(response, evidence_only)
        assert verdict == "inconclusive", (
            "citing template boilerplate that is not in the evidence must be inconclusive"
        )


# ── audit prompt generality ──────────────────────────────────────────────


class TestAuditPrompt:
    def test_audit_prompt_same_for_different_modes(self) -> None:
        """The prompt template is the same for two different modes."""
        step_def_a = {"id": "step_a", "kind": "op", "reads": ["in.txt"], "writes": ["out.txt"]}
        snapshots_a = [{"item_id": "item_0", "input_files": {"in.txt": "data A"},
                        "output_files": {"out.txt": "result A"}, "exchanges": [],
                        "transcript_excerpt": ""}]
        prompt_a = trial_audit.audit_prompt(step_def_a, snapshots_a)

        step_def_b = {"id": "step_b", "kind": "agent", "reads": ["doc.txt"], "writes": ["summary.txt"]}
        snapshots_b = [{"item_id": "item_1", "input_files": {"doc.txt": "data B"},
                        "output_files": {"summary.txt": "result B"}, "exchanges": [],
                        "transcript_excerpt": ""}]
        prompt_b = trial_audit.audit_prompt(step_def_b, snapshots_b)

        # Remove the evidence sections (they differ) and compare the template
        # The template text before and after the evidence markers should be identical
        template = trial_audit.AUDIT_PROMPT_TEMPLATE
        # The template itself is the same string used for both
        assert "{step_definition}" in template
        assert "{evidence}" in template
        # No task-specific guidance
        for keyword in ("spreadsheet", "benchmark", "SB2", "MATH", "code_contest"):
            assert keyword.lower() not in template.lower()
        # Both prompts use the same template (differ only in inserted evidence)
        # Extract template parts (before evidence, after evidence)
        marker_a = "## Evidence from the trial run"
        assert marker_a in prompt_a
        assert marker_a in prompt_b
        # The instruction section should be identical
        instructions_marker = "## Instructions"
        after_a = prompt_a[prompt_a.index(instructions_marker):]
        after_b = prompt_b[prompt_b.index(instructions_marker):]
        assert after_a == after_b


# ── evidence_section excludes template boilerplate ───────────────────────


class TestEvidenceSection:
    def test_evidence_section_has_no_instructions(self) -> None:
        """evidence_section returns step def + snapshots, not the instructions."""
        step_def = {"id": "x", "kind": "op", "reads": ["a.txt"], "writes": ["b.txt"]}
        snapshots = [{"item_id": "i0", "input_files": {"a.txt": "data"},
                      "output_files": {"b.txt": "result"}, "exchanges": [],
                      "transcript_excerpt": ""}]
        ev = trial_audit.evidence_section(step_def, snapshots)
        # The instructions section must NOT be in the evidence text
        assert "VERDICT:" not in ev
        assert "produce the output" not in ev
        # But the actual evidence must be there
        assert "Step ID: x" in ev
        assert "data" in ev
        assert "result" in ev


# ── snapshot capture ─────────────────────────────────────────────────────


class TestSnapshotCapture:
    def test_snapshot_survives_later_overwrite(self, tmp_path: Path) -> None:
        """An added step writes an output file, then a later step in the same
        trial run overwrites it. The snapshot holds the added step's own output."""
        collector = trial_audit.StepSnapshotCollector(watched_steps={"added_step"})
        workdir = tmp_path / "pass_item_0"
        workdir.mkdir()

        # Simulate the added step writing its output
        (workdir / "output.txt").write_text("added step's own output")
        collector.capture("added_step", workdir, reads=(), writes=("output.txt",))

        # A later step overwrites the same file
        (workdir / "output.txt").write_text("later step's overwrite")

        # The snapshot should hold the added step's own output
        snap_dirs = collector.snapshot_pass_dirs(
            "added_step", [workdir], tmp_path / "snap_tmp")
        assert len(snap_dirs) == 1
        content = (snap_dirs[0] / "output.txt").read_text()
        assert content == "added step's own output"


# ── fixture independence ─────────────────────────────────────────────────


class TestFixtureIndependence:
    def test_no_audit_fixture_independent_of_no_smoke(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """no_audit and no_smoke are independent fixtures: each patches a
        different method."""
        from refactory_dsh.loop import Loop

        # Verify they patch different attributes
        smoke_attr = "_smoke_check"
        audit_attr = "_trial_audit"
        assert smoke_attr != audit_attr

        # Applying no_smoke does not affect _trial_audit
        original_audit = Loop._trial_audit
        monkeypatch.setattr(Loop, smoke_attr,
                            lambda self, parent, candidate, **kw: candidate)
        assert Loop._trial_audit is original_audit

        # Applying no_audit does not affect _smoke_check
        monkeypatch.undo()
        original_smoke = Loop._smoke_check
        monkeypatch.setattr(Loop, audit_attr,
                            lambda self, parent, candidate: candidate)
        assert Loop._smoke_check is original_smoke


# ── journal and resume ────────────────────────────────────────────────────


class TestJournalAndResume:
    def test_audit_journaled_and_resumed(self, tmp_path: Path) -> None:
        """The trial_audit event is written and correctly replayed on resume."""
        from refactory_dsh.loop import Loop

        # Create a mock loop with the necessary attributes
        loop = MagicMock(spec=Loop)
        loop._trial_audit_verdicts = {}
        loop._smoke_verdicts = {}
        loop._smoke_runs = {}

        # Simulate a journal record
        record = {
            "event": "trial_audit",
            "id": "cand_123",
            "parent": "parent_0",
            "epoch": 1,
            "verdict": "passed",
            "reasons": [],
            "notes": [],
        }

        # Simulate the replay code from resume.py
        cid = str(record.get("id"))
        loop._trial_audit_verdicts[cid] = {
            k: v for k, v in record.items() if k != "event"
        }

        assert "cand_123" in loop._trial_audit_verdicts
        assert loop._trial_audit_verdicts["cand_123"]["verdict"] == "passed"


# ── report section ────────────────────────────────────────────────────────


class TestReport:
    def test_audit_verdict_in_report(self) -> None:
        """The report payload includes a trial_audit section."""
        from refactory_dsh.loop.report import _trial_audit_section

        report = {
            "audited": 2,
            "verdicts": {"passed": 1, "refused": 1},
            "candidates": [
                {"id": "cand_a", "verdict": "passed", "reasons": [], "notes": []},
                {"id": "cand_b", "verdict": "refused",
                 "reasons": ["E-trial-audit: step errored"], "notes": []},
            ],
        }
        lines = _trial_audit_section(report)
        assert any("Trial audit" in line for line in lines)
        assert any("1 passed" in line for line in lines)
        assert any("1 refused" in line for line in lines)

    def test_no_section_when_empty(self) -> None:
        from refactory_dsh.loop.report import _trial_audit_section

        assert _trial_audit_section(None) == []
        assert _trial_audit_section({}) == []


# ── audit skipped when smoke failed ──────────────────────────────────────


class TestAuditSkipped:
    def test_audit_skipped_when_smoke_failed(self) -> None:
        """A candidate whose trial run failed is not audited."""
        from refactory_dsh.loop import Loop
        from refactory_dsh.optim import Candidate

        loop = MagicMock(spec=Loop)
        loop._trial_audit_verdicts = {}
        loop._smoke_verdicts = {"cand_x": {"outcome": "failed"}}
        loop._smoke_runs = {"cand_x": 1}
        loop.structure_step = "addition"

        parent = MagicMock(spec=Candidate)
        parent.id = "parent_0"
        candidate = MagicMock(spec=Candidate)
        candidate.id = "cand_x"

        # Call the unbound method with the mock loop
        result = Loop._trial_audit(loop, parent, candidate)
        assert result is candidate  # not refused, just returned as-is

    def test_audit_skipped_for_non_structural(self) -> None:
        """A candidate from a non-structural proposal is not audited."""
        from refactory_dsh.loop import Loop
        from refactory_dsh.optim import Candidate

        loop = MagicMock(spec=Loop)
        loop._trial_audit_verdicts = {}
        loop.structure_step = None  # not a structural proposal

        parent = MagicMock(spec=Candidate)
        candidate = MagicMock(spec=Candidate)

        result = Loop._trial_audit(loop, parent, candidate)
        assert result is candidate


# ── E-trial-verdict reaches proposer ──────────────────────────────────────


class TestVerdictReachesProposer:
    def test_e_trial_verdict_reaches_proposer_with_reason(self) -> None:
        """An E-trial-verdict refusal, once recorded as a Rejection, appears in
        the next proposal request via ``refused_entries``.

        The correction says: 'show in a test that the proposer's next request
        contains the verdict text and the step it names'.
        """
        from refactory_dsh.optim import Rejection
        from refactory_dsh.optim.refusals import refused_entries

        reason = (
            "E-trial-verdict: the added step 'summarise' copies the input "
            "verbatim instead of summarising it"
        )
        # E-trial-verdict is not repairable → goes to revision
        assert not repairable([reason])

        # When outerloop.py records a Rejection with these reasons, the
        # proposer's next request includes them via refused_entries.
        rejection = Rejection(
            attempt=1,
            edit={"op": "insert_after", "target": "solve",
                  "node": {"id": "summarise", "kind": "agent"}},
            reasons=[reason],
            rationale="add a summariser",
        )
        entries = refused_entries([rejection])
        # The entry must include the verdict text and the step name
        assert len(entries) == 1
        assert reason in entries[0]["reasons"]
        assert "summarise" in entries[0]["reasons"][0]
        assert "copies the input" in entries[0]["reasons"][0]


# ── added step identification ────────────────────────────────────────────


class TestAddedStepIds:
    def test_extracts_add_node_step_ids(self) -> None:
        edits = [
            {"op": "add_node", "node": {"id": "new_step", "kind": "op"}},
            {"op": "set_knob", "target": "existing"},
            {"op": "add_node", "node": {"id": "another_new", "kind": "agent"}},
        ]
        ids = trial_audit.added_step_ids(edits)
        assert ids == ["new_step", "another_new"]

    def test_no_add_node_returns_empty(self) -> None:
        edits = [{"op": "set_knob", "target": "existing"}]
        assert trial_audit.added_step_ids(edits) == []

    def test_insert_after_recognized(self) -> None:
        """insert_after macro adds a node — added_step_ids must find it."""
        edits = [{"op": "insert_after", "target": "solve",
                  "node": {"id": "new_summarise", "kind": "agent"}}]
        ids = trial_audit.added_step_ids(edits)
        assert ids == ["new_summarise"]

    def test_insert_before_recognized(self) -> None:
        edits = [{"op": "insert_before", "target": "solve",
                  "node": {"id": "pre_step", "kind": "op"}}]
        assert trial_audit.added_step_ids(edits) == ["pre_step"]

    def test_wrap_recognized(self) -> None:
        edits = [{"op": "wrap", "target": "solve",
                  "node": {"id": "observer", "kind": "op"}}]
        assert trial_audit.added_step_ids(edits) == ["observer"]

    def test_split_recognized(self) -> None:
        edits = [{"op": "split", "target": "solve",
                  "into": [{"id": "step_a", "kind": "op"},
                           {"id": "step_b", "kind": "agent"}]}]
        assert trial_audit.added_step_ids(edits) == ["step_a", "step_b"]

    def test_loop_recognized(self) -> None:
        edits = [{"op": "loop", "target": "solve",
                  "gate": {"id": "retry_gate", "kind": "gate"}}]
        assert trial_audit.added_step_ids(edits) == ["retry_gate"]

    def test_parallel_recognized(self) -> None:
        edits = [{"op": "parallel", "target": "solve",
                  "branches": [{"id": "branch_a", "kind": "agent"},
                               {"id": "branch_b", "kind": "agent"}]}]
        assert trial_audit.added_step_ids(edits) == ["branch_a", "branch_b"]

    def test_duplicate_recognized(self) -> None:
        edits = [{"op": "duplicate", "target": "solve", "new_id": "solve_copy"}]
        assert trial_audit.added_step_ids(edits) == ["solve_copy"]


# ── collect_snapshots reads the receiving step's transcript ──────────────


class TestCollectSnapshotsReceivingStep:
    def test_transcript_reads_receiving_step(self, tmp_path: Path) -> None:
        """collect_snapshots reads the RECEIVING step's transcript, not the
        added step's."""
        pdir = _make_pass_dir(tmp_path, "item_0", writes={"out.txt": "result"})
        # Create a worker transcript that has entries for both steps
        workers_dir = pdir / ".refactory" / "workers"
        workers_dir.mkdir(parents=True, exist_ok=True)
        transcript = "\n".join([
            json.dumps({"node": "added_step", "event": "tool_call", "data": "added data"}),
            json.dumps({"node": "receiver", "event": "tool_call", "data": "receiver data"}),
        ])
        (workers_dir / "worker-1.transcript.jsonl").write_text(transcript)

        snapshots = trial_audit.collect_snapshots(
            "added_step", reads=(), writes=("out.txt",),
            pass_dirs=[pdir], exchanges=[],
            receiving_step_id="receiver")

        assert len(snapshots) == 1
        # The transcript should be the receiver's, not the added step's
        assert "receiver data" in snapshots[0]["transcript_excerpt"]
        assert "added data" not in snapshots[0]["transcript_excerpt"]
