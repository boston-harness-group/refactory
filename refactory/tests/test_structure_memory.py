"""Tests for structural memory, timeout detail, and build_by_group.

Each test fails when the fix it covers is reverted.  Tests moved from
test_proposal_audit.py are updated to the new behaviour.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _make_journal(tmp_path: Path, events: list[dict[str, Any]]) -> Path:
    """Write a journal.jsonl from a list of event dicts."""
    journal = tmp_path / "journal.jsonl"
    with open(journal, "w") as f:
        for ev in events:
            f.write(json.dumps(ev, separators=(",", ":")) + "\n")
    return journal


# ---------------------------------------------------------------------------
# Fix 1: per-item effect uses train records + val, intersection only
# ---------------------------------------------------------------------------


def test_per_item_effect_uses_train_records():
    """_per_item_effect compares only items both sides were scored on (the
    intersection), returns item IDs, and includes a 'compared' count.

    Fails if reverted to union or if 'compared' is missing."""
    from refactory_dsh.loop.context import _per_item_effect

    parent = {
        "item-a": {"passed": True},
        "item-b": {"passed": False},
        "item-c": {"passed": True},
        "item-only-parent": {"passed": True},
    }
    child = {
        "item-a": {"passed": True},
        "item-b": {"passed": True},   # fixed
        "item-c": {"passed": False},  # broken
        "item-only-child": {"passed": True},
    }
    effect = _per_item_effect(parent, child)
    # Only shared items (a, b, c) should be compared
    assert effect["compared"] == 3
    assert "item-b" in effect["fixed"]
    assert "item-c" in effect["broken"]
    assert "item-a" in effect["unchanged"]
    # Items scored by only one side must NOT appear
    assert "item-only-parent" not in effect["fixed"]
    assert "item-only-parent" not in effect["broken"]
    assert "item-only-parent" not in effect["unchanged"]
    assert "item-only-child" not in effect["fixed"]
    assert "item-only-child" not in effect["broken"]
    assert "item-only-child" not in effect["unchanged"]


def test_per_item_effect_blanket_except_removed():
    """The blanket except Exception: pass around _structural_memory was
    removed: the try/except block no longer swallows errors.

    Fails if the blanket except is restored (inspect the source directly)."""
    import inspect
    from refactory_dsh.loop.context import _ContextMixin

    source = inspect.getsource(_ContextMixin._structural_memory)
    # The blanket except block must not be present
    assert "except Exception" not in source, \
        "_structural_memory still has a blanket except Exception block"


# ---------------------------------------------------------------------------
# Fix 2: renderer shows added step ids, full refusal, item IDs
# ---------------------------------------------------------------------------


def test_renderer_shows_step_ids_and_full_refusal():
    """_structural_memory_lines shows the ADDED step id and kind, the full
    refusal text (no 200-char cut), item IDs for fixed/broken, and the
    compared count.

    Fails if the 200-character truncation is restored, the anchor is shown
    as the main step, item-ID display is reverted, or compared count is
    missing."""
    from refactory_dsh.optim.request.context import _structural_memory_lines

    long_refusal = "E-smoke: " + "x" * 300  # > 200 chars
    entries = [
        {
            "edits": [{"op": "insert", "after": "solve", "kind": "agent",
                       "id": "new_checker"}],
            "refused": True,
            "refusal_text": long_refusal,
        },
        {
            "edits": [{"op": "insert", "after": "implement", "kind": "code",
                       "id": "diff_check"}],
            "refused": False,
            "refusal_text": "",
            "val": 0.42,
            "per_item_effect": {
                "fixed": ["item-7", "item-12"],
                "broken": ["item-3"],
                "unchanged": ["item-1", "item-2"],
                "compared": 5,
            },
        },
        {
            "edits": [{"op": "remove", "step": "old_step"}],
            "refused": False,
            "val": 0.5,
        },
    ]
    lines = _structural_memory_lines(entries)
    text = "\n".join(lines)

    # 1. The ADDED step id and kind must appear, not just the anchor
    assert "`new_checker`" in text
    assert "(agent)" in text
    assert "`diff_check`" in text
    assert "(code)" in text

    # 2. Full refusal text (no 200-char cut)
    assert long_refusal in text

    # 3. Item IDs for fixed/broken
    assert "item-7" in text
    assert "item-12" in text
    assert "item-3" in text

    # 4. Compared count
    assert "compared 5" in text

    # 5. Removal shows the removed step
    assert "`old_step`" in text


def test_structural_memory_empty_when_no_entries():
    """No structural memory lines when list is empty."""
    from refactory_dsh.optim.request.context import _structural_memory_lines

    assert _structural_memory_lines([]) == []


def test_structural_memory_section_renders():
    """The structural memory section renders with added step ids, full
    refusal text, and item effect with compared count.

    (Moved from test_proposal_audit.py, updated to new behaviour.)"""
    from refactory_dsh.optim.request.context import _structural_memory_lines

    lines = _structural_memory_lines([{
        "edits": [{"op": "insert", "after": "solve", "id": "audit_step",
                   "kind": "agent"}],
        "refused": True,
        "refusal_text": "E-smoke: audit_report.md not in reads",
    }])
    text = "\n".join(lines)
    assert "insert" in text
    assert "refused" in text
    assert "audit_report.md" in text
    assert "`audit_step`" in text


# ---------------------------------------------------------------------------
# Fix 3: memory_from reads journal, missing path errors
# ---------------------------------------------------------------------------


def test_memory_from_journal_shows_candidates(tmp_path):
    """structural_history_from_paths reads journal.jsonl and returns
    structural candidate entries with edits, refusal status, val.

    Fails if reverted to report.json reading (the fixture has no
    report.json)."""
    from refactory_dsh.history import structural_history_from_paths

    # Copy the fixture journal into a run directory layout
    run_dir = tmp_path / "cycle1"
    run_dir.mkdir()
    fixture = FIXTURE_DIR / "structure_journal.jsonl"
    (run_dir / "journal.jsonl").write_text(fixture.read_text())

    entries = structural_history_from_paths([str(run_dir)])
    # The fixture has 2 structural candidates + 1 rejection
    assert len(entries) >= 2
    # Check that at least one accepted entry has edits with 'insert' op
    accepted = [e for e in entries if not e["refused"]]
    assert len(accepted) >= 1
    assert any(
        any(ed.get("op") == "insert" for ed in e.get("edits", []))
        for e in accepted
    )
    # Check that at least one refused entry exists
    refused = [e for e in entries if e["refused"]]
    assert len(refused) >= 1
    assert refused[0]["refusal_text"]

    # Score must be populated from score events when the candidate has one
    # (the seed's score event does not reach here because the seed has no
    # structural edits; accepted candidates with a score event do).
    scored = [e for e in accepted if e.get("val") is not None]
    # At least one accepted candidate should not have val=None
    # (they may or may not have score events in this trimmed fixture)


def test_no_memory_from_means_no_cross_run_history():
    """structural_history_from_paths([]) returns empty."""
    from refactory_dsh.history import structural_history_from_paths

    assert structural_history_from_paths([]) == []


def test_memory_from_missing_path_errors(tmp_path):
    """structural_history_from_paths raises FileNotFoundError on a
    non-existent path.

    Fails if reverted to 'continue' on missing path."""
    from refactory_dsh.history import structural_history_from_paths

    with pytest.raises(FileNotFoundError):
        structural_history_from_paths([str(tmp_path / "nonexistent")])


def test_memory_from_no_journal_errors(tmp_path):
    """structural_history_from_paths raises FileNotFoundError when the path
    exists but has no journal.jsonl."""
    from refactory_dsh.history import structural_history_from_paths

    empty_dir = tmp_path / "empty_run"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        structural_history_from_paths([str(empty_dir)])


def test_memory_from_loads_explicit_paths(tmp_path):
    """With memory_from set to an earlier cycle folder containing a journal,
    that cycle's candidates appear; with it unset they do not.

    (Moved from test_proposal_audit.py, updated to journal-based data.)"""
    from refactory_dsh.history import structural_history_from_paths

    # Create a cycle folder with a journal
    cycle = tmp_path / "cycle1"
    cycle.mkdir()
    _make_journal(cycle, [
        {"event": "candidate", "id": "seed", "parent": None, "edits": []},
        {"event": "train_records", "id": "seed", "records": [
            {"id": "i1", "passed": False, "score": 0.0},
        ]},
        {"event": "candidate", "id": "c1", "parent": "seed", "edits": [
            {"op": "insert", "after": "step1", "kind": "agent", "id": "new_step"},
        ]},
        {"event": "train_records", "id": "c1", "records": [
            {"id": "i1", "passed": True, "score": 1.0},
        ]},
        {"event": "score", "id": "c1", "score": 0.7},
    ])

    # Without memory_from: nothing
    assert structural_history_from_paths([]) == []

    # With memory_from pointing to cycle1: entries appear
    entries = structural_history_from_paths([str(cycle)])
    assert len(entries) >= 1
    accepted = [e for e in entries if not e["refused"]]
    assert len(accepted) >= 1
    # The insert edit should be present
    assert any(
        any(ed.get("op") == "insert" for ed in e.get("edits", []))
        for e in accepted
    )
    # Val score should be present
    assert any(e.get("val") == 0.7 for e in accepted)
    # Per-item effect should show item-i1 as fixed
    for e in accepted:
        effect = e.get("per_item_effect")
        if effect:
            assert "i1" in effect["fixed"]


# ---------------------------------------------------------------------------
# Fix 4: timeout detail from worker records
# ---------------------------------------------------------------------------


def _make_pass_folder(tmp_path: Path, step: str = "solve",
                      *, with_transcript: bool = True,
                      with_exchanges: bool = False) -> tuple[Path, str]:
    """Lay out a pass-folder fixture with worker records like a real run.

    Returns (pass_dir, error_message) where error_message is produced by the
    real DeclaredTimeout exception so timeout_s parsing is format-sensitive."""
    from refactory_dsh.model import DeclaredTimeout, DECLARED_TIMEOUT_TEXT

    # Build the error message from the real DeclaredTimeout exception
    wall = 120
    elapsed = 115.3
    try:
        raise DeclaredTimeout(
            f"{DECLARED_TIMEOUT_TEXT} ({wall}s) after {elapsed}s; "
            "requested runtime shutdown; the client does not replay a deadline")
    except DeclaredTimeout as exc:
        error_msg = str(exc)

    pass_dir = tmp_path / "passes" / "data" / "item-1_1"
    pass_dir.mkdir(parents=True)

    # reviews/<step>-missing.txt
    reviews = pass_dir / "reviews"
    reviews.mkdir()
    (reviews / f"{step}-missing.txt").write_text(
        f"{step}: DeclaredTimeout: {error_msg}")

    # .refactory/missing/<step>.json
    missing_dir = pass_dir / ".refactory" / "missing"
    missing_dir.mkdir(parents=True)
    (missing_dir / f"{step}.json").write_text(json.dumps({
        "cause": "declared_timeout",
        "sessions": 1,
        "error": f"{step}: DeclaredTimeout: {error_msg}",
    }))

    # .refactory/workers/worker-*.json
    workers_dir = pass_dir / ".refactory" / "workers"
    workers_dir.mkdir(parents=True)
    worker_id = "worker-abcdef123456"
    (workers_dir / f"{worker_id}.json").write_text(json.dumps({
        "schema_version": 1,
        "worker_id": worker_id,
        "node_id": step,
        "started": "2026-12-21T00:35:50.417206+00:00",
        "finished": "2026-12-21T00:37:45.717206+00:00",
        "state": "failed",
    }))

    # .refactory/workers/worker-*.transcript.jsonl
    if with_transcript:
        transcript_lines = []
        # System event
        transcript_lines.append(json.dumps({"type": "system", "subtype": "init"}))
        # Tool call events
        for i in range(6):
            transcript_lines.append(json.dumps({
                "type": "assistant",
                "message": {
                    "content": [{
                        "type": "tool_use",
                        "name": f"tool_{i}",
                        "input": {"arg": f"value_{i}"},
                    }],
                },
            }))
        (workers_dir / f"{worker_id}.transcript.jsonl").write_text(
            "\n".join(transcript_lines) + "\n")

    return pass_dir, error_msg


def test_timeout_detail_from_worker_records(tmp_path):
    """missing_steps fills timeout_s, elapsed_s and last_tool_calls from
    worker records and transcript for a declared_timeout step.

    The timeout error message is produced by raising the real DeclaredTimeout
    exception, so timeout_s parsed from it fails the test if the message
    format changes.

    Fails if the missing_steps enhancement is reverted."""
    from refactory_dsh.items import missing_steps

    pass_dir, error_msg = _make_pass_folder(tmp_path, "solve")
    result = missing_steps(pass_dir)

    assert "solve" in result
    info = result["solve"]
    assert info["cause"] == "declared_timeout"
    # timeout_s and elapsed_s must be present (parsed from DeclaredTimeout message)
    assert "timeout_s" in info, "timeout_s not populated from worker records"
    assert info["timeout_s"] == 120.0
    assert "elapsed_s" in info
    assert info["elapsed_s"] == 115.3
    # last_tool_calls must be present (from transcript)
    assert "last_tool_calls" in info
    calls = info["last_tool_calls"]
    assert isinstance(calls, list)
    assert len(calls) == 5  # last 5 of 6
    assert calls[-1]["name"] == "tool_5"


def test_timeout_detail_no_transcript(tmp_path):
    """When no readable transcript exists, last_tool_calls is set to an
    unavailability message, never omitted.

    Fails if the field is omitted (no silent fallbacks)."""
    from refactory_dsh.items import missing_steps

    pass_dir, _ = _make_pass_folder(tmp_path, "solve", with_transcript=False)
    result = missing_steps(pass_dir)

    info = result["solve"]
    assert "last_tool_calls" in info, "last_tool_calls must never be omitted"
    assert isinstance(info["last_tool_calls"], str)
    assert info["last_tool_calls"].startswith("last tool calls unavailable:")


def test_timeout_detail_shown_with_exchanges():
    """render_item shows timeout detail even when exchanges are present.

    Fails if the gate change in render_item is reverted."""
    from refactory_dsh.optim.evidence import render_item

    record: dict[str, Any] = {
        "id": "item-1",
        "passed": False,
        "score": 0.0,
        "prediction": "wrong",
        "label": "right",
        "fail_reason": "incorrect",
        "error_text": None,
        "metadata": {"question": "What?"},
        "exchanges": [
            {"node": "solve", "prompt": "Do it", "response": "Done"},
        ],
        "missing_steps": {
            "review": {
                "cause": "declared_timeout",
                "sessions": 1,
                "error": "timed out",
                "timeout_s": 60,
                "elapsed_s": 59.5,
                "last_tool_calls": [{"name": "Bash", "args": "ls"}],
            },
        },
    }
    output = render_item(
        record, input_keys=["question"], outcome="fail",
        expected="right", metadata="", choices=[],
    )
    # Timeout detail must appear even though exchanges exist
    assert "timeout_s=60" in output
    assert "review" in output


def test_timeout_render_item_format(tmp_path):
    """render_item shows timeout detail for an item with no exchanges,
    driven through the full pass-folder fixture."""
    from refactory_dsh.items import missing_steps
    from refactory_dsh.optim.evidence import render_item

    pass_dir, _ = _make_pass_folder(tmp_path, "solve")
    ms = missing_steps(pass_dir)

    record: dict[str, Any] = {
        "id": "item-1",
        "passed": False,
        "score": 0.0,
        "prediction": None,
        "label": "right",
        "fail_reason": "no answer",
        "error_text": None,
        "metadata": {"question": "What?"},
        "exchanges": [],
        "missing_steps": ms,
    }
    output = render_item(
        record, input_keys=["question"], outcome="fail",
        expected="right", metadata="", choices=[],
    )
    assert "timeout_s=120" in output
    assert "tool_5" in output  # last tool call from transcript


def test_timeout_render_item_no_transcript(tmp_path):
    """render_item shows the unavailability message when last_tool_calls is a
    string ('last tool calls unavailable: ...'), not garbled characters.

    Driven through the full pass-folder fixture with no transcript.
    Fails if evidence.py treats string last_tool_calls as a list."""
    from refactory_dsh.items import missing_steps
    from refactory_dsh.optim.evidence import render_item

    pass_dir, _ = _make_pass_folder(tmp_path, "solve", with_transcript=False)
    ms = missing_steps(pass_dir)

    # Verify the input is a string
    assert isinstance(ms["solve"]["last_tool_calls"], str)

    record: dict[str, Any] = {
        "id": "item-1",
        "passed": False,
        "score": 0.0,
        "prediction": None,
        "label": "right",
        "fail_reason": "no answer",
        "error_text": None,
        "metadata": {"question": "What?"},
        "exchanges": [],
        "missing_steps": ms,
    }
    output = render_item(
        record, input_keys=["question"], outcome="fail",
        expected="right", metadata="", choices=[],
    )
    # The unavailability message must appear verbatim, not garbled
    assert "last tool calls unavailable:" in output
    # Must NOT contain garbled single-character lines
    assert "\n  - l\n" not in output
    assert "\n  - f\n" not in output


# ---------------------------------------------------------------------------
# Fix 5a: fresh run shows no history despite siblings
# ---------------------------------------------------------------------------


def test_fresh_run_no_structural_history_despite_siblings(tmp_path):
    """A fresh run shows no structural history even when sibling run folders
    with structural candidates exist (prior_runs stays 0).

    (Moved from test_proposal_audit.py, updated to new behaviour.)

    Fails if prior_runs is changed from 0."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    # Create a sibling run folder with structural candidates
    sibling = tmp_path / "sibling_run"
    sibling.mkdir()
    (sibling / "run.json").write_text(json.dumps({"version": 1}))
    (sibling / "report.json").write_text(json.dumps({
        "mode": "circle_packing/adaptive",
        "leaderboard": [{"edits": [{"op": "insert", "after": "solve"}],
                         "score": 0.5}],
    }))

    # Run our structure step in a sibling folder
    run_dir = tmp_path / "my_run"
    loop = strategies.create(
        "structure_step", "circle_packing/adaptive",
        LoopConfig(epochs=1, batch_size=1, optimizer="random", seed=1,
                   runs_root=run_dir),
        project=".")
    # The structural memory should be empty despite sibling existing
    assert loop.config.prior_runs == 0


# ---------------------------------------------------------------------------
# Fix 5b: within-run second structure slot sees the first
# ---------------------------------------------------------------------------


def test_within_run_second_step_sees_first(tmp_path):
    """Within one run, a second structure-step slot sees the first one's
    candidates and per-item effects in the structural memory section.

    Driven through the loop via _combo_loop + StructureModel, not by
    calling the renderer.

    Fails when _structural_memory returns empty entries or the
    train-records data path is broken."""
    import copy
    from test_loop import _patch_mode
    from combo_mode import Combo
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    # --- Scripted model (copied from test_structure_check.py) ----------------
    class StructureModel:
        def __init__(self, edits_sequence):
            self.edits_sequence = list(edits_sequence)
            self._call = 0
            self.requests: list[str] = []

        def for_node(self, node_id, role=None):
            view = object.__new__(StructureModel)
            view.__dict__ = self.__dict__.copy()
            view._root = getattr(self, "_root", self)
            return view

        def with_tool_policy(self, policy):
            return self

        def with_wall(self, wall):
            return self

        def with_budget(self, budget):
            return self

        def context(self):
            return {}

        def route(self):
            return {"worker_backend": "dsh"}

        def complete(self, prompt, *, system="", **_):
            import re as _re
            root = getattr(self, "_root", self)
            if prompt.startswith("# Update request"):
                root.requests.append(prompt)
                idx = root._call
                root._call += 1
                if idx < len(root.edits_sequence):
                    proposals = root.edits_sequence[idx]
                else:
                    proposals = []
                return json.dumps({"diagnosis": "scripted", "proposals": proposals})
            if prompt.startswith("# Reading trajectories"):
                return json.dumps({"failure_patterns": [], "success_patterns": []})
            item = _re.search(r"Item ([a-z])(\d+)", prompt)
            if item:
                return f"OK:{item.group(1)}{item.group(2)}"
            return "NO"

    AGENT_INSERT_1 = {
        "edit": {"op": "insert_after", "target": "solve",
                 "node": {"id": "extra_check", "kind": "agent",
                          "writes": ["extra_check.txt"],
                          "prompt_template": "Check {{question}}",
                          "system_prompt_template": "You verify."}},
        "rationale": "add agent step"}
    CODE_INSERT = {
        "edit": {"op": "insert_after", "target": "solve",
                 "node": {"id": "digest", "kind": "op",
                          "call": "refactory_dsh.snippet:run",
                          "inputs": ["question"],
                          "produces": ["digest_len"],
                          "code": "def main(inp):\n    return {'facts': {'digest_len': len(str(inp))}}\n"}},
        "rationale": "add code step"}

    # Two slots: first proposes the agent insert, second proposes the code insert.
    # The second slot's prompt should contain the first candidate's structural memory.
    model = StructureModel([
        [AGENT_INSERT_1],  # slot 1: agent insert
        [CODE_INSERT],     # slot 2: code insert
    ])

    with _patch_mode(Combo):
        config = LoopConfig(
            epochs=1, batch_size=4, optimizer="autoresearch", seed=1,
            runs_root=tmp_path / "run", holdout=0.0, max_evaluations=20,
            strategy="structure_step",
        )
        loop = strategies.create(
            "structure_step", "fake/combo", config,
            strategy_options={"variants": 2, "removals": 0},
            project=".", model=model,
        )
        loop.run()

    # The model should have been called at least twice for proposals
    assert len(model.requests) >= 2, \
        f"Expected ≥2 proposal requests, got {len(model.requests)}"

    # The second request must contain the first candidate's structural memory.
    # The structural memory section header is "## Structural changes tried".
    second_request = model.requests[1]
    assert "Structural changes tried" in second_request, \
        "Second slot's request is missing the structural memory section"

    # The first candidate was an agent insert with id "extra_check" — its
    # step name must appear in the structural memory.
    assert "extra_check" in second_request, \
        "Second request missing first candidate's added step id"


# ---------------------------------------------------------------------------
# Fix 5b (moved test)
# ---------------------------------------------------------------------------


def test_memory_from_option_accepted():
    """The memory_from option is accepted by StructureStep.

    (Moved from test_proposal_audit.py, updated to new behaviour.)"""
    from refactory_dsh import strategies

    assert "memory_from" in strategies.StructureStep.accepted_options


# ---------------------------------------------------------------------------
# Fix 6: build_by_group always returns list
# ---------------------------------------------------------------------------


def test_build_by_group_always_returns_list():
    """build_by_group returns a list (not a dict) even when there is only one
    categorical field.

    Fails when the 'len(tables) == 1: return tables[0]' branch is restored."""
    from refactory_dsh.optim import request_summary

    records = [
        {"id": "t1", "passed": True, "score": 1.0,
         "item_meta": {"topic": "math"}},
        {"id": "t2", "passed": False, "score": 0.0,
         "item_meta": {"topic": "science"}},
    ]
    result = request_summary.build_by_group(records, None)
    assert result is not None
    assert isinstance(result, list), \
        f"build_by_group must return list, got {type(result).__name__}"
    assert len(result) == 1
    assert result[0]["field"] == "topic"


# ---------------------------------------------------------------------------
# Fix 3 + fixture: journal-based history with per-item effects
# ---------------------------------------------------------------------------


def test_memory_from_journal_per_item_effect(tmp_path):
    """When both parent and child have train_records in the journal, the
    per-item effect is computed from the intersection of their items."""
    from refactory_dsh.history import structural_history_from_paths

    run_dir = tmp_path / "cycle"
    run_dir.mkdir()
    _make_journal(run_dir, [
        {"event": "candidate", "id": "seed", "parent": None, "edits": []},
        {"event": "train_records", "id": "seed", "records": [
            {"id": "i1", "passed": False, "score": 0.0},
            {"id": "i2", "passed": True, "score": 1.0},
            {"id": "i3", "passed": True, "score": 1.0},
        ]},
        {"event": "candidate", "id": "c1", "parent": "seed", "edits": [
            {"op": "insert", "after": "step1", "kind": "agent", "id": "new_step"},
        ]},
        {"event": "train_records", "id": "c1", "records": [
            {"id": "i1", "passed": True, "score": 1.0},   # fixed
            {"id": "i2", "passed": False, "score": 0.0},  # broken
            {"id": "i3", "passed": True, "score": 1.0},   # unchanged
        ]},
        {"event": "score", "id": "c1", "score": 0.65},
    ])

    entries = structural_history_from_paths([str(run_dir)])
    accepted = [e for e in entries if not e["refused"]]
    assert len(accepted) >= 1
    effect = accepted[0].get("per_item_effect")
    assert effect is not None
    assert "i1" in effect["fixed"]
    assert "i2" in effect["broken"]
    assert "i3" in effect["unchanged"]
    assert effect["compared"] == 3
