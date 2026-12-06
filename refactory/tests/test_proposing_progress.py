"""Progress output while the optimizer is proposing.

The failure this locks down: a model-driven search was silent for ~590 s while
it proposed, so a new user thought it hung. The ``proposing`` event prints one
line before the model call, and ``proposing_heartbeat`` fires every
``HEARTBEAT_INTERVAL_S`` until the call returns or raises.
"""

from __future__ import annotations

import io
import threading
import time
from unittest.mock import patch

import pytest

from refactory_dsh import events
from refactory_dsh.loop.config import NO_DATA_ITEMS, NO_VALIDATION


# ── event rendering ──────────────────────────────────────────────────────

def test_proposing_event_renders_model_and_batch():
    line = events.render({
        "step": "proposing", "epoch": 1, "model": "deepseek-v4-pro",
        "batch_size": 4,
    })
    assert line is not None
    assert "deepseek-v4-pro" in line
    assert "4 proposal(s)" in line
    assert "refactory status" in line


def test_proposing_event_renders_without_model_name():
    line = events.render({
        "step": "proposing", "epoch": 2, "model": "", "batch_size": 3,
    })
    assert line is not None
    assert "the model" in line
    assert "3 proposal(s)" in line


def test_heartbeat_event_renders_elapsed_minutes():
    line = events.render({
        "step": "proposing_heartbeat", "epoch": 1, "elapsed_s": 240,
    })
    assert line is not None
    assert "still proposing" in line
    assert "4 min" in line


def test_proposing_events_are_meaningful():
    assert "proposing" in events.MEANINGFUL
    assert "proposing_heartbeat" in events.MEANINGFUL


def test_proposing_event_printed_at_default_level():
    stream = io.StringIO()
    printer = events.Printer(stream)
    printer({"step": "proposing", "epoch": 1, "model": "test", "batch_size": 2})
    assert "proposing" not in stream.getvalue() or "test" in stream.getvalue()
    assert stream.getvalue().strip() != ""


# ── heartbeat fires and stops ────────────────────────────────────────────

class _FakeCandidate:
    """Minimal stand-in for a Candidate, so select_parents returns something."""
    def __init__(self, cid: str = "seed"):
        self.id = cid
        self.evaluated = True
        self.score = 0.5
        self.exit_ok = True


def test_heartbeat_fires_at_interval_and_stops_on_return(monkeypatch):
    """The heartbeat timer fires while the proposer is working and stops when
    it returns. The test patches HEARTBEAT_INTERVAL_S to a short value."""
    from refactory_dsh.loop import propose as propose_mod

    emitted: list[dict] = []
    seed = _FakeCandidate()

    class FakeLoop:
        epoch = 1
        generation = 0
        evaluations = 0
        config = type("C", (), {
            "progress": True, "print_events": False, "verbose": False,
            "val_gate": False, "batch_size": 2, "elite": 1, "edit_preset": "broad",
            "attempts": 1, "portfolio": "", "proposal_drafts": 1,
            "allowed_ops": (), "allow_code_nodes": True, "new_step_tools": True,
            "lessons": False, "analysts": False, "step_review": False,
            "structure_guidance": False, "run_ledger": True, "train_minibatch": 0,
            "strategy_options": {}, "parent_picker": "",
        })()
        population = [seed]
        rejections = []
        loss = {}
        kept = set()
        rejected = set()
        strategy_decision = {}
        proposals = {}
        bound = ""
        _custom_strategy = None
        _round_refusals = {}
        _proposal_notes = {}
        _defer_smoke = False

        class optimizer:
            name = "autoresearch"
            uses_model = True
            proposal_rounds = 0
            proposal_failures = []

            class _client:
                @staticmethod
                def route():
                    return {"model": "fake-model"}

            @staticmethod
            def stop_check():
                return False

            @classmethod
            def repairs_used(cls, epoch):
                return 0

        def _progress(self, step, **fields):
            emitted.append({"step": step, **fields})

        def _stop_requested(self):
            return False

        def select_parents(self, n, **kwargs):
            return [seed]

        def _gated_parents(self):
            return [seed]

        def _refresh_edited_records(self):
            pass

        def _memory_pass(self):
            pass

        def _context(self):
            return None

        def _val_scores(self):
            return {}

        def _val_item_scores(self):
            return {}

        def _round_levels(self):
            return []

        def _split_proposal_calls(self, n):
            return False

        def batch_size(self, run):
            return 2

        def propose(self, run, parents, n):
            time.sleep(0.3)
            return []

        def install(self, run, proposals, parents):
            return []

        def _write_analysis(self):
            pass

        def _append_rejections(self, rejections):
            pass

        def _rejection_codes(self):
            return {}

        def _journal(self, *args, **kwargs):
            pass

    monkeypatch.setattr(propose_mod, "HEARTBEAT_INTERVAL_S", 0.1)

    loop = FakeLoop()
    propose_mod._ProposeMixin.optimizer_step(loop, run=None)

    proposing = [e for e in emitted if e["step"] == "proposing"]
    heartbeats = [e for e in emitted if e["step"] == "proposing_heartbeat"]

    assert len(proposing) == 1
    assert proposing[0]["model"] == "fake-model"
    assert proposing[0]["batch_size"] == 2
    assert len(heartbeats) >= 1
    assert "elapsed_s" in heartbeats[0]


def test_heartbeat_stops_on_exception(monkeypatch):
    """The heartbeat stops cleanly when the propose call raises."""
    from refactory_dsh.loop import propose as propose_mod

    emitted: list[dict] = []
    seed = _FakeCandidate()

    class FakeLoop:
        epoch = 1
        generation = 0
        evaluations = 0
        config = type("C", (), {
            "progress": True, "print_events": False, "verbose": False,
            "val_gate": False, "batch_size": 2, "elite": 1, "edit_preset": "broad",
            "attempts": 1, "portfolio": "", "proposal_drafts": 1,
            "allowed_ops": (), "allow_code_nodes": True, "new_step_tools": True,
            "lessons": False, "analysts": False, "step_review": False,
            "structure_guidance": False, "run_ledger": True, "train_minibatch": 0,
            "strategy_options": {}, "parent_picker": "",
        })()
        population = [seed]
        rejections = []
        loss = {}
        kept = set()
        rejected = set()
        strategy_decision = {}
        proposals = {}
        bound = ""
        _custom_strategy = None
        _round_refusals = {}
        _proposal_notes = {}
        _defer_smoke = False

        class optimizer:
            name = "autoresearch"
            uses_model = True
            proposal_rounds = 0
            proposal_failures = []

            class _client:
                @staticmethod
                def route():
                    return {"model": "test-model"}

            @staticmethod
            def stop_check():
                return False

            @classmethod
            def repairs_used(cls, epoch):
                return 0

        def _progress(self, step, **fields):
            emitted.append({"step": step, **fields})

        def _stop_requested(self):
            return False

        def select_parents(self, n, **kwargs):
            return [seed]

        def _gated_parents(self):
            return [seed]

        def _refresh_edited_records(self):
            pass

        def _memory_pass(self):
            pass

        def _round_levels(self):
            return []

        def _split_proposal_calls(self, n):
            return False

        def batch_size(self, run):
            return 2

        def propose(self, run, parents, n):
            time.sleep(0.15)
            raise RuntimeError("model is down")

        def install(self, run, proposals, parents):
            return []

        def _journal(self, *args, **kwargs):
            pass

    monkeypatch.setattr(propose_mod, "HEARTBEAT_INTERVAL_S", 0.05)

    loop = FakeLoop()
    with pytest.raises(RuntimeError, match="model is down"):
        propose_mod._ProposeMixin.optimizer_step(loop, run=None)

    heartbeats = [e for e in emitted if e["step"] == "proposing_heartbeat"]
    assert len(heartbeats) >= 1
    # The heartbeat thread must be stopped: wait a bit and check no more arrive.
    count_after = len(heartbeats)
    time.sleep(0.15)
    new_heartbeats = [e for e in emitted if e["step"] == "proposing_heartbeat"]
    assert len(new_heartbeats) == count_after


def test_no_heartbeat_for_random_optimizer(monkeypatch):
    """A non-model optimizer (random) does not emit proposing events."""
    from refactory_dsh.loop import propose as propose_mod

    emitted: list[dict] = []
    seed = _FakeCandidate()

    class FakeLoop:
        epoch = 1
        generation = 0
        evaluations = 0
        config = type("C", (), {
            "progress": True, "print_events": False, "verbose": False,
            "val_gate": False, "batch_size": 2, "elite": 1, "edit_preset": "broad",
            "attempts": 1, "portfolio": "", "proposal_drafts": 1,
            "allowed_ops": (), "allow_code_nodes": True, "new_step_tools": True,
            "lessons": False, "analysts": False, "step_review": False,
            "structure_guidance": False, "run_ledger": True, "train_minibatch": 0,
            "strategy_options": {}, "parent_picker": "",
        })()
        population = [seed]
        rejections = []
        loss = {}
        kept = set()
        rejected = set()
        strategy_decision = {}
        proposals = {}
        bound = ""
        _custom_strategy = None
        _round_refusals = {}
        _proposal_notes = {}
        _defer_smoke = False

        class optimizer:
            name = "random"
            uses_model = False
            proposal_rounds = 0
            proposal_failures = []

            @staticmethod
            def stop_check():
                return False

            @classmethod
            def repairs_used(cls, epoch):
                return 0

        def _progress(self, step, **fields):
            emitted.append({"step": step, **fields})

        def _stop_requested(self):
            return False

        def select_parents(self, n, **kwargs):
            return [seed]

        def _gated_parents(self):
            return [seed]

        def _refresh_edited_records(self):
            pass

        def _memory_pass(self):
            pass

        def _round_levels(self):
            return []

        def _split_proposal_calls(self, n):
            return False

        def batch_size(self, run):
            return 2

        def propose(self, run, parents, n):
            return []

        def install(self, run, proposals, parents):
            return []

        def _write_analysis(self):
            pass

        def _append_rejections(self, rejections):
            pass

        def _rejection_codes(self):
            return {}

        def _journal(self, *args, **kwargs):
            pass

    loop = FakeLoop()
    propose_mod._ProposeMixin.optimizer_step(loop, run=None)

    proposing = [e for e in emitted if e["step"] == "proposing"]
    heartbeats = [e for e in emitted if e["step"] == "proposing_heartbeat"]
    assert len(proposing) == 0
    assert len(heartbeats) == 0


# ── no-data-items note vs validation warning ─────────────────────────────

def test_init_with_no_validation_shows_warning_prefix():
    line = events.render({
        "step": "init", "epoch": 0, "optimizer": "autoresearch",
        "epochs": 2, "batch_size": 4, "population": 1,
        "warning": NO_VALIDATION,
    })
    assert line is not None
    assert "warning: no validation items" in line


def test_init_with_no_data_items_shows_note_without_warning_prefix():
    line = events.render({
        "step": "init", "epoch": 0, "optimizer": "autoresearch",
        "epochs": 2, "batch_size": 4, "population": 1,
        "warning": NO_DATA_ITEMS,
    })
    assert line is not None
    assert "scoring each candidate on the mode itself" in line
    assert "warning:" not in line


# ── mutation guard ────────────────────────────────────────────────────────

def test_removing_heartbeat_emit_breaks_a_test(monkeypatch):
    """Removing the heartbeat emit from optimizer_step must cause a test
    failure. This test verifies the coupling."""
    from refactory_dsh.loop import propose as propose_mod

    emitted: list[dict] = []
    seed = _FakeCandidate()

    class FakeLoop:
        epoch = 1
        generation = 0
        evaluations = 0
        config = type("C", (), {
            "progress": True, "print_events": False, "verbose": False,
            "val_gate": False, "batch_size": 2, "elite": 1, "edit_preset": "broad",
            "attempts": 1, "portfolio": "", "proposal_drafts": 1,
            "allowed_ops": (), "allow_code_nodes": True, "new_step_tools": True,
            "lessons": False, "analysts": False, "step_review": False,
            "structure_guidance": False, "run_ledger": True, "train_minibatch": 0,
            "strategy_options": {}, "parent_picker": "",
        })()
        population = [seed]
        rejections = []
        loss = {}
        kept = set()
        rejected = set()
        strategy_decision = {}
        proposals = {}
        bound = ""
        _custom_strategy = None
        _round_refusals = {}
        _proposal_notes = {}
        _defer_smoke = False

        class optimizer:
            name = "autoresearch"
            uses_model = True
            proposal_rounds = 0
            proposal_failures = []

            class _client:
                @staticmethod
                def route():
                    return {"model": "fake-model"}

            @staticmethod
            def stop_check():
                return False

            @classmethod
            def repairs_used(cls, epoch):
                return 0

        def _progress(self, step, **fields):
            emitted.append({"step": step, **fields})

        def _stop_requested(self):
            return False

        def select_parents(self, n, **kwargs):
            return [seed]

        def _gated_parents(self):
            return [seed]

        def _refresh_edited_records(self):
            pass

        def _memory_pass(self):
            pass

        def _round_levels(self):
            return []

        def _split_proposal_calls(self, n):
            return False

        def batch_size(self, run):
            return 2

        def propose(self, run, parents, n):
            time.sleep(0.3)
            return []

        def install(self, run, proposals, parents):
            return []

        def _write_analysis(self):
            pass

        def _append_rejections(self, rejections):
            pass

        def _rejection_codes(self):
            return {}

        def _journal(self, *args, **kwargs):
            pass

    monkeypatch.setattr(propose_mod, "HEARTBEAT_INTERVAL_S", 0.1)

    loop = FakeLoop()
    propose_mod._ProposeMixin.optimizer_step(loop, run=None)

    heartbeats = [e for e in emitted if e["step"] == "proposing_heartbeat"]
    # This assertion is exactly what breaks when the heartbeat emit is removed.
    assert len(heartbeats) >= 1, (
        "No heartbeat events emitted — the heartbeat was removed or broken"
    )
