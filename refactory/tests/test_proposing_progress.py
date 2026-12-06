"""Progress output while the optimizer is proposing.

Covers the ``proposing`` event, heartbeat timer, random-optimizer silence,
and note-vs-warning rendering on the ``init`` line.
"""

from __future__ import annotations

import time

import pytest

from refactory_dsh import events
from refactory_dsh.loop.config import NO_DATA_ITEMS, NO_VALIDATION

_NOOP = lambda self, *a, **kw: None
_EMPTY = lambda self, *a, **kw: {}
_EMPTY_LIST = lambda self, *a, **kw: []


def _make_loop(*, uses_model, propose_fn=None, model_name="fake-model"):
    seed = type("C", (), {"id": "seed", "evaluated": True, "score": 0.5, "exit_ok": True})()
    emitted: list[dict] = []
    _propose_fn, _model_name = propose_fn, model_name

    optimizer = type("opt", (), {
        "name": "autoresearch" if uses_model else "random",
        "uses_model": uses_model, "proposal_rounds": 0, "proposal_failures": [],
        "stop_check": staticmethod(lambda: False),
        "repairs_used": classmethod(lambda cls, e: 0),
    })

    class L:
        epoch, generation, evaluations = 1, 0, 0
        config = type("C", (), {
            "progress": True, "print_events": False, "verbose": False,
            "val_gate": False, "batch_size": 2, "elite": 1, "edit_preset": "broad",
            "attempts": 1, "portfolio": "", "proposal_drafts": 1,
            "allowed_ops": (), "allow_code_nodes": True, "new_step_tools": True,
            "lessons": False, "analysts": False, "step_review": False,
            "structure_guidance": False, "run_ledger": True, "train_minibatch": 0,
            "strategy_options": {}, "parent_picker": "",
            "runs_root": ".factory/loop/model-search",
        })()
        population, rejections, loss = [seed], [], {}
        kept, rejected, strategy_decision, proposals = set(), set(), {}, {}
        bound, model, _custom_strategy = "", None, None
        _round_refusals, _proposal_notes, _defer_smoke = {}, {}, False

        def _progress(self, step, **f):
            emitted.append({"step": step, **f})
        def _proposer_model_name(self):
            return _model_name
        select_parents = lambda self, n, **kw: [seed]
        batch_size = lambda self, run: 2
        def propose(self, run, parents, n):
            return _propose_fn() if _propose_fn else []
        install = lambda self, run, p, par: []
        _stop_requested = _NOOP
        _gated_parents = _EMPTY_LIST
        _refresh_edited_records = _NOOP
        _memory_pass = _NOOP
        _context = _NOOP
        _val_scores = _EMPTY
        _val_item_scores = _EMPTY
        _round_levels = _EMPTY_LIST
        _split_proposal_calls = lambda self, n: False
        _write_analysis = _NOOP
        _append_rejections = _NOOP
        _rejection_codes = _EMPTY
        _journal = _NOOP

    L.optimizer = optimizer
    return L(), emitted


# ── (a) proposing line names model and runs-root ────────────────────────

def test_proposing_line_names_model_and_runs_root(monkeypatch):
    from refactory_dsh.loop import propose as propose_mod
    loop, emitted = _make_loop(uses_model=True, model_name="deepseek-v4-pro")
    monkeypatch.setattr(propose_mod, "HEARTBEAT_INTERVAL_S", 999)
    propose_mod._ProposeMixin.optimizer_step(loop, run=None)

    [ev] = [e for e in emitted if e["step"] == "proposing"]
    assert ev["model"] == "deepseek-v4-pro"
    assert ev["runs_root"] == ".factory/loop/model-search"
    rendered = events.render(ev | {"epoch": 1})
    assert "deepseek-v4-pro" in rendered
    assert ".factory/loop/model-search" in rendered
    assert "<runs-root>" not in rendered


# ── (b) heartbeats fire at interval and stop ────────────────────────────

def test_heartbeat_fires_and_stops_on_return_and_on_raise(monkeypatch):
    from refactory_dsh.loop import propose as propose_mod

    def slow():
        time.sleep(0.3)
        return []

    loop, emitted = _make_loop(uses_model=True, propose_fn=slow)
    monkeypatch.setattr(propose_mod, "HEARTBEAT_INTERVAL_S", 0.08)
    propose_mod._ProposeMixin.optimizer_step(loop, run=None)

    hb = [e for e in emitted if e["step"] == "proposing_heartbeat"]
    assert len(hb) >= 1 and "elapsed_s" in hb[0]
    after = len(hb)
    time.sleep(0.2)
    assert len([e for e in emitted if e["step"] == "proposing_heartbeat"]) == after

    def failing():
        time.sleep(0.2)
        raise RuntimeError("down")

    loop2, emitted2 = _make_loop(uses_model=True, propose_fn=failing)
    monkeypatch.setattr(propose_mod, "HEARTBEAT_INTERVAL_S", 0.05)
    with pytest.raises(RuntimeError, match="down"):
        propose_mod._ProposeMixin.optimizer_step(loop2, run=None)
    hb2 = [e for e in emitted2 if e["step"] == "proposing_heartbeat"]
    assert len(hb2) >= 1
    after2 = len(hb2)
    time.sleep(0.15)
    assert len([e for e in emitted2 if e["step"] == "proposing_heartbeat"]) == after2


# ── (c) random optimizer prints neither ─────────────────────────────────

def test_random_optimizer_emits_no_proposing():
    from refactory_dsh.loop import propose as propose_mod
    loop, emitted = _make_loop(uses_model=False)
    propose_mod._ProposeMixin.optimizer_step(loop, run=None)
    assert not [e for e in emitted if e["step"] in ("proposing", "proposing_heartbeat")]


# ── (d) note vs warning rendering ───────────────────────────────────────

def test_init_warning_vs_note_rendering():
    base = {"step": "init", "epoch": 0, "optimizer": "auto", "epochs": 2,
            "batch_size": 4, "population": 1}
    warn = events.render({**base, "warning": NO_VALIDATION})
    assert "warning: no validation items" in warn
    note = events.render({**base, "note": NO_DATA_ITEMS})
    assert "scoring each candidate on the mode itself" in note
    assert "warning:" not in note
