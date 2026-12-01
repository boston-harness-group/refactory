"""adopt.best() uses origin/main's tie-break order for non-default strategies."""
from __future__ import annotations

import json

from refactory_dsh.adopt import best


def _journal_entries(candidates, *, strategy="default", val_gate=False):
    """Minimal journal entries for adopt.best()."""
    entries = []
    for cid, score, edits in candidates:
        entries.append({"event": "candidate", "id": cid,
                        "state": {"knobs": {}, "graph": {"nodes": {}, "edges": []}},
                        "edits": edits})
        entries.append({"event": "score", "id": cid, "exit_ok": True, "score": score})
    return entries


def _write_run(tmp_path, candidates, *, strategy="default", val_gate=False):
    journal = tmp_path / "journal.jsonl"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"strategy": strategy, "val_gate": val_gate}))
    lines = []
    for entry in _journal_entries(candidates, strategy=strategy, val_gate=val_gate):
        lines.append(json.dumps(entry))
    journal.write_text("\n".join(lines))


def test_default_strategy_uses_speed_tiebreak(tmp_path):
    """Strategy 'default' breaks score ties by speed/cost/order, not by id."""
    _write_run(tmp_path, [("z-slow", 0.9, []), ("a-fast", 0.9, [])], strategy="default")
    result = best(tmp_path)
    # With the new tie-break, population order (z-slow=0, a-fast=1) wins since
    # neither has speed/cost data.  The key point: it does NOT use id string order
    # (which would pick "a-fast").
    assert result["candidate"] == "z-slow"


def test_skillopt_strategy_uses_origin_main_order(tmp_path):
    """Strategy 'skillopt' breaks score ties by candidate id, as origin/main did."""
    _write_run(tmp_path, [("z-slow", 0.9, []), ("a-fast", 0.9, [])], strategy="skillopt")
    result = best(tmp_path)
    assert result["candidate"] == "a-fast"


def test_gepa_strategy_uses_origin_main_order(tmp_path):
    """Strategy 'gepa' breaks score ties by candidate id, as origin/main did."""
    _write_run(tmp_path, [("z-slow", 0.9, []), ("a-fast", 0.9, [])], strategy="gepa")
    result = best(tmp_path)
    assert result["candidate"] == "a-fast"
