"""Tests for adopt --candidate, rescore, two-sided sign-flip test and Holm adjustment.

Covers §8 items 4, 6, 7 and §9 of the structure-then-knobs spec.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from refactory_dsh.adopt import AdoptionError, adopt, _candidate_by_id
from refactory_dsh.loop.paired import signflip_twosided, holm_adjust


# ── Helpers ──────────────────────────────────────────────────────────────


def _write_journal(run_dir: Path, entries: list[dict], *, strategy: str = "structure_step") -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "journal.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in entries)
    )
    (run_dir / "config.json").write_text(json.dumps({
        "strategy": strategy,
        "mode": "sympy_pack/exact",
        "val_gate": False,
    }))


def _real_state() -> dict:
    from refactory_dsh import registry
    loaded = registry.load("sympy_pack", ROOT)
    return loaded.modes[0]().state_dict()


def _structure_step_entries(candidate_ids: list[str]) -> list[dict]:
    state = _real_state()
    entries = [
        {"event": "start", "mode": "sympy_pack/exact"},
        {"event": "candidate", "id": "seed", "parent": None, "edits": [], "state": state},
        {"event": "score", "id": "seed", "score": 0.5, "exit_ok": True},
    ]
    for cid in candidate_ids:
        entries.append({
            "event": "candidate", "id": cid, "parent": "seed",
            "edits": [{"op": "insert", "name": "new_step"}], "state": state,
        })
        entries.append({"event": "score", "id": cid, "score": 0.6, "exit_ok": True})
    return entries


ROOT = Path(__file__).resolve().parent.parent.parent


# ── adopt --candidate: named candidate is written (§9 / §8.4) ───────────


class TestAdoptCandidate:

    def test_named_candidate_written(self, tmp_path):
        """adopt(candidate=...) writes a package for the named candidate."""
        run_dir = tmp_path / "runs" / "run"
        _write_journal(run_dir, _structure_step_entries(["c1", "c2"]))
        result = adopt(
            run_dir, candidate="c1", as_name="adopted_c1", project=tmp_path,
        )
        assert result["candidate"] == "c1"
        assert result["audit"] == "unaudited"
        pkg = Path(result["package_root"])
        assert (pkg / "mode.py").exists()
        assert (pkg / ".adopted.json").exists()
        adopted = json.loads((pkg / ".adopted.json").read_text())
        assert adopted["audit"] == "unaudited"
        assert adopted["candidate"] == "c1"

    def test_unknown_id_refused(self, tmp_path):
        """An unknown candidate id raises AdoptionError."""
        run_dir = tmp_path / "runs" / "run"
        _write_journal(run_dir, _structure_step_entries(["c1"]))
        with pytest.raises(AdoptionError, match="no candidate.*'nonexistent'"):
            adopt(
                run_dir, candidate="nonexistent", as_name="bad", project=tmp_path,
            )

    def test_non_structure_step_refused(self, tmp_path):
        """adopt(candidate=...) refuses runs that are not structure_step."""
        run_dir = tmp_path / "runs" / "run"
        _write_journal(run_dir, _structure_step_entries(["c1"]), strategy="default")
        with pytest.raises(AdoptionError, match="structure_step"):
            adopt(
                run_dir, candidate="c1", as_name="bad", project=tmp_path,
            )

    def test_no_holdout_needed(self, tmp_path):
        """adopt(candidate=...) succeeds without holdout.json."""
        run_dir = tmp_path / "runs" / "run"
        _write_journal(run_dir, _structure_step_entries(["c1"]))
        assert not (run_dir / "holdout.json").exists()
        result = adopt(
            run_dir, candidate="c1", as_name="adopted_no_holdout", project=tmp_path,
        )
        assert result["candidate"] == "c1"


# ── Two-sided sign-flip test (§9 / §8.6) ────────────────────────────────

# Hand-computed fixture for the exact case:
# scores_a = {"i1": 0.8, "i2": 0.3, "i3": 0.6}
# scores_b = {"i1": 0.5, "i2": 0.7, "i3": 0.6}
# diffs = [0.3, -0.4, 0.0]  → nonzero = [0.3, -0.4]
# observed |sum| = |0.3 + (-0.4)| = 0.1
# n=2, 4 permutations of signs on [0.3, 0.4]:
#   mask 0 (--): |(-0.3)+(-0.4)| = 0.7 ≥ 0.1 → yes
#   mask 1 (+-): |(+0.3)+(-0.4)| = 0.1 ≥ 0.1 → yes
#   mask 2 (-+): |(-0.3)+(+0.4)| = 0.1 ≥ 0.1 → yes
#   mask 3 (++): |(+0.3)+(+0.4)| = 0.7 ≥ 0.1 → yes
# count_ge = 4, p = 4/4 = 1.0
# mean_diff = (0.3 + (-0.4) + 0.0) / 3 = -0.1/3 ≈ -0.0333...


class TestSignflipTwosided:

    def test_hand_computed_exact(self):
        """Matches the hand-computed fixture above."""
        scores_a = {"i1": 0.8, "i2": 0.3, "i3": 0.6}
        scores_b = {"i1": 0.5, "i2": 0.7, "i3": 0.6}
        result = signflip_twosided(scores_a, scores_b)
        assert result["n_paired"] == 3
        assert result["n_dropped"] == 0
        assert abs(result["mean_diff"] - (-1 / 30)) < 1e-9
        assert abs(result["p_value"] - 1.0) < 1e-9

    def test_strong_positive_shift(self):
        """All items positive: p should be small (2/2^n for n nonzero)."""
        # diffs = [0.5, 0.3, 0.2], nonzero = all 3
        # observed |sum| = 1.0
        # 8 permutations: only (+++): |0.5+0.3+0.2|=1.0 and (---): 1.0
        # count_ge = 2, p = 2/8 = 0.25
        scores_a = {"a": 1.0, "b": 0.8, "c": 0.7}
        scores_b = {"a": 0.5, "b": 0.5, "c": 0.5}
        result = signflip_twosided(scores_a, scores_b)
        assert abs(result["p_value"] - 0.25) < 1e-9
        assert abs(result["mean_diff"] - 1.0 / 3) < 1e-9

    def test_dropped_item_excluded(self):
        """An item present in only one mapping is dropped, not zero-shifted."""
        scores_a = {"i1": 1.0, "i2": 0.5, "extra": 0.9}
        scores_b = {"i1": 1.0, "i2": 0.5}
        result = signflip_twosided(scores_a, scores_b)
        assert result["n_paired"] == 2
        assert result["n_dropped"] == 1
        assert result["p_value"] == 1.0  # no nonzero diffs among shared

    def test_empty_shared(self):
        result = signflip_twosided({"a": 1.0}, {"b": 0.5})
        assert result["n_paired"] == 0
        assert result["n_dropped"] == 2
        assert result["p_value"] == 1.0

    def test_per_seed_list_averaged(self):
        """When values are lists (per-seed scores), they are averaged per item."""
        scores_a = {"i1": [0.6, 1.0]}  # mean = 0.8
        scores_b = {"i1": [0.4, 0.6]}  # mean = 0.5
        result = signflip_twosided(scores_a, scores_b)
        assert abs(result["mean_diff"] - 0.3) < 1e-9
        assert result["n_paired"] == 1

    def test_monte_carlo_deterministic(self):
        """MC path with pinned seed gives the same result each time."""
        scores_a = {str(i): float(i) / 100 for i in range(25)}
        scores_b = {str(i): float(i + 1) / 100 for i in range(25)}
        r1 = signflip_twosided(scores_a, scores_b, rng_seed=42)
        r2 = signflip_twosided(scores_a, scores_b, rng_seed=42)
        assert r1["p_value"] == r2["p_value"]


# Hand-computed fixture for 4 nonzero diffs, all positive, unequal magnitudes:
# scores_a = {"a": 0.9, "b": 0.7, "c": 0.6, "d": 0.8}
# scores_b = {"a": 0.4, "b": 0.3, "c": 0.5, "d": 0.2}
# diffs = [0.5, 0.4, 0.1, 0.6]  → all nonzero, n=4
# observed |sum| = |1.6| = 1.6
# 2^4 = 16 permutations of signs on [0.5, 0.4, 0.1, 0.6]:
# Only (++++) = 1.6 and (----) = 1.6 reach |t| ≥ 1.6
# count_ge = 2, p = 2/16 = 0.125


def test_signflip_four_items_hand():
    scores_a = {"a": 0.9, "b": 0.7, "c": 0.6, "d": 0.8}
    scores_b = {"a": 0.4, "b": 0.3, "c": 0.5, "d": 0.2}
    result = signflip_twosided(scores_a, scores_b)
    assert result["n_paired"] == 4
    assert abs(result["p_value"] - 0.125) < 1e-9
    assert abs(result["mean_diff"] - 0.4) < 1e-9


# ── Holm adjustment (§8.6) ───────────────────────────────────────────────

# Hand fixture: raw p-values [0.03, 0.08, 0.04], k=3
# Sorted: idx 0 (0.03), idx 2 (0.04), idx 1 (0.08)
# rank 0: adj = 0.03 * 3 = 0.09, running_max = 0.09
# rank 1: adj = 0.04 * 2 = 0.08, running_max = max(0.09, 0.08) = 0.09
# rank 2: adj = 0.08 * 1 = 0.08, running_max = max(0.09, 0.08) = 0.09
# adjusted = [0.09, 0.09, 0.09]


class TestHolmAdjust:

    def test_hand_fixture(self):
        raw = [0.03, 0.08, 0.04]
        adjusted = holm_adjust(raw)
        assert len(adjusted) == 3
        assert abs(adjusted[0] - 0.09) < 1e-9
        assert abs(adjusted[1] - 0.09) < 1e-9
        assert abs(adjusted[2] - 0.09) < 1e-9

    def test_single_pvalue(self):
        assert holm_adjust([0.05]) == [0.05]

    def test_empty(self):
        assert holm_adjust([]) == []

    def test_one_rejected_at_alpha(self):
        """With alpha=0.10: only the first (adjusted 0.06) is below 0.10."""
        raw = [0.02, 0.06]
        adjusted = holm_adjust(raw)
        # rank 0: 0.02 * 2 = 0.04
        # rank 1: 0.06 * 1 = 0.06, running_max = max(0.04, 0.06) = 0.06
        assert abs(adjusted[0] - 0.04) < 1e-9
        assert abs(adjusted[1] - 0.06) < 1e-9

    def test_cap_at_one(self):
        raw = [0.9, 0.95]
        adjusted = holm_adjust(raw)
        assert all(a <= 1.0 for a in adjusted)


# ── rescore (§9 / §8.7) ─────────────────────────────────────────────────


@pytest.fixture(scope="module")
def val_run(tmp_path_factory) -> Path:
    """A short run with val items, for rescore testing."""
    from refactory_dsh.loop import Loop, LoopConfig

    tmp = tmp_path_factory.mktemp("rescore")
    parts = tmp / "parts.json"
    parts.write_text(json.dumps({
        "train": ["easy_1", "easy_2", "easy_3"],
        "val": ["easy_4", "easy_5"],
    }))
    root = tmp / "run"
    loop = Loop(
        "sympy_pack/exact",
        LoopConfig(
            epochs=1, batch_size=2, seed=0, optimizer="random",
            runs_root=root, max_evaluations=4,
            parts_manifest=str(parts), holdout=0.0,
        ),
        project=ROOT,
    )
    loop.run()
    return root


def test_rescore_journals_val_event(val_run):
    """rescore writes a part_result event with per-item scores for val,
    does not touch test, and does not change the run's best/final records."""
    from refactory_dsh.adopt import best
    from refactory_dsh.loop import Loop, LoopConfig

    winner = best(val_run)
    cid = winner["candidate"]

    journal_before = (val_run / "journal.jsonl").read_text()
    test_events_before = [json.loads(l) for l in journal_before.splitlines()
                          if '"part_result"' in l and '"test"' in l]

    config_data = json.loads((val_run / "config.json").read_text())
    config = LoopConfig.from_dict({**config_data, "resume": True})

    loop = Loop("sympy_pack/exact", config, project=ROOT)
    loop.init()

    from refactory_dsh.outerloop import Run
    run = Run(_loop=loop)

    candidate = None
    for c in loop.population:
        if c.id == cid:
            candidate = c
            break
    assert candidate is not None, f"candidate {cid} not in population"

    with run.final_scoring():
        run.evaluate(candidate, part="val")

    results = loop._part_results.get(cid, {}).get("val", [])
    assert results, "no val results recorded"
    latest = results[-1]
    assert "item_scores" in latest
    assert latest["score"] is not None

    journal_after = (val_run / "journal.jsonl").read_text()
    val_lines_after = [l for l in journal_after.splitlines()
                       if '"part_result"' in l and '"val"' in l]
    val_before = [l for l in journal_before.splitlines()
                  if '"part_result"' in l and '"val"' in l]
    assert len(val_lines_after) > len(val_before), \
        "rescore should add a new val part_result event"

    last_val = json.loads(val_lines_after[-1])
    assert last_val["event"] == "part_result"
    assert last_val.get("part") == "val"
    assert last_val.get("id") == cid

    test_events_after = [l for l in journal_after.splitlines()
                         if '"part_result"' in l and '"test"' in l]
    assert len(test_events_after) == len(test_events_before), \
        "rescore should not add test events"

    best_after = best(val_run)
    assert best_after["candidate"] == winner["candidate"]
    assert best_after["score"] == winner["score"]


def test_rescore_with_spent_caps(val_run):
    """Rescore works even after the run's search budget is fully spent."""
    from refactory_dsh.adopt import best
    from refactory_dsh.loop import Loop, LoopConfig

    winner = best(val_run)
    cid = winner["candidate"]

    config_data = json.loads((val_run / "config.json").read_text())
    assert config_data.get("max_evaluations", 0) > 0, "fixture should have a cap"

    config = LoopConfig.from_dict({**config_data, "resume": True})
    loop = Loop("sympy_pack/exact", config, project=ROOT)
    loop.init()

    from refactory_dsh.outerloop import Run
    run = Run(_loop=loop)

    candidate = None
    for c in loop.population:
        if c.id == cid:
            candidate = c
            break
    assert candidate is not None

    with run.final_scoring():
        run.evaluate(candidate, part="val")

    results = loop._part_results.get(cid, {}).get("val", [])
    assert results, "rescore should produce val results even with spent caps"


def test_rescore_best_matches_adopt(val_run):
    """'--candidate best' resolves to the same candidate adopt would pick."""
    from refactory_dsh.adopt import best

    winner = best(val_run)
    # This is exactly what _cmd_rescore does when candidate == "best"
    resolved_id = winner["candidate"]

    journal_text = (val_run / "journal.jsonl").read_text()
    scores = {}
    for line in journal_text.splitlines():
        entry = json.loads(line)
        if entry.get("event") == "score":
            scores[entry["id"]] = entry["score"]

    assert resolved_id in scores, "best candidate should have a score"
    for cid, sc in scores.items():
        if cid == resolved_id:
            continue
        assert sc <= winner["score"], (
            f"candidate {cid} scored {sc} > best {winner['score']}"
        )


def test_rescore_seed_candidate(val_run):
    """Rescore works on the seed candidate, covering the case where best is seed."""
    from refactory_dsh.loop import Loop, LoopConfig

    journal_text = (val_run / "journal.jsonl").read_text()
    seed_id = None
    for line in journal_text.splitlines():
        entry = json.loads(line)
        if entry.get("event") == "candidate" and entry.get("parent") is None:
            seed_id = entry["id"]
            break
    assert seed_id is not None, "journal should have a seed candidate"

    config_data = json.loads((val_run / "config.json").read_text())
    config = LoopConfig.from_dict({**config_data, "resume": True})
    loop = Loop("sympy_pack/exact", config, project=ROOT)
    loop.init()

    seed_cand = None
    for c in loop.population:
        if c.id == seed_id:
            seed_cand = c
            break
    assert seed_cand is not None, f"seed {seed_id} should be in the population"

    from refactory_dsh.outerloop import Run
    run = Run(_loop=loop)

    with run.final_scoring():
        run.evaluate(seed_cand, part="val")

    results = loop._part_results.get(seed_id, {}).get("val", [])
    assert results, "seed should have val results after rescore"
    assert results[-1]["score"] is not None
