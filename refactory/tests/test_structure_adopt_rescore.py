"""Tests for adopt --candidate, rescore, two-sided sign-flip test and Holm adjustment.

Covers §8 items 4, 6, 7 and §9 of the structure-then-knobs spec.
"""

from __future__ import annotations

import copy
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
        a = {str(i): (1.0 if i < 15 else 0.0) for i in range(25)}
        b = {str(i): (0.0 if i < 15 else 1.0) for i in range(25)}
        p = [signflip_twosided(a, b, n_mc=200, rng_seed=s)["p_value"] for s in (1, 1, 2, 3, 4)]
        assert p[0] == p[1]
        assert len(set(p)) > 1, "a different seed draws different flips"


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


# ── Mutation-killing tests ─────────────────────────────────────────────


def test_signflip_pairs_by_item_id_not_position():
    """Only the shared id is paired, whatever the order or the other keys."""
    result = signflip_twosided({"a": 5.0, "b": 1.0}, {"c": 9.0, "b": 0.0})
    assert (result["n_paired"], result["n_dropped"]) == (1, 2)
    assert result["mean_diff"] == 1.0


def test_signflip_mc_is_two_sided():
    """25 non-zero differences (Monte Carlo): 15 of +1, 10 of -1. The exact two-sided
    p is 2 * P(Binomial(25, 1/2) >= 15) = 0.4244; one-sided would be about 0.21."""
    a = {str(i): (1.0 if i < 15 else 0.0) for i in range(25)}
    b = {str(i): (0.0 if i < 15 else 1.0) for i in range(25)}
    assert abs(signflip_twosided(a, b)["p_value"] - 0.4244) < 0.03
    assert abs(signflip_twosided(b, a)["p_value"] - 0.4244) < 0.03


def test_rescore_cli_returns_zero(val_run):
    """Mutation: _cmd_rescore replaced by return 1 is caught."""
    from refactory_dsh.cli import main as cli_main

    rc = cli_main(["rescore", "--run", str(val_run), "--candidate", "best", "--force"])
    assert rc == 0, "rescore via CLI should succeed"


def test_rescore_runs_with_the_search_rollout_cap_spent(tmp_path):
    """The re-roll is scored inside final_scoring, so a spent rollout cap (which val
    scoring does check) does not refuse it."""
    from refactory_dsh.cli import main as cli_main
    from refactory_dsh.loop import Loop, LoopConfig

    parts = tmp_path / "parts.json"
    parts.write_text(json.dumps({"train": ["easy_1", "easy_2", "easy_3"],
                                 "val": ["easy_4", "easy_5"]}))
    root = tmp_path / "run"
    loop = Loop("sympy_pack/exact",
                LoopConfig(epochs=3, batch_size=2, seed=0, optimizer="random",
                           runs_root=root, max_rollouts=6,
                           parts_manifest=str(parts), holdout=0.0),
                project=ROOT)
    loop.run()
    assert loop.rollouts >= 6
    assert cli_main(["rescore", "--run", str(root), "--candidate", "best", "--force"]) == 0


def test_rescore_refuses_a_run_from_another_commit(val_run, tmp_path, capsys):
    """The commit guard final-eval uses: a run recorded at another commit is refused
    without --force."""
    import shutil

    from refactory_dsh.cli import main as cli_main

    copy = tmp_path / "run"
    shutil.copytree(val_run, copy)
    report = json.loads((copy / "report.json").read_text())
    report.setdefault("run_record", {}).setdefault("git", {})["commit"] = "0" * 40
    (copy / "report.json").write_text(json.dumps(report))
    assert cli_main(["rescore", "--run", str(copy), "--candidate", "best"]) == 1
    assert "commit mismatch" in capsys.readouterr().err


def test_console_passes_candidate(tmp_path):
    """Mutation: console not passing --candidate is caught.
    Calls the real console entry point with adopt --candidate."""
    from refactory_dsh.console import main as console_main

    run_dir = tmp_path / "runs" / "run"
    _write_journal(run_dir, _structure_step_entries(["c1", "c2"]))
    rc = console_main([
        "adopt", "--run", str(run_dir), "--as", "console_adopted",
        "--candidate", "c1", "--project", str(tmp_path),
    ])
    assert rc == 0
    pkg = tmp_path / ".factory" / "packages" / "console_adopted"
    assert (pkg / "mode.py").exists()
    adopted = json.loads((pkg / ".adopted.json").read_text())
    assert adopted["candidate"] == "c1"
    assert adopted["audit"] == "unaudited"


# ── Rescore event marking (§3) ─────────────────────────────────────────


def test_rescore_marks_event_and_val_results_unchanged(val_run):
    """A CLI rescore marks the journaled event with rescore:true so a
    resumed loop's _val_results does not count it."""
    from refactory_dsh.adopt import best
    from refactory_dsh.loop import Loop, LoopConfig

    winner = best(val_run)
    cid = winner["candidate"]

    config_data = json.loads((val_run / "config.json").read_text())
    config = LoopConfig.from_dict({**config_data, "resume": True})
    loop_before = Loop("sympy_pack/exact", config, project=ROOT)
    loop_before.init()
    val_before = loop_before._val_results(cid)

    from refactory_dsh.cli import main as cli_main
    rc = cli_main(["rescore", "--run", str(val_run), "--candidate", "best", "--force"])
    assert rc == 0

    journal_text = (val_run / "journal.jsonl").read_text()
    rescore_events = []
    for line in journal_text.splitlines():
        entry = json.loads(line)
        if (entry.get("event") == "part_result" and entry.get("id") == cid
                and entry.get("part") == "val"):
            result = entry.get("result", {})
            if result.get("rescore"):
                rescore_events.append(entry)
    assert rescore_events, "the rescore event should be marked with rescore:true"

    config2 = LoopConfig.from_dict({**config_data, "resume": True})
    loop_after = Loop("sympy_pack/exact", config2, project=ROOT)
    loop_after.init()
    val_after = loop_after._val_results(cid)
    assert len(val_after) == len(val_before), (
        f"_val_results should be unchanged after rescore: "
        f"before={len(val_before)}, after={len(val_after)}"
    )


# ── End-to-end: adopt --candidate with changed graph ─────────────────


def _changed_state() -> dict:
    """A state where the graph has an extra node compared to the seed.

    Edges are in the canonical order that ``_mode_source`` produces after a
    round trip, so the adopted package passes ``_verify_round_trip``.
    """
    state = copy.deepcopy(_real_state())
    graph = state["graph"]
    derive = graph["nodes"]["derive"]
    new_node = copy.deepcopy(derive)
    new_node["id"] = "extra_step"
    new_node["notes"] = "an inserted structural step"
    graph["nodes"]["extra_step"] = new_node
    graph["edges"] = [
        {"source": "budget_check", "target": "derive", "condition": "reloop"},
        {"source": "budget_check", "target": "finish", "condition": "proceed"},
        {"source": "derive", "target": "budget_check", "condition": None},
        {"source": "extra_step", "target": "derive", "condition": None},
        {"source": "task_input", "target": "extra_step", "condition": None},
    ]
    return state


def test_adopt_candidate_changed_graph_loads_and_runs(tmp_path):
    """End-to-end: adopt --candidate writes a package with a changed graph
    that loads and runs on the walker."""
    from refactory_dsh import registry

    seed_state = _real_state()
    changed = _changed_state()
    assert "extra_step" in changed["graph"]["nodes"]
    assert "extra_step" not in seed_state["graph"]["nodes"]

    run_dir = tmp_path / "runs" / "run"
    entries = [
        {"event": "start", "mode": "sympy_pack/exact"},
        {"event": "candidate", "id": "seed", "parent": None, "edits": [], "state": seed_state},
        {"event": "score", "id": "seed", "score": 0.5, "exit_ok": True},
        {"event": "candidate", "id": "struct1", "parent": "seed",
         "edits": [{"op": "insert", "name": "extra_step"}], "state": changed},
        {"event": "score", "id": "struct1", "score": 0.7, "exit_ok": True},
    ]
    _write_journal(run_dir, entries)

    result = adopt(
        run_dir, candidate="struct1", as_name="adopted_struct",
        project=tmp_path, flatten=True,
    )
    assert result["candidate"] == "struct1"
    assert result["audit"] == "unaudited"

    pkg_root = Path(result["package_root"])
    assert (pkg_root / "mode.py").exists()

    loaded = registry.load("adopted_struct", tmp_path)
    mode_cls = loaded.modes[0]
    mode = mode_cls()
    adopted_state = mode.state_dict()
    assert "extra_step" in adopted_state["graph"]["nodes"], (
        "adopted mode should have the extra_step node from the changed graph"
    )


def test_reporting_and_paired_selection_skip_a_re_roll():
    """The val mean a report shows and the paired selector's item evidence read the
    run's own val occasions, never a re-roll."""
    from types import SimpleNamespace

    from refactory_dsh.loop.gating import _val_occasion_mean
    from refactory_dsh.loop.paired import PairedSelector

    own = {"score": 1.0, "item_scores": [["a", 1.0, 1]]}
    reroll = {"score": 0.0, "item_scores": [["a", 0.0, 1]], "rescore": True}
    assert _val_occasion_mean([own, reroll]) == 1.0
    loop = SimpleNamespace(_part_results={"c": {"val": [own, reroll]}})
    assert PairedSelector._latest_item_scores(loop, "c") == {"a": 1.0}
    selector = PairedSelector()
    selector._record_latest_item_scores("c", loop)
    assert selector.evidence.get("c") == {"a": [1.0]}



@pytest.mark.parametrize("verb", ["rescore", "final-eval"])
def test_a_reopened_run_gets_the_model_client_its_config_describes(
        val_run, tmp_path, monkeypatch, verb):
    """The model proposer (the default) refuses a loop built with no model client, so
    a run reopened by final-eval or rescore is given the client its saved config's
    resolved profile describes, on the same routes."""
    import shutil

    import refactory_dsh.loop as loop_module
    from refactory_dsh.cli import main as cli_main
    from refactory_dsh.model import DshModelClient

    copy = tmp_path / "run"
    shutil.copytree(val_run, copy)
    config = json.loads((copy / "config.json").read_text())
    routes = {"worker_backend": "claude_code", "provider": "", "model": "m-1"}
    config["optimizer"] = "autoresearch"
    config["resolved_profile"] = {**(config.get("resolved_profile") or {}),
                                  "settings": {**config, **routes}}
    (copy / "config.json").write_text(json.dumps(config))
    seen = {}

    class Built(Exception):
        pass

    def capture(mode_id, config, project=None, model=None, **_):
        seen["model"] = model
        raise Built

    monkeypatch.setattr(loop_module, "Loop", capture)
    args = ["--candidate", "best"] if verb == "rescore" else []
    assert cli_main([verb, "--run", str(copy), *args, "--force"]) == 1
    model = seen["model"]
    assert isinstance(model, DshModelClient)
    assert {k: model.context()[k] for k in routes} == routes


def test_a_reopened_run_whose_proposer_asks_no_model_gets_no_client(
        val_run, monkeypatch):
    """A run built with no model client (the random proposer) reopens as it was
    built: a client it never had would change its evaluation context."""
    import refactory_dsh.loop as loop_module
    from refactory_dsh.cli import main as cli_main

    seen = {}

    class Built(Exception):
        pass

    def capture(mode_id, config, project=None, model=None, **_):
        seen["model"] = model
        raise Built

    monkeypatch.setattr(loop_module, "Loop", capture)
    assert cli_main(["rescore", "--run", str(val_run), "--candidate", "best", "--force"]) == 1
    assert seen == {"model": None}


def test_final_test_off_scores_no_test_and_rescore_tests_the_winner_once(tmp_path, capsys):
    """With final_test off the run ends with no test rollout and still succeeds; then
    `rescore --part test` scores the winner, and only it, on test."""
    from refactory_dsh.cli import main as cli_main
    from refactory_dsh.loop import Loop, LoopConfig

    parts = tmp_path / "parts.json"
    parts.write_text(json.dumps({"train": ["easy_1", "easy_2", "easy_3"],
                                 "val": ["easy_4", "easy_5"], "test": ["easy_6", "easy_7"]}))
    root = tmp_path / "run"
    Loop("sympy_pack/exact",
         LoopConfig(epochs=1, batch_size=2, seed=0, optimizer="random", runs_root=root,
                    max_evaluations=4, parts_manifest=str(parts), holdout=0.0,
                    final_test=False),
         project=ROOT).run()

    events = [json.loads(line) for line in (root / "journal.jsonl").read_text().splitlines()]
    assert not [e for e in events if e.get("event") == "part_result" and e.get("part") == "test"]
    skipped = [e for e in events if e.get("event") == "final_evaluation"
               and e.get("step_type") == "test_eval"]
    assert skipped and skipped[-1]["action"] == "skipped"
    assert "final_test is off" in skipped[-1]["reason"]
    assert json.loads((root / "report.json").read_text())["exit_ok"] is True

    capsys.readouterr()
    assert cli_main(["rescore", "--run", str(root), "--candidate", "best", "--part", "test",
                     "--force"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    # This toy task keeps no per-item records, so only the score is checked here.
    assert out["part"] == "test" and out["score"] is not None
    events = [json.loads(line) for line in (root / "journal.jsonl").read_text().splitlines()]
    tests = [e for e in events if e.get("event") == "part_result" and e.get("part") == "test"]
    assert [e.get("id") for e in tests] == [out["candidate"]]
