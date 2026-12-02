"""`best`, `adopt` and `package smoke` say which score they print.

Score equals raw_score (no size penalty). `adopt` and `best` label the raw score;
`package smoke` labels the mode's own score.
"""
from __future__ import annotations

from pathlib import Path

from refactory_dsh import console, registry
from refactory_dsh.adopt import adopt
from refactory_dsh.loop import Loop, LoopConfig


def test_adopt_best_and_smoke_label_their_scores(tmp_path):
    run = tmp_path / "first-search"
    config = LoopConfig(optimizer="random", edit_preset="knob_only", evaluator="walker",
                        epochs=2, batch_size=4, max_evaluations=8, seed=5, runs_root=run)
    report = Loop("circle_packing/adaptive", config, project=Path(".")).run()
    best = report["best"]
    assert best["score"] == best["raw_score"], "score equals raw_score (no penalty)"

    adopted = adopt(run, as_name="labelled_tuned", project=tmp_path)
    assert (adopted["score"], adopted["raw_score"]) == (best["score"], best["raw_score"])
    note = f"{format(round(best['score'], 6), 'g')} raw"
    assert adopted["score_note"] == note
    shown = console._best_payload(run, keep_state=False)
    assert (shown["score_note"], shown["raw_score"]) == (note, best["raw_score"])

    smoked = registry.smoke(tmp_path, adopted["mode"])
    assert smoked["score_note"] == (f"{format(round(smoked['score'], 6), 'g')} raw: the mode's "
                                    "own score, without a search's cost penalty")


def test_a_score_with_no_penalty_or_no_raw_score_does_not_claim_one():
    from refactory_dsh.adopt import _score_basis

    old = [{"event": "score", "id": "a", "score": 0.5}]
    assert _score_basis(old, "a", 0.5) == {
        "score_note": "0.5 as the run recorded it; no raw score to compare"}
    with_raw = [{"event": "score", "id": "a", "score": 0.9, "raw_score": 0.9,
                 "nodes": 8}]
    assert _score_basis(with_raw, "a", 0.9) == {
        "raw_score": 0.9, "score_note": "0.9 raw"}
