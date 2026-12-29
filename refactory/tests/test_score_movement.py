"""An item whose Task scores a share of it right (a score between 0 and 1) moves by its
score everywhere the proposer and its memory compare two scorings of it: one rule
(`optim.request.items.movement`, `best_and_rest`). A Task whose scores are only 0 or 1
reads exactly as before."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from refactory_dsh.optim import analysts, memory, request_summary
from refactory_dsh.optim.edit_effect import edit_effect, effect_lines
from refactory_dsh.optim.request.context import _effect_text
from refactory_dsh.optim.request.items import (
    MOVED_BY_SCORE, STEP, VARIES_BY_SCORE, best_and_rest, graded, movement)
from refactory_dsh.optim.structure_memory import per_item_effect


def _r(score: float, item: str = "i", passed: bool | None = None, **more: Any) -> dict[str, Any]:
    return {"id": item, "score": score, "passed": score == 1.0 if passed is None else passed,
            **more}


@pytest.mark.parametrize("before, after, moved, category", [
    (0.2, 0.9, "up", "improved"), (0.9, 0.2, "down", "regressed"),
    (0.5, 0.5, "same", "persistent_fail"), (0.5, 1.0, "up", "improved"),
    (1.0, 0.75, "down", "regressed"), (0.0, 0.25, "up", "improved"),
    # The smallest step: 0.2 of the range moves, less does not (the flag still does).
    (0.5, 0.7, "up", "improved"), (0.7, 0.5, "down", "regressed"),
    (0.5, 0.69, "same", "persistent_fail"), (0.69, 0.5, "same", "persistent_fail"),
    (0.95, 1.0, "up", "improved"), (1.0, 0.95, "down", "regressed"),
    # Only 0 and 1: by the pass flag, as before.
    (0.0, 1.0, "up", "improved"), (1.0, 0.0, "down", "regressed"),
    (0.0, 0.0, "same", "persistent_fail"), (1.0, 1.0, "same", "stable_success")])
def test_an_item_moves_by_its_score_where_it_scores_a_share(before, after, moved, category):
    assert movement(_r(before), _r(after)) == moved
    assert memory.category(_r(before), _r(after)) == category


def test_a_zero_or_one_score_follows_the_pass_flag_not_the_score():
    """A Task may pass an item it scores 0 (a constraint, a second metric): untouched."""
    assert not graded(_r(0.0), _r(1.0), _r(1), {"id": "x"}, {"score": True})
    assert movement(_r(1.0, passed=False), _r(0.0, passed=True)) == "up"
    # The flag decides when it changed, whatever a share did; a small move is none.
    assert movement(_r(0.9, passed=False), _r(0.3, passed=True)) == "up"
    assert movement(_r(0.5, passed=True), _r(0.6, passed=True)) == "same"
    assert f"changed by {STEP} or more" in MOVED_BY_SCORE and STEP == 0.2
    for said in (MOVED_BY_SCORE, VARIES_BY_SCORE):
        assert "so one item's move alone proves nothing" in said
    assert memory.category(_r(0.0, passed=True), _r(0.0, passed=True)) == "stable_success"


def _comparison(prev: list[dict], curr: list[dict]) -> str:
    entries, _missing = memory.pairs(prev, curr, [r["id"] for r in prev])
    return memory._comparison(entries, {}, True)


def test_the_memory_comparison_counts_partial_progress_and_says_how():
    text = _comparison([_r(0.2, "a"), _r(0.9, "b"), _r(0.0, "c")],
                       [_r(0.9, "a"), _r(0.2, "b"), _r(0.0, "c")])
    assert "- Improved (wrong -> right): 1\n- Regressed (right -> wrong): 1\n" in text
    assert "- Persistent failures (wrong -> wrong): 1" in text and MOVED_BY_SCORE in text
    plain = _comparison([_r(0.0, "a"), _r(1.0, "b")], [_r(1.0, "a"), _r(1.0, "b")])
    assert "- Improved (wrong -> right): 1" in plain and "share" not in plain


def _ran(score: float, item: str, *steps: str) -> dict[str, Any]:
    return _r(score, item, exchanges=[{"node": s, "response": "r"} for s in steps], steps=[])


def test_the_edit_effect_follows_items_whose_score_moved():
    parent = [_ran(0.25, "up", "solve"), _ran(0.75, "down", "solve"), _ran(0.5, "same", "solve")]
    child = [_ran(0.75, "up", "solve", "check"), _ran(0.25, "down", "solve", "check"),
             _ran(0.5, "same", "solve", "check")]
    effect = edit_effect(parent, child, new_steps={"check"})
    assert effect["fixed"]["items"] == 1 and effect["broken"]["items"] == 1
    assert effect_lines(effect)[-1] == MOVED_BY_SCORE
    plain = edit_effect([_ran(1.0, "a", "solve")], [_ran(0.0, "a", "solve", "check")],
                        new_steps={"check"})
    assert "by_score" not in plain and MOVED_BY_SCORE not in effect_lines(plain)
    assert not edit_effect([_ran(0.0, "a", "solve")], [_ran(0.0, "a", "solve", "check")],
                           new_steps={"check"})


def test_the_per_item_effect_compares_a_share_by_score():
    def item(score: float) -> dict[str, Any]:
        return {"passed": score == 1.0, "score": score, "part": "train"}

    effect = per_item_effect(
        {"a": item(0.2), "b": item(0.9), "c": item(0.0), "d": item(0.5), "e": item(0.5)},
        {"a": item(0.9), "b": item(0.2), "c": item(1.0), "d": item(0.5), "e": item(0.6)})
    assert effect["by_score"] == {"up": ["a"], "down": ["b"], "same": ["d", "e"]}
    assert effect["fixed"] == ["c"] and effect["broken"] == [] and effect["unchanged"] == []
    text = _effect_text(effect)
    assert ("4 scored a share between 0 and 1 (or with no pass flag recorded; a share that "
            "moved by less than 0.2 with its pass flag unchanged counts as the same), compared "
            "by score: score up a; score down b; same score 2") in text
    plain = per_item_effect({"a": item(0.0), "b": item(1.0)}, {"a": item(1.0), "b": item(1.0)})
    assert plain == {"compared": 2, "parts": {"train": 2}, "fixed": ["a"], "broken": [],
                     "unchanged": ["b"], "val_items": []}
    unflagged = per_item_effect({"a": {"passed": None, "score": 0.0, "part": "val"}},
                                {"a": {"passed": None, "score": 1.0, "part": "val"}})
    assert unflagged == {"compared": 1, "parts": {"val": 1}, "fixed": [], "broken": [],
                         "unchanged": [], "val_items": ["a"],
                         "by_score": {"up": ["a"], "down": [], "same": []}}
    assert "1 with no pass flag recorded, compared by score" in _effect_text(unflagged)


def test_an_items_scorings_split_at_its_best_score():
    low, mid, top, top2 = _r(0.2), _r(0.5), _r(0.9), _r(0.9)
    assert best_and_rest([mid, top, low, top2]) == ([top, top2], [low, mid])
    # Within the smallest step of the best one: not a failing run of the item.
    close, passed = _r(0.75), _r(1.0)
    assert best_and_rest([close, top, low]) == ([close, top], [low])
    assert best_and_rest([top, passed]) == ([passed], [top]), "the pass flag still splits"
    assert best_and_rest([mid, mid]) == ([mid, mid], [])
    right, wrong = _r(1.0), _r(0.0)
    assert best_and_rest([wrong, right, wrong]) == ([right], [wrong, wrong])


def _flips(records: dict[str, list[dict]]) -> list[dict[str, Any]]:
    from refactory_dsh.loop.context import _ContextMixin as owner

    return owner._flip_items(SimpleNamespace(_train_item_records=records))


def test_the_contrast_items_and_stability_see_a_score_that_differs_between_candidates():
    records = {"c1": [_r(0.2, "a"), _r(0.5, "b"), _r(1.0, "c"), _r(0.0, "d")],
               "c2": [_r(0.9, "a"), _r(0.5, "b"), _r(1.0, "c"), _r(0.0, "d")],
               "c3": [_r(0.4, "a"), _r(0.5, "b"), _r(1.0, "c"), _r(0.0, "d")]}
    (flip,) = _flips(records)
    assert flip["item"] == "a" and flip["scorings"] == 3 and flip["pass_rate"] == 0.333
    assert flip["pass_record"]["score"] == 0.9 and flip["fail_record"]["score"] == 0.2
    stability = request_summary.build_item_stability(records)
    assert stability == {"always_pass": 1, "never_pass": 2, "scorings": 3, "by_score": True,
                         "sometimes_pass": [{"item": "a", "pass_rate": 0.333, "scorings": 3}]}
    assert VARIES_BY_SCORE in request_summary._item_stability_lines(stability)


def test_only_zero_and_one_scores_read_as_before():
    records = {"c1": [_r(0.0, "a"), _r(1.0, "b"), _r(0.0, "c")],
               "c2": [_r(1.0, "a"), _r(1.0, "b"), _r(0.0, "c")]}
    (flip,) = _flips(records)
    assert flip == {"item": "a", "pass_rate": 0.5, "scorings": 2,
                    "pass_record": records["c2"][0], "fail_record": records["c1"][0]}
    stability = request_summary.build_item_stability(records)
    assert stability == {"always_pass": 1, "never_pass": 1, "scorings": 2,
                         "sometimes_pass": [{"item": "a", "pass_rate": 0.5, "scorings": 2}]}
    assert VARIES_BY_SCORE not in request_summary._item_stability_lines(stability)


def test_the_contrast_request_says_how_a_share_is_read():
    from test_request_summary_dedup import _ctx, _rec

    def flips(low: float, high: float) -> list[dict[str, Any]]:
        return [{"item": "t1", "pass_rate": 0.5, "scorings": 2,
                 "pass_record": {**_rec("t1", high == 1.0), "score": high},
                 "fail_record": {**_rec("t1", False), "score": low}}]

    ctx = _ctx([_rec("t1", True), _rec("t1", False)])
    assert VARIES_BY_SCORE in analysts.contrast_batch(ctx, flips(0.2, 0.9), "p")[0]
    assert VARIES_BY_SCORE not in analysts.contrast_batch(ctx, flips(0.0, 1.0), "p")[0]


def test_the_every_item_table_says_the_score_of_a_share():
    from test_request_order import FINDINGS, _ctx as request_ctx, _many

    records = [{**r, "score": 0.4} if r["id"] == "f1" else r for r in _many()]
    for ctx in (request_ctx(records, findings=FINDINGS), request_ctx(records)):
        table = ctx.render().split("### Every item\n", 1)[1].split("\n\n", 1)[0]
        assert "| f1 | answered wrong (score 0.4) |" in table
        assert table.count("(score ") == 1
    plain = request_ctx(_many(), findings=FINDINGS).render()
    assert "(score " not in plain.split("### Every item\n", 1)[1].split("\n\n", 1)[0]
