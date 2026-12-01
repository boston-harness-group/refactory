"""Verbatim-copy detection: ``E-copy`` refuses edits that embed train-item text."""
from __future__ import annotations

from refactory_dsh.optim.copy_check import REFUSAL_CODE, copy_match


def _record(item_id: str, input_text: str) -> dict:
    return {"id": item_id, "metadata": {"question": input_text}}


def _edit(text: str) -> dict:
    return {"op": "set_knob", "knob": "instruction", "value": text}


# ── core matching ────────────────────────────────────────────────────────

def test_refused_on_10_word_span():
    """Ten consecutive words from an item input → E-copy."""
    item_input = "the quick brown fox jumps over the lazy dog near the river"
    edit_text = "When you see the quick brown fox jumps over the lazy dog near, apply this rule"
    refusals = copy_match([_edit(edit_text)], {}, [_record("item-1", item_input)], threshold=8)
    assert len(refusals) == 1
    assert refusals[0].startswith(REFUSAL_CODE)
    assert "item-1" in refusals[0]


def test_allowed_on_7_word_span():
    """Seven consecutive words when threshold is 8 → pass."""
    item_input = "the quick brown fox jumps over the lazy dog near the river"
    edit_text = "When quick brown fox jumps over the lazy, do something"
    refusals = copy_match([_edit(edit_text)], {}, [_record("item-1", item_input)], threshold=8)
    assert refusals == []


def test_allowed_when_parent_had_it():
    """Inherited text: the parent state already contained the copied span → pass."""
    item_input = "the quick brown fox jumps over the lazy dog near the river"
    copied_span = "the quick brown fox jumps over the lazy dog near"
    parent_state = {"knobs": {"instruction": {"value": f"Rule: {copied_span} and more"}}}
    edit_text = f"Updated rule: {copied_span} and something else"
    refusals = copy_match([_edit(edit_text)], parent_state,
                          [_record("item-1", item_input)], threshold=8)
    assert refusals == []


def test_refusal_lists_item_id():
    """The refusal message names the item whose input was copied."""
    item_input = "solve this equation for x given these constraints and boundary conditions"
    edit_text = "solve this equation for x given these constraints and boundary conditions exactly"
    refusals = copy_match([_edit(edit_text)], {}, [_record("puzzle-42", item_input)],
                          threshold=8)
    assert len(refusals) == 1
    assert "puzzle-42" in refusals[0]


# ── normalisation ────────────────────────────────────────────────────────

def test_normalisation_ignores_case_and_punctuation():
    """Case differences and punctuation do not break the match."""
    item_input = "What is the CAPITAL of France, and why?"
    edit_text = "what is the capital of france and why is it important"
    refusals = copy_match([_edit(edit_text)], {}, [_record("geo-1", item_input)],
                          threshold=8)
    assert len(refusals) == 1


# ── threshold = 0 turns check off ───────────────────────────────────────

def test_threshold_zero_disables():
    item_input = "solve this equation for x given these constraints and boundary conditions"
    edit_text = item_input
    refusals = copy_match([_edit(edit_text)], {}, [_record("x", item_input)], threshold=0)
    assert refusals == []


# ── no false positives ──────────────────────────────────────────────────

def test_no_match_on_unrelated_text():
    item_input = "the quick brown fox jumps over the lazy dog"
    edit_text = "apply a simple rule to every input that starts with a greeting"
    refusals = copy_match([_edit(edit_text)], {}, [_record("x", item_input)], threshold=8)
    assert refusals == []


def test_empty_records_pass():
    refusals = copy_match([_edit("anything")], {}, [], threshold=8)
    assert refusals == []


def test_empty_edits_pass():
    refusals = copy_match([], {}, [_record("x", "some input text words")], threshold=8)
    assert refusals == []
