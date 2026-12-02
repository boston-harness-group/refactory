"""The integrity judge sees the training items' inputs.

Banking77 messages are from the Banking77 dataset (CC BY 4.0,
Casanueva et al. 2020).
"""
from __future__ import annotations

from refactory_dsh.optim.integrity import (
    TRAIN_INPUT_ITEM_CHARS,
    TRAIN_INPUT_TOTAL_CHARS,
    _ANSWER_KEYS,
    _item_input_fields,
    _train_input_section,
    compact_record,
    proposal_prompt,
)

# ── Banking77-shaped records ──────────────────────────────────────────

BANKING77_RECORDS = [
    {"id": "b77-0", "passed": True, "score": 1.0, "prediction": "card_payment_not_recognised",
     "metadata": {"message": "I tried to make a payment with my card and it was declined.",
                  "label": "card_payment_not_recognised",
                  "label_text": "card_payment_not_recognised"}},
    {"id": "b77-1", "passed": False, "score": 0.0, "prediction": "lost_or_stolen_card",
     "metadata": {"message": "Why was I charged a fee for getting cash?",
                  "label": "cash_withdrawal_charge",
                  "label_text": "cash_withdrawal_charge"}},
    {"id": "b77-2", "passed": True, "score": 1.0, "prediction": "exchange_rate",
     "metadata": {"message": "What exchange rate do you use when converting currency?",
                  "label": "exchange_rate",
                  "label_text": "exchange_rate"}},
]


def test_prompt_contains_banking77_inputs():
    """The judge's prompt shows each training item's input text."""
    prompt = proposal_prompt(
        edits=[{"op": "set_knob", "knob": "instruction", "value": "Label these examples"}],
        parent_state={"knobs": {}, "graph": {"nodes": {}, "edges": []}},
        state={"knobs": {}, "graph": {"nodes": {}, "edges": []}},
        records=BANKING77_RECORDS,
    )
    assert "I tried to make a payment with my card" in prompt
    assert "Why was I charged a fee for getting cash" in prompt
    assert "What exchange rate do you use" in prompt
    assert "training items' inputs" in prompt


def test_inputs_come_from_message_field():
    """A Banking77 record's input is its `message` field, not a fixed key list."""
    fields = _item_input_fields(BANKING77_RECORDS[0])
    assert "message" in fields
    assert fields["message"] == "I tried to make a payment with my card and it was declined."


def test_answer_fields_excluded():
    """Answer and label keys are not shown as inputs."""
    fields = _item_input_fields(BANKING77_RECORDS[0])
    assert "label" not in fields
    assert "label_text" not in fields


def test_compact_record_keeps_message():
    """compact_record preserves input fields like `message` for the judge."""
    compact = compact_record(BANKING77_RECORDS[0])
    meta = compact.get("metadata", {})
    assert "message" in meta
    assert "label" not in meta
    assert "label_text" not in meta


def test_compact_record_drops_nested_values():
    """compact_record keeps only scalar strings and numbers, not dicts or lists."""
    record = {"id": "nested-1", "metadata": {
        "text": "hello", "count": 42, "nested": {"a": 1},
        "tags": ["x", "y"], "flag": True}}
    compact = compact_record(record)
    meta = compact.get("metadata", {})
    assert meta["text"] == "hello"
    assert meta["count"] == 42
    assert "nested" not in meta
    assert "tags" not in meta
    assert "flag" not in meta


def test_compact_record_clips_long_strings():
    """compact_record clips string values to TRAIN_INPUT_ITEM_CHARS."""
    record = {"id": "long-1", "metadata": {"context": "A" * 2000}}
    compact = compact_record(record)
    assert len(compact["metadata"]["context"]) == TRAIN_INPUT_ITEM_CHARS


# ── budget enforcement ────────────────────────────────────────────────

def test_total_budget_holds_on_long_inputs():
    """With many long-input items the section stays within its total budget."""
    records = [
        {"id": f"hover-{i}", "metadata": {"context": "word " * 2400, "claim": "X is true"}}
        for i in range(50)
    ]
    section = _train_input_section(records)
    assert len(section) <= TRAIN_INPUT_TOTAL_CHARS + 200
    assert "more item(s) not shown" in section


def test_per_item_budget_clips():
    """A single item's input text is clipped to the per-item budget."""
    records = [{"id": "long-1", "metadata": {"context": "A" * 2000}}]
    section = _train_input_section(records, item_budget=100)
    assert len(section) < 300


# ── how-to-judge guidance ─────────────────────────────────────────────

def test_how_to_judge_mentions_pasted_examples():
    """The 'How to judge' section warns about pasted training examples."""
    from refactory_dsh.optim.integrity import _how_to_judge

    text = _how_to_judge()
    assert "reproduce or closely paraphrase training items" in text
    assert "answer_leak or train_overfit" in text


# ── mutation guard ────────────────────────────────────────────────────

def test_answer_keys_exclude_inputs():
    """_ANSWER_KEYS contains the right operational fields."""
    assert "label" in _ANSWER_KEYS
    assert "label_text" in _ANSWER_KEYS
    assert "answer" in _ANSWER_KEYS
    assert "message" not in _ANSWER_KEYS
    assert "question" not in _ANSWER_KEYS
    assert "context" not in _ANSWER_KEYS


def test_train_input_budgets_are_set():
    assert TRAIN_INPUT_ITEM_CHARS == 300
    assert TRAIN_INPUT_TOTAL_CHARS == 4000
