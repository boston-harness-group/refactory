"""Banking77: Dataset and Task for intent classification.

480 items (40 per intent x 12 confusable intents) — the full test split for
12 confusable intents from Banking77 (Casanueva et al. 2020).  Scored by ``answer_match``: the model's
reply must name the intent label exactly (case-insensitive, whitespace-
collapsed).

The task card (task.toml) is the source of truth for the schema (inputs,
answer, scorer) and the split spec; this module loads both from it.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from refactory_dsh.tasks import Dataset, Metric, Task, answer_match

_CARD = Path(__file__).parent / "task.toml"
_DATA = Path(__file__).parent / "data.jsonl"

INTENTS = (
    "balance_not_updated_after_bank_transfer",
    "card_not_working",
    "card_payment_not_recognised",
    "compromised_card",
    "contactless_not_working",
    "declined_card_payment",
    "declined_transfer",
    "failed_transfer",
    "pending_card_payment",
    "pending_transfer",
    "transfer_not_received_by_recipient",
    "virtual_card_not_working",
)


@functools.cache
def _load_card() -> dict[str, Any]:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[no-redef]
    return tomllib.loads(_CARD.read_text())


@functools.cache
def _load_rows() -> tuple[dict[str, Any], ...]:
    card = _load_card()
    id_field = card.get("id", "id")
    rows: list[dict[str, Any]] = []
    with open(_DATA) as fh:
        for line in fh:
            row = json.loads(line)
            rows.append({
                "id": row[id_field],
                "message": row["message"],
                "answer": row["answer"],
            })
    return tuple(rows)


class Banking77Dataset(Dataset):

    def __init__(self) -> None:
        card = _load_card()
        self.inputs = tuple(card.get("inputs", ()))
        self.answer = card.get("answer", "answer")
        self.split = dict(card["split"]) if "split" in card else None
        self._items = [dict(r) for r in _load_rows()]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


class Banking77Task(Task):
    name = "banking77"
    # As graded by `refactory_dsh.tasks.answer_match` (the card's ``scorer``): 1.0 when
    # the reply's final line, with an answer prefix, quotes and a closing period
    # stripped, equals the item's intent label ignoring case and spacing; else 0.0.
    metrics = {"accuracy": Metric(
        "1 when the reply's final answer is the message's intent label (case and "
        "spacing ignored), else 0", "maximize")}
    graded_files = ("answer.txt",)
    item_fields = ("message",)

    def __init__(self) -> None:
        super().__init__(Banking77Dataset(), scorer=answer_match)
