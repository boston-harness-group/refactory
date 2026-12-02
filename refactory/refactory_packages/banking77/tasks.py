"""Banking77: Dataset and Task for intent classification.

480 items (40 per intent x 12 confusable intents) — the full test split for
12 confusable intents from Banking77 (Casanueva et al. 2020).  Scored by ``answer_match``: the model's
reply must name the intent label exactly (case-insensitive, whitespace-
collapsed).
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from refactory_dsh.tasks import Dataset, Task, answer_match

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
def _load_rows() -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    with open(_DATA) as fh:
        for line in fh:
            row = json.loads(line)
            rows.append({
                "id": row["qid"],
                "message": row["message"],
                "answer": row["answer"],
            })
    return tuple(rows)


class Banking77Dataset(Dataset):
    inputs = ("message",)
    answer = "answer"
    split = {"val": 0.33, "test": 0.33, "seed": 0, "stratify": "answer"}

    def __init__(self) -> None:
        self._items = [dict(r) for r in _load_rows()]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


class Banking77Task(Task):
    name = "banking77"
    graded_files = ("answer.txt",)

    def __init__(self) -> None:
        super().__init__(Banking77Dataset(), scorer=answer_match)
