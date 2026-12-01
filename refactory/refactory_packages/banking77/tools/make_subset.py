"""Select all messages per intent from Banking77 test.csv (seed 0, 480 items).

Usage:
    python -I tools/make_subset.py /path/to/test.csv data.jsonl
"""
from __future__ import annotations

import csv
import json
import random
import sys

INTENTS = [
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
]

PER_INTENT = 40
SEED = 0


def main(src: str, dst: str) -> None:
    intent_set = set(INTENTS)
    buckets: dict[str, list[dict[str, str]]] = {k: [] for k in INTENTS}
    with open(src, newline="") as fh:
        for row in csv.DictReader(fh):
            cat = row["category"]
            if cat in intent_set:
                buckets[cat].append(row)
    rng = random.Random(SEED)
    items: list[dict[str, str]] = []
    qid = 0
    for intent in INTENTS:
        pool = list(buckets[intent])
        rng.shuffle(pool)
        for row in pool[:PER_INTENT]:
            items.append({
                "qid": f"b77_{qid:03d}",
                "message": row["text"],
                "answer": intent,
            })
            qid += 1
    with open(dst, "w") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")
    print(f"Wrote {len(items)} items to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
