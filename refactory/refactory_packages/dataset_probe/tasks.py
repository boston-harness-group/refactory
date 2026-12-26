from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from refactory_dsh.tasks import Dataset, Metric, ScorerOutput, Task, Verdict


class CountingDataset(Dataset):
    """Two fixed items with no inputs and no answer field."""

    inputs = ()

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict[str, Any]:
        return [{"id": "alpha"}, {"id": "beta"}][index]


def _counting_score(item: dict, output: ScorerOutput) -> Verdict:
    seen_path = output.files.get("seen.json")
    if seen_path is None or not seen_path.exists():
        return Verdict(score=0.0, passed=False)
    try:
        recorded = json.loads(seen_path.read_text())
    except json.JSONDecodeError:
        return Verdict(score=0.0, passed=False)
    ids = [str(entry) for entry in recorded.get("ids", [])]
    enough = len(ids) >= int(recorded.get("min_items", 1))
    passed = enough and item["id"] in ids
    score = 1.0 if item["id"] == "alpha" and passed else 0.5 if passed else 0.0
    return Verdict(score=score, passed=passed)


class CountingTask(Task):
    """Two items, each judged by whether the pass wrote its own record."""

    name = "counting"
    # As graded by `_counting_score`: 0.0 unless seen.json lists the item's id and at
    # least ``min_items`` ids; then 1.0 for the item ``alpha`` and 0.5 for the other.
    metrics = {"recorded": Metric(
        "whether the pass's seen.json lists the item's own id and enough ids: 0 when "
        "not; when it does, 1 for the item alpha and 0.5 for the other", "maximize")}
    item_fields: tuple[str, ...] = ()
    grader_fields: tuple[str, ...] = ()
    graded_files = ("seen.json",)

    def __init__(self) -> None:
        super().__init__(CountingDataset(), scorer=_counting_score)
