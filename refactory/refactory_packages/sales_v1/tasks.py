"""Sales V1: Datasets and Tasks for the four-stage sales analysis pipeline.

Each stage has its own task with a scorer. Ground truth comes from the seeded
generator, so every answer is deterministic. Test-split ground truth is sealed:
mode steps receive only dirty inputs, never the clean reference.
"""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

from refactory_dsh.tasks import Dataset, ScorerOutput, Task, Verdict

from . import generate

_GROUND_TRUTH_CACHE: dict[str, generate.GeneratedDataset] = {}


def _get_dataset(dataset_id: str) -> generate.GeneratedDataset:
    if dataset_id not in _GROUND_TRUTH_CACHE:
        for ds in generate.all_datasets():
            _GROUND_TRUTH_CACHE[ds.dataset_id] = ds
    return _GROUND_TRUTH_CACHE[dataset_id]


def _all_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for ds in generate.all_datasets():
        items.append({
            "id": ds.dataset_id,
            "dirty_orders_json": json.dumps(ds.dirty_orders),
            "dirty_stores_json": json.dumps(ds.dirty_stores),
            "promotions_json": json.dumps(ds.promotions),
            "question": (
                "Analyze sales data to find any promotional effects "
                "on revenue. Clean the data, aggregate by "
                "region/month/promo, identify true effects, "
                "and produce a report."
            ),
            "answer": json.dumps({
                "effect_region": ds.true_effect["region"],
                "effect_month": ds.true_effect["month"],
                "effect_pct": ds.spec.effect_pct,
            }),
        })
    return items


# -- Clean task --------------------------------------------------------------

class CleanDataset(Dataset):
    inputs = (
        "dirty_orders_json", "dirty_stores_json", "question",
    )
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        self._items = _all_items()

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


def clean_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    ds = _get_dataset(item["id"])
    true_clean = sorted(
        ds.clean_orders, key=lambda r: r["order_id"],
    )
    try:
        text = Path(output.files["clean.csv"]).read_text()
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False, prediction="no clean.csv",
        )

    reader = csv.DictReader(io.StringIO(text))
    result_rows = sorted(
        list(reader), key=lambda r: int(r.get("order_id", 0)),
    )

    if len(result_rows) != len(true_clean):
        return Verdict(
            score=0.0, passed=False,
            prediction=(
                f"row count {len(result_rows)} != {len(true_clean)}"
            ),
        )

    cols = [
        "order_id", "store_id", "month",
        "category", "price", "quantity",
    ]
    matches = 0
    total = 0
    for i, true_row in enumerate(true_clean):
        if i >= len(result_rows):
            break
        result_row = result_rows[i]
        for col in cols:
            total += 1
            try:
                if col == "price":
                    tv = float(true_row[col])
                    rv = float(result_row.get(col, "0"))
                    if abs(rv - tv) < 0.02:
                        matches += 1
                else:
                    tv = str(true_row[col]).strip()
                    rv = str(result_row.get(col, "")).strip()
                    if rv == tv:
                        matches += 1
            except (ValueError, KeyError):
                pass

    score = matches / total if total > 0 else 0.0
    return Verdict(
        score=score, passed=score > 0.9,
        prediction=f"{matches}/{total} cells match",
    )


class CleanTask(Task):
    name = "sales_v1_clean"
    graded_files = ("clean.csv",)

    def __init__(self) -> None:
        super().__init__(CleanDataset(), scorer=clean_scorer)


# -- Summarize task ----------------------------------------------------------

class SummarizeDataset(Dataset):
    inputs = (
        "clean_orders_json", "clean_stores_json",
        "promotions_json", "question",
    )
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        items: list[dict[str, Any]] = []
        for ds in generate.all_datasets():
            items.append({
                "id": ds.dataset_id,
                "clean_orders_json": json.dumps(ds.clean_orders),
                "clean_stores_json": json.dumps(ds.clean_stores),
                "promotions_json": json.dumps(ds.promotions),
                "question": (
                    "Aggregate the clean sales data by region, "
                    "month, and promotion status."
                ),
                "answer": json.dumps({
                    "effect_region": ds.true_effect["region"],
                    "effect_month": ds.true_effect["month"],
                }),
            })
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


def summarize_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    ds = _get_dataset(item["id"])
    true_summary = generate.compute_true_summary(ds)
    try:
        text = Path(output.files["summary.csv"]).read_text()
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False, prediction="no summary.csv",
        )

    reader = csv.DictReader(io.StringIO(text))
    result_rows = list(reader)

    required_cols = {
        "region", "month", "total_revenue", "order_count",
    }
    if result_rows:
        actual_cols = set(result_rows[0].keys())
        if not required_cols.issubset(actual_cols):
            missing = required_cols - actual_cols
            return Verdict(
                score=0.0, passed=False,
                prediction=f"missing cols: {missing}",
            )

    true_key = {(r["region"], r["month"]) for r in true_summary}
    result_key = {
        (r.get("region", ""), int(r.get("month", 0)))
        for r in result_rows
    }
    overlap = len(true_key & result_key)
    total = len(true_key)
    score = overlap / total if total > 0 else 0.0
    return Verdict(
        score=score, passed=score > 0.8,
        prediction=f"{overlap}/{total} groups match",
    )


class SummarizeTask(Task):
    name = "sales_v1_summarize"
    graded_files = ("summary.csv",)

    def __init__(self) -> None:
        super().__init__(
            SummarizeDataset(), scorer=summarize_scorer,
        )


# -- FindEffect task ---------------------------------------------------------

class FindEffectDataset(Dataset):
    inputs = ("summary_json", "question")
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        items: list[dict[str, Any]] = []
        for ds in generate.all_datasets():
            true_summary = generate.compute_true_summary(ds)
            items.append({
                "id": ds.dataset_id,
                "summary_json": json.dumps(true_summary),
                "question": (
                    "From the summary data, identify which region "
                    "and month had a genuine promotional effect on "
                    "revenue. Report the effect size. Ignore "
                    "patterns caused by data errors."
                ),
                "answer": json.dumps({
                    "region": ds.true_effect["region"],
                    "month": ds.true_effect["month"],
                    "effect_pct": ds.spec.effect_pct,
                    "decoy_region": ds.decoy["region"],
                    "decoy_month": ds.decoy["month"],
                }),
            })
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


def find_effect_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    answer = json.loads(item["answer"])
    try:
        result = json.loads(
            Path(output.files["effect.json"]).read_text(),
        )
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False,
            prediction="no effect.json",
        )

    if not isinstance(result, dict):
        return Verdict(
            score=0.0, passed=False,
            prediction="effect.json is not a JSON object",
        )

    score = 0.0
    notes: list[str] = []

    if result.get("region", "") == answer["region"]:
        score += 0.3
        notes.append("region correct")
    else:
        notes.append(
            f"region wrong: {result.get('region', '')} "
            f"!= {answer['region']}"
        )

    if result.get("month", 0) == answer["month"]:
        score += 0.3
        notes.append("month correct")
    else:
        notes.append(
            f"month wrong: {result.get('month', 0)} "
            f"!= {answer['month']}"
        )

    found_pct = result.get("effect_pct", 0.0)
    true_pct = answer["effect_pct"]
    if abs(found_pct - true_pct) <= 0.05:
        score += 0.2
        notes.append("size within +/-5pp")
    else:
        notes.append(
            f"size off: {found_pct:.3f} vs {true_pct:.3f}"
        )

    if not result.get("decoy_reported", True):
        score += 0.2
        notes.append("decoy correctly rejected")
    else:
        notes.append("decoy wrongly reported")

    return Verdict(
        score=score, passed=score >= 0.8,
        prediction="; ".join(notes),
    )


class FindEffectTask(Task):
    name = "sales_v1_find_effect"
    graded_files = ("effect.json",)

    def __init__(self) -> None:
        super().__init__(
            FindEffectDataset(), scorer=find_effect_scorer,
        )


# -- Report task -------------------------------------------------------------

class ReportDataset(Dataset):
    inputs = ("effect_json", "question")
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        items: list[dict[str, Any]] = []
        for ds in generate.all_datasets():
            effect_info = generate.compute_true_effect(ds)
            items.append({
                "id": ds.dataset_id,
                "effect_json": json.dumps(effect_info),
                "question": (
                    "Write a brief report describing the findings "
                    "from the sales analysis. Include a table of "
                    "the key numbers and reference the effect.json "
                    "data."
                ),
                "answer": json.dumps(effect_info),
            })
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


def report_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    answer = json.loads(item["answer"])
    try:
        report_text = Path(output.files["report.md"]).read_text()
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False, prediction="no report.md",
        )

    score = 0.0
    notes: list[str] = []

    if answer.get("region", "") in report_text:
        score += 0.25
        notes.append("region mentioned")
    if str(answer.get("month", "")) in report_text:
        score += 0.25
        notes.append("month mentioned")

    effect_pct = answer.get("effect_pct", 0.0)
    pct_strs = [
        f"{effect_pct:.2%}",
        f"{effect_pct:.1%}",
        f"{effect_pct:.4f}",
        str(round(effect_pct * 100, 1)),
    ]
    if any(s in report_text for s in pct_strs):
        score += 0.25
        notes.append("effect size mentioned")

    if (
        "effect" in report_text.lower()
        or "finding" in report_text.lower()
    ):
        score += 0.25
        notes.append("findings discussed")

    return Verdict(
        score=score, passed=score >= 0.75,
        prediction="; ".join(notes),
    )


class ReportTask(Task):
    name = "sales_v1_report"
    graded_files = ("report.md",)

    def __init__(self) -> None:
        super().__init__(ReportDataset(), scorer=report_scorer)


# -- Pipeline flat task (all stages in one) ----------------------------------

class PipelineFlatDataset(Dataset):
    inputs = (
        "dirty_orders_json", "dirty_stores_json",
        "promotions_json", "question",
    )
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        self._items = _all_items()

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


def pipeline_flat_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    try:
        result = json.loads(
            Path(output.files["effect.json"]).read_text(),
        )
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False,
            prediction="no effect.json",
        )

    if not isinstance(result, dict):
        return Verdict(
            score=0.0, passed=False,
            prediction="effect.json is not a JSON object",
        )

    answer = json.loads(item["answer"])
    score = 0.0
    notes: list[str] = []

    if result.get("region") == answer["effect_region"]:
        score += 0.35
        notes.append("region correct")
    if result.get("month") == answer["effect_month"]:
        score += 0.35
        notes.append("month correct")
    found_pct = result.get("effect_pct", 0.0)
    if abs(found_pct - answer["effect_pct"]) <= 0.05:
        score += 0.3
        notes.append("size within +/-5pp")

    return Verdict(
        score=score, passed=score >= 0.7,
        prediction="; ".join(notes),
    )


class PipelineFlatTask(Task):
    name = "sales_v1_pipeline_flat"
    graded_files = ("effect.json",)

    def __init__(self) -> None:
        super().__init__(
            PipelineFlatDataset(), scorer=pipeline_flat_scorer,
        )
