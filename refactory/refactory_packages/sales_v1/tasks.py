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
    store_region = {
        s["store_id"]: s["region"] for s in ds.clean_stores
    }
    true_by_id: dict[int, dict[str, Any]] = {}
    for r in ds.clean_orders:
        row = dict(r)
        row["region"] = store_region.get(r["store_id"], "Unknown")
        true_by_id[r["order_id"]] = row

    try:
        text = Path(output.files["clean.csv"]).read_text()
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False, prediction="no clean.csv",
        )

    reader = csv.DictReader(io.StringIO(text))
    result_by_id: dict[int, dict[str, str]] = {}
    for r in reader:
        try:
            oid = int(r.get("order_id", 0))
        except (ValueError, TypeError):
            continue
        result_by_id[oid] = r

    cols = [
        "order_id", "store_id", "region", "month",
        "category", "price", "quantity",
    ]
    matches = 0
    total = 0
    for oid, true_row in true_by_id.items():
        result_row = result_by_id.get(oid)
        for col in cols:
            total += 1
            if result_row is None:
                continue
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

    extra_ids = set(result_by_id.keys()) - set(true_by_id.keys())
    total += len(extra_ids) * len(cols)

    order_score = matches / total if total > 0 else 0.0

    result_store_regions: dict[int, str] = {}
    for r in result_by_id.values():
        sid = int(r.get("store_id", 0))
        if sid not in result_store_regions:
            result_store_regions[sid] = r.get("region", "")
    n_stores = len(store_region)
    store_ok = sum(
        1 for sid, reg in store_region.items()
        if result_store_regions.get(sid) == reg
    )
    store_score = store_ok / n_stores if n_stores > 0 else 1.0

    score = round(0.65 * order_score + 0.35 * store_score, 6)
    return Verdict(
        score=score, passed=score > 0.9,
        prediction=(
            f"orders {matches}/{total} cells; "
            f"stores {store_ok}/{n_stores} regions"
        ),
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

    true_agg: dict[tuple[str, int], dict[str, float]] = {}
    for r in true_summary:
        k = (r["region"], r["month"])
        if k not in true_agg:
            true_agg[k] = {"total_revenue": 0.0, "order_count": 0}
        true_agg[k]["total_revenue"] += r["total_revenue"]
        true_agg[k]["order_count"] += r["order_count"]

    result_agg: dict[tuple[str, int], dict[str, float]] = {}
    for r in result_rows:
        try:
            k = (r.get("region", ""), int(r.get("month", 0)))
        except (ValueError, TypeError):
            continue
        if k not in result_agg:
            result_agg[k] = {"total_revenue": 0.0, "order_count": 0}
        try:
            result_agg[k]["total_revenue"] += float(
                r.get("total_revenue", 0),
            )
            result_agg[k]["order_count"] += int(
                float(r.get("order_count", 0)),
            )
        except (ValueError, TypeError):
            pass

    value_cols = ["total_revenue", "order_count"]
    all_cols = ["region", "month"] + value_cols
    matches = 0
    total = 0
    for k, true_vals in true_agg.items():
        result_vals = result_agg.get(k)
        for col in all_cols:
            total += 1
            if result_vals is None:
                continue
            if col in ("region", "month"):
                matches += 1
            elif col == "total_revenue":
                tv = true_vals["total_revenue"]
                rv = result_vals["total_revenue"]
                if tv == 0:
                    if rv == 0:
                        matches += 1
                elif abs(rv - tv) / abs(tv) < 0.02:
                    matches += 1
            elif col == "order_count":
                if result_vals["order_count"] == int(
                    true_vals["order_count"],
                ):
                    matches += 1

    extra_keys = set(result_agg.keys()) - set(true_agg.keys())
    total += len(extra_keys) * len(all_cols)

    score = matches / total if total > 0 else 0.0
    return Verdict(
        score=score, passed=score > 0.8,
        prediction=f"{matches}/{total} cells match",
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

    matches = 0
    total = 0
    notes: list[str] = []

    total += 1
    if answer.get("region", "") in report_text:
        matches += 1
        notes.append("region")

    total += 1
    if str(answer.get("month", "")) in report_text:
        matches += 1
        notes.append("month")

    effect_pct = answer.get("effect_pct", 0.0)
    pct_strs = [
        f"{effect_pct:.2%}",
        f"{effect_pct:.1%}",
        f"{effect_pct:.4f}",
        str(round(effect_pct * 100, 1)),
        str(round(effect_pct * 100, 2)),
    ]
    total += 1
    if any(s in report_text for s in pct_strs):
        matches += 1
        notes.append("effect_pct")

    for ci_key in ("ci_lo", "ci_hi"):
        ci_val = answer.get(ci_key, 0.0)
        if ci_val is None:
            continue
        total += 1
        ci_strs = [
            f"{ci_val:.4f}",
            f"{ci_val:.2%}",
            str(round(ci_val * 100, 1)),
        ]
        if any(s in report_text for s in ci_strs):
            matches += 1
            notes.append(ci_key)

    score = matches / total if total > 0 else 0.0
    return Verdict(
        score=score, passed=score >= 0.6,
        prediction=f"{matches}/{total} numbers: {', '.join(notes)}",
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
