"""Sales V1: Datasets and Tasks for the four-stage sales analysis pipeline.

Each stage has its own task with a scorer. Scorers are LOCAL: each scores the
stage against what is correct given the input it actually received, not the
global truth. When a stage runs alone its input IS the truth, so local and
truth-based scores coincide. In a chain, damage upstream does not leak into
downstream scores.
"""
from __future__ import annotations

import csv
import io
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

from refactory_dsh.tasks import Dataset, ScorerOutput, Task, Verdict

from . import generate

_GROUND_TRUTH_CACHE: dict[str, generate.GeneratedDataset] = {}
_REF_DIR: Path | None = None

_JSON_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def _ref_dir() -> Path:
    global _REF_DIR
    if _REF_DIR is None:
        _REF_DIR = Path(tempfile.mkdtemp(prefix="sales_v1_ref_"))
    return _REF_DIR


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from text that may contain code fences or prose."""
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    m = _JSON_FENCE.search(text)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    for i, ch in enumerate(text):
        if ch == "{":
            depth = 0
            for j in range(i, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(text[i : j + 1])
                            if isinstance(obj, dict):
                                return obj
                        except (json.JSONDecodeError, ValueError):
                            pass
                        break
    return None


def _get_dataset(dataset_id: str) -> generate.GeneratedDataset:
    if dataset_id not in _GROUND_TRUTH_CACHE:
        _GROUND_TRUTH_CACHE[dataset_id] = generate.get_by_id(dataset_id)
    return _GROUND_TRUTH_CACHE[dataset_id]


# -- Clean task --------------------------------------------------------------

class CleanDataset(Dataset):
    inputs = ("seed", "dataset_id", "question")
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        self._seed_ids = generate.all_seed_ids()

    def __len__(self) -> int:
        return len(self._seed_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seed, dataset_id = self._seed_ids[index]
        ds = generate.generate_one(seed, dataset_id)
        return {
            "id": ds.dataset_id,
            "seed": seed,
            "dataset_id": dataset_id,
            "question": (
                "Analyze sales data to find any promotional effects "
                "on revenue. Clean the data, aggregate by "
                "region/month/promo, identify true effects, "
                "and produce a report."
            ),
            "answer": json.dumps({
                "effect_region": ds.true_effect["region"],
                "effect_month": ds.true_effect["month"],
                "effect_pct": ds.true_effect["effect_pct"],
            }),
        }

    def reference_output(
        self, item: dict[str, Any],
    ) -> Mapping[str, Path] | None:
        ds = _get_dataset(item["id"])
        store_region = {
            s["store_id"]: s["region"] for s in ds.clean_stores
        }
        cols = [
            "order_id", "store_id", "month", "category",
            "price", "quantity", "region",
        ]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for o in ds.clean_orders:
            row = {c: o[c] for c in cols if c != "region"}
            row["region"] = store_region.get(o["store_id"], "")
            w.writerow(row)
        p = _ref_dir() / f"clean_{item['id']}.csv"
        p.write_text(buf.getvalue())
        return {"clean.csv": p}


def clean_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    """F1 of fixes: each planted error or judgment case is a fix item.

    TP = fix correctly applied (or duplicate correctly removed).
    FN = needed fix not applied.
    FP = change to a cell that was already correct, or correct row removed.
    Only decision-driven columns (price, region) and row presence (duplicates)
    are counted; auto-filled columns (category, quantity) are excluded.
    """
    ds = _get_dataset(item["id"])
    ak = ds.answer_key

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

    clean_sr = {
        s["store_id"]: s["region"] for s in ds.clean_stores
    }
    dirty_sr = {
        s["store_id"]: s["region"] for s in ds.dirty_stores
    }
    clean_by_id = {o["order_id"]: o for o in ds.clean_orders}
    dirty_by_id = {o["order_id"]: o for o in ds.dirty_orders}
    dup_ids = set(ak.get("duplicate_copy_ids", []))

    tp = fn = fp = 0

    for oid in dup_ids:
        if oid not in result_by_id:
            tp += 1
        else:
            fn += 1

    for oid, clean_row in clean_by_id.items():
        dirty_row = dirty_by_id.get(oid)
        if dirty_row is None:
            continue
        result_row = result_by_id.get(oid)

        if result_row is None:
            d_price = float(dirty_row["price"])
            c_price = float(clean_row["price"])
            d_reg = dirty_sr.get(dirty_row["store_id"], "")
            c_reg = clean_sr.get(clean_row["store_id"], "")
            if abs(d_price - c_price) > 0.02:
                fn += 1
            if d_reg != c_reg:
                fn += 1
            fp += 1
            continue

        d_price = float(dirty_row["price"])
        c_price = float(clean_row["price"])
        r_price = float(result_row.get("price", 0))
        if abs(d_price - c_price) > 0.02:
            if abs(r_price - c_price) < 0.02:
                tp += 1
            else:
                fn += 1
        else:
            if abs(r_price - c_price) > 0.02:
                fp += 1

        d_reg = dirty_sr.get(dirty_row["store_id"], "")
        c_reg = clean_sr.get(clean_row["store_id"], "")
        r_reg = result_row.get("region", "")
        if d_reg != c_reg:
            if r_reg == c_reg:
                tp += 1
            else:
                fn += 1
        else:
            if r_reg != c_reg:
                fp += 1

    extra = set(result_by_id.keys()) - set(clean_by_id.keys()) - dup_ids
    fp += len(extra)

    denom = 2 * tp + fp + fn
    score = round((2 * tp / denom) if denom > 0 else 1.0, 6)
    return Verdict(
        score=score, passed=score > 0.8,
        prediction=f"F1={score:.3f} tp={tp} fp={fp} fn={fn}",
    )


class CleanTask(Task):
    name = "sales_v1_clean"
    graded_files = ("clean.csv",)

    def __init__(self) -> None:
        super().__init__(CleanDataset(), scorer=clean_scorer)


# -- Summarize task ----------------------------------------------------------

class SummarizeDataset(Dataset):
    inputs = ("seed", "dataset_id", "question")
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        self._seed_ids = generate.all_seed_ids()

    def __len__(self) -> int:
        return len(self._seed_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seed, dataset_id = self._seed_ids[index]
        ds = generate.generate_one(seed, dataset_id)
        return {
            "id": ds.dataset_id,
            "seed": seed,
            "dataset_id": dataset_id,
            "question": (
                "Aggregate the clean sales data by region, "
                "month, and promotion status."
            ),
            "answer": json.dumps({
                "effect_region": ds.true_effect["region"],
                "effect_month": ds.true_effect["month"],
            }),
        }

    def reference_output(
        self, item: dict[str, Any],
    ) -> Mapping[str, Path] | None:
        ds = _get_dataset(item["id"])
        orders = ds.clean_orders
        stores = ds.clean_stores
        store_region = {s["store_id"]: s["region"] for s in stores}
        agg: dict[tuple[str, int], dict[str, float]] = {}
        for o in orders:
            region = store_region.get(o["store_id"], "Unknown")
            month = o["month"]
            k = (region, month)
            if k not in agg:
                agg[k] = {"total_revenue": 0.0, "order_count": 0}
            agg[k]["total_revenue"] += round(
                o["price"] * o["quantity"], 2,
            )
            agg[k]["order_count"] += 1
        cols = ["region", "month", "total_revenue", "order_count"]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for (region, month), vals in sorted(agg.items()):
            w.writerow({
                "region": region, "month": month,
                "total_revenue": vals["total_revenue"],
                "order_count": int(vals["order_count"]),
            })
        p = _ref_dir() / f"summary_{item['id']}.csv"
        p.write_text(buf.getvalue())
        return {"summary.csv": p}


def summarize_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    """Local: truth is the correct aggregation of the clean data this stage received."""
    if "clean_orders_json" in item:
        orders = json.loads(item["clean_orders_json"])
        stores = json.loads(item.get("clean_stores_json", "[]"))
    else:
        ds = _get_dataset(item["id"])
        orders = ds.clean_orders
        stores = ds.clean_stores

    store_region = {s["store_id"]: s["region"] for s in stores}

    true_agg: dict[tuple[str, int], dict[str, float]] = {}
    for o in orders:
        region = store_region.get(o["store_id"], "Unknown")
        month = o["month"]
        k = (region, month)
        if k not in true_agg:
            true_agg[k] = {"total_revenue": 0.0, "order_count": 0}
        true_agg[k]["total_revenue"] += round(
            o["price"] * o["quantity"], 2,
        )
        true_agg[k]["order_count"] += 1

    try:
        text = Path(output.files["summary.csv"]).read_text()
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False, prediction="no summary.csv",
        )

    reader = csv.DictReader(io.StringIO(text))
    result_agg: dict[tuple[str, int], dict[str, float]] = {}
    for r in reader:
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
    inputs = ("seed", "dataset_id", "question")
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        self._seed_ids = generate.all_seed_ids()

    def __len__(self) -> int:
        return len(self._seed_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seed, dataset_id = self._seed_ids[index]
        ds = generate.generate_one(seed, dataset_id)
        return {
            "id": ds.dataset_id,
            "seed": seed,
            "dataset_id": dataset_id,
            "question": (
                "From the summary data, identify which region "
                "and month had a genuine promotional effect on "
                "revenue. Report the effect size. Ignore "
                "patterns caused by data errors."
            ),
            "answer": json.dumps({
                "region": ds.true_effect["region"],
                "month": ds.true_effect["month"],
                "effect_pct": ds.true_effect["effect_pct"],
                "decoy_region": ds.decoy["region"],
                "decoy_month": ds.decoy["month"],
            }),
        }

    def setup(self, item: dict[str, Any], workspace: Path) -> None:
        ds = _get_dataset(item["id"])
        summary = generate.compute_true_summary(ds)
        (workspace / "summary.json").write_text(json.dumps(summary, indent=2))

    def reference_output(
        self, item: dict[str, Any],
    ) -> Mapping[str, Path] | None:
        if "summary_json" in item:
            summary = json.loads(item["summary_json"])
        else:
            ds = _get_dataset(item["id"])
            summary = generate.compute_true_summary(ds)
        local = generate.find_strongest_effect(summary)
        effect: dict[str, Any] = {
            "region": local["region"] if local else "",
            "month": local["month"] if local else 0,
            "effect_pct": local["effect_pct"] if local else 0.0,
            "decoy_reported": False,
        }
        p = _ref_dir() / f"effect_{item['id']}.json"
        p.write_text(json.dumps(effect, indent=2))
        return {"effect.json": p}


def find_effect_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    """Local: truth is the effect a correct analysis of the input summary finds."""
    if "summary_json" in item:
        summary = json.loads(item["summary_json"])
    else:
        ds = _get_dataset(item["id"])
        summary = generate.compute_true_summary(ds)
    local = generate.find_strongest_effect(summary)

    try:
        text = Path(output.files["effect.json"]).read_text()
    except (KeyError, Exception):
        return Verdict(
            score=0.0, passed=False,
            prediction="no effect.json",
        )

    result = _extract_json_object(text)
    if result is None:
        return Verdict(
            score=0.0, passed=False,
            prediction="no valid JSON object in effect.json",
        )

    score = 0.0
    notes: list[str] = []

    if local is not None:
        if result.get("region", "") == local["region"]:
            score += 0.3
            notes.append("region correct")
        else:
            notes.append(
                f"region wrong: {result.get('region', '')} "
                f"!= {local['region']}"
            )

        if result.get("month", 0) == local["month"]:
            score += 0.3
            notes.append("month correct")
        else:
            notes.append(
                f"month wrong: {result.get('month', 0)} "
                f"!= {local['month']}"
            )

        found_pct = result.get("effect_pct", 0.0)
        true_pct = local["effect_pct"]
        if abs(found_pct - true_pct) <= 0.05:
            score += 0.2
            notes.append("size within +/-5pp")
        else:
            notes.append(
                f"size off: {found_pct:.3f} vs {true_pct:.3f}"
            )
    else:
        notes.append("no significant effect in input summary")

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
    inputs = ("seed", "dataset_id", "question")
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        self._seed_ids = generate.all_seed_ids()

    def __len__(self) -> int:
        return len(self._seed_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seed, dataset_id = self._seed_ids[index]
        ds = generate.generate_one(seed, dataset_id)
        effect_info = generate.compute_true_effect(ds)
        return {
            "id": ds.dataset_id,
            "seed": seed,
            "dataset_id": dataset_id,
            "question": (
                "Write a brief report describing the findings "
                "from the sales analysis. Include a table of "
                "the key numbers and reference the effect.json "
                "data."
            ),
            "answer": json.dumps(effect_info),
        }

    def setup(self, item: dict[str, Any], workspace: Path) -> None:
        ds = _get_dataset(item["id"])
        effect = generate.compute_true_effect(ds)
        (workspace / "effect.json").write_text(json.dumps(effect, indent=2))

    def reference_output(
        self, item: dict[str, Any],
    ) -> Mapping[str, Path] | None:
        if "effect_json" in item:
            answer = json.loads(item["effect_json"])
        else:
            ds = _get_dataset(item["id"])
            answer = generate.compute_true_effect(ds)
        lines = [
            "# Sales Analysis Report",
            "",
            f"Region: {answer['region']}",
            f"Month: {answer['month']}",
            f"Effect: {answer['effect_pct']:.2%}",
        ]
        if answer.get("ci_lo") is not None:
            lines.append(
                f"CI: [{answer['ci_lo']:.4f}, {answer['ci_hi']:.4f}]"
            )
        pct_val = answer["effect_pct"]
        lines.append(f"Raw: {pct_val:.4f} ({round(pct_val * 100, 1)}%)")
        p = _ref_dir() / f"report_{item['id']}.md"
        p.write_text("\n".join(lines))
        return {"report.md": p}


def report_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    if "effect_json" in item:
        answer = json.loads(item["effect_json"])
    else:
        ds = _get_dataset(item["id"])
        answer = generate.compute_true_effect(ds)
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
    inputs = ("seed", "dataset_id", "question")
    answer = "answer"
    split = {"val": 0.25, "test": 0.25, "seed": 42}

    def __init__(self) -> None:
        self._seed_ids = generate.all_seed_ids()

    def __len__(self) -> int:
        return len(self._seed_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seed, dataset_id = self._seed_ids[index]
        ds = generate.generate_one(seed, dataset_id)
        return {
            "id": ds.dataset_id,
            "seed": seed,
            "dataset_id": dataset_id,
            "question": (
                "Analyze sales data to find any promotional effects "
                "on revenue. Clean the data, aggregate by "
                "region/month/promo, identify true effects, "
                "and produce a report."
            ),
            "answer": json.dumps({
                "effect_region": ds.true_effect["region"],
                "effect_month": ds.true_effect["month"],
                "effect_pct": ds.true_effect["effect_pct"],
            }),
        }

    def reference_output(
        self, item: dict[str, Any],
    ) -> Mapping[str, Path] | None:
        answer = json.loads(item["answer"])
        effect = {
            "region": answer["effect_region"],
            "month": answer["effect_month"],
            "effect_pct": answer["effect_pct"],
            "decoy_reported": False,
        }
        p = _ref_dir() / f"flat_effect_{item['id']}.json"
        p.write_text(json.dumps(effect, indent=2))
        return {"effect.json": p}


def pipeline_flat_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    answer = json.loads(item["answer"])
    score = 0.0
    notes: list[str] = []

    try:
        text = Path(output.files["effect.json"]).read_text()
        result = _extract_json_object(text) or {}
    except (KeyError, Exception):
        result = {}

    if isinstance(result, dict):
        if result.get("region") == answer["effect_region"]:
            score += 0.3
            notes.append("region")
        if result.get("month") == answer["effect_month"]:
            score += 0.3
            notes.append("month")
        found_pct = result.get("effect_pct", 0.0)
        if abs(found_pct - answer["effect_pct"]) <= 0.05:
            score += 0.2
            notes.append("pct")
        if not result.get("decoy_reported", True):
            score += 0.2
            notes.append("decoy_rejected")

    stage_scores: list[str] = []
    try:
        cv = clean_scorer(
            {"id": item["id"], "answer": "{}"},
            ScorerOutput(
                reply="", files={"clean.csv": output.files["clean.csv"]},
            ),
        )
        stage_scores.append(f"clean={cv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("clean=N/A")

    try:
        clean_csv_text = Path(output.files["clean.csv"]).read_text()
        reader = csv.DictReader(io.StringIO(clean_csv_text))
        clean_orders = []
        for r in reader:
            clean_orders.append({
                "order_id": int(r["order_id"]),
                "store_id": int(r["store_id"]),
                "month": int(r["month"]),
                "category": r["category"],
                "price": float(r["price"]),
                "quantity": int(r["quantity"]),
            })
        ds = _get_dataset(item["id"])
        sum_item = {
            "id": item["id"],
            "clean_orders_json": json.dumps(clean_orders),
            "clean_stores_json": json.dumps(ds.clean_stores),
            "answer": "{}",
        }
        sv = summarize_scorer(
            sum_item,
            ScorerOutput(
                reply="",
                files={"summary.csv": output.files["summary.csv"]},
            ),
        )
        stage_scores.append(f"summ={sv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("summ=N/A")

    try:
        summary_text = Path(output.files["summary.csv"]).read_text()
        reader2 = csv.DictReader(io.StringIO(summary_text))
        summary_rows = list(reader2)
        fe_item = {
            "id": item["id"],
            "summary_json": json.dumps(summary_rows),
            "answer": item["answer"],
        }
        fv = find_effect_scorer(
            fe_item,
            ScorerOutput(
                reply="",
                files={"effect.json": output.files["effect.json"]},
            ),
        )
        stage_scores.append(f"effect={fv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("effect=N/A")

    try:
        effect_text = Path(output.files["effect.json"]).read_text()
        rp_item = {
            "id": item["id"],
            "effect_json": effect_text,
            "answer": item["answer"],
        }
        rv = report_scorer(
            rp_item,
            ScorerOutput(
                reply="",
                files={"report.md": output.files["report.md"]},
            ),
        )
        stage_scores.append(f"report={rv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("report=N/A")

    prediction = "; ".join(notes)
    if stage_scores:
        prediction += " | " + " ".join(stage_scores)

    return Verdict(
        score=score, passed=score >= 0.7,
        prediction=prediction,
    )


class PipelineFlatTask(Task):
    name = "sales_v1_pipeline_flat"
    graded_files = ("effect.json",)

    def __init__(self) -> None:
        super().__init__(
            PipelineFlatDataset(), scorer=pipeline_flat_scorer,
        )


# -- Chain task (all stages, namespaced files) ---------------------------------

def sales_chain_scorer(
    item: dict[str, Any], output: ScorerOutput,
) -> Verdict:
    """Score the chain run: same logic as pipeline_flat_scorer with namespaced paths."""
    answer = json.loads(item["answer"])
    score = 0.0
    notes: list[str] = []

    try:
        text = Path(output.files["find_effect/effect.json"]).read_text()
        result = _extract_json_object(text) or {}
    except (KeyError, Exception):
        result = {}

    if isinstance(result, dict):
        if result.get("region") == answer["effect_region"]:
            score += 0.3
            notes.append("region")
        if result.get("month") == answer["effect_month"]:
            score += 0.3
            notes.append("month")
        found_pct = result.get("effect_pct", 0.0)
        if abs(found_pct - answer["effect_pct"]) <= 0.05:
            score += 0.2
            notes.append("pct")
        if not result.get("decoy_reported", True):
            score += 0.2
            notes.append("decoy_rejected")

    stage_scores: list[str] = []
    try:
        cv = clean_scorer(
            {"id": item["id"], "answer": "{}"},
            ScorerOutput(
                reply="", files={"clean.csv": output.files["clean/clean.csv"]},
            ),
        )
        stage_scores.append(f"clean={cv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("clean=N/A")

    try:
        clean_csv_text = Path(output.files["clean/clean.csv"]).read_text()
        reader = csv.DictReader(io.StringIO(clean_csv_text))
        clean_orders = []
        for r in reader:
            clean_orders.append({
                "order_id": int(r["order_id"]),
                "store_id": int(r["store_id"]),
                "month": int(r["month"]),
                "category": r["category"],
                "price": float(r["price"]),
                "quantity": int(r["quantity"]),
            })
        ds = _get_dataset(item["id"])
        sum_item = {
            "id": item["id"],
            "clean_orders_json": json.dumps(clean_orders),
            "clean_stores_json": json.dumps(ds.clean_stores),
            "answer": "{}",
        }
        sv = summarize_scorer(
            sum_item,
            ScorerOutput(
                reply="",
                files={"summary.csv": output.files["summarize/summary.csv"]},
            ),
        )
        stage_scores.append(f"summ={sv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("summ=N/A")

    try:
        summary_text = Path(output.files["summarize/summary.csv"]).read_text()
        reader2 = csv.DictReader(io.StringIO(summary_text))
        summary_rows = list(reader2)
        fe_item = {
            "id": item["id"],
            "summary_json": json.dumps(summary_rows),
            "answer": item["answer"],
        }
        fv = find_effect_scorer(
            fe_item,
            ScorerOutput(
                reply="",
                files={"effect.json": output.files["find_effect/effect.json"]},
            ),
        )
        stage_scores.append(f"effect={fv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("effect=N/A")

    try:
        effect_text = Path(output.files["find_effect/effect.json"]).read_text()
        rp_item = {
            "id": item["id"],
            "effect_json": effect_text,
            "answer": item["answer"],
        }
        rv = report_scorer(
            rp_item,
            ScorerOutput(
                reply="",
                files={"report.md": output.files["report/report.md"]},
            ),
        )
        stage_scores.append(f"report={rv.score:.2f}")
    except (KeyError, Exception):
        stage_scores.append("report=N/A")

    prediction = "; ".join(notes)
    if stage_scores:
        prediction += " | " + " ".join(stage_scores)

    return Verdict(
        score=score, passed=score >= 0.7,
        prediction=prediction,
    )


class SalesChainTask(Task):
    name = "sales_v1_chain"
    graded_files = (
        "clean/clean.csv",
        "summarize/summary.csv",
        "find_effect/effect.json",
        "report/report.md",
    )

    def __init__(self) -> None:
        super().__init__(
            PipelineFlatDataset(), scorer=sales_chain_scorer,
        )

    def verify(
        self, instance, workspace: Path,
        *, part=None, seed=None,
    ):
        from refactory_dsh.task import TaskInstance, VerifyResult

        item = {"id": instance.id, **instance.metadata}
        if instance.path:
            item["path"] = instance.path
        reply_text = ""
        answer_file = workspace / self.graded_files[0]
        if answer_file.exists():
            reply_text = answer_file.read_text()
        files: dict[str, Path] = {}
        for entry in sorted(workspace.rglob("*")):
            if entry.is_file() and not entry.name.startswith("."):
                rel = str(entry.relative_to(workspace))
                files[rel] = entry
        output = ScorerOutput(reply=reply_text, files=files)
        result = sales_chain_scorer(item, output)
        return VerifyResult(
            passed=result.passed, score=result.score,
            prediction=result.prediction,
        )
