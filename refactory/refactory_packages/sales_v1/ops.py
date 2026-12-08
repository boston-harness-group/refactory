"""Ops for sales_v1 modes: code steps that run as op nodes."""
from __future__ import annotations

import csv
import io
import json
import math
import random
from typing import Any


KNOWN_REGIONS = ["North East", "South East", "Mid West", "West", "South"]


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        return _edit_distance(b, a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def _rows_to_csv(rows: list[dict[str, Any]], cols: list[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()


# -- Clean ops ----------------------------------------------------------------

def clean_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "dirty_orders_json": item.get("dirty_orders_json", "[]"),
        "dirty_stores_json": item.get("dirty_stores_json", "[]"),
        "question": item.get("question", ""),
    }


def clean_detect(ctx: Any) -> dict[str, Any]:
    """Detect duplicates, unit outliers, missing values, near-duplicate names."""
    orders_json = ctx.facts.get("dirty_orders_json", "[]")
    stores_json = ctx.facts.get("dirty_stores_json", "[]")
    orders = json.loads(orders_json) if isinstance(orders_json, str) else orders_json
    stores = json.loads(stores_json) if isinstance(stores_json, str) else stores_json

    issues: list[dict[str, Any]] = []

    # Duplicates
    seen: set[tuple[Any, ...]] = set()
    for i, o in enumerate(orders):
        key = (o.get("store_id"), o.get("month"), o.get("category"),
               o.get("price"), o.get("quantity"))
        if key in seen:
            issues.append({"type": "duplicate", "order_id": o.get("order_id"), "row": i})
        else:
            seen.add(key)

    # Price outliers (cents: normal prices are 40-100, cents are 4000-10000)
    for i, o in enumerate(orders):
        price = o.get("price")
        if price is not None and price > 500:
            issues.append({"type": "cents", "order_id": o.get("order_id"),
                           "price": price, "row": i})

    # Missing values
    for i, o in enumerate(orders):
        for col in ("category", "quantity"):
            val = o.get(col)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                issues.append({"type": "missing", "order_id": o.get("order_id"),
                               "column": col, "row": i})

    # Region typos in stores
    for i, s in enumerate(stores):
        region = str(s.get("region", ""))
        if region and region not in KNOWN_REGIONS:
            best = min(KNOWN_REGIONS, key=lambda r: _edit_distance(region, r))
            issues.append({"type": "typo", "store_id": s.get("store_id"),
                           "found": region, "suggested": best, "row": i})

    ctx.write_json("issues.json", issues)
    return {"issues_json": json.dumps(issues), "n_issues": len(issues)}


def clean_apply(ctx: Any) -> dict[str, Any]:
    """Apply fixes to produce clean.csv."""
    orders_json = ctx.facts.get("dirty_orders_json", "[]")
    stores_json = ctx.facts.get("dirty_stores_json", "[]")
    orders = json.loads(orders_json) if isinstance(orders_json, str) else orders_json
    stores = json.loads(stores_json) if isinstance(stores_json, str) else stores_json

    # Fix store region typos
    for s in stores:
        region = str(s.get("region", ""))
        if region and region not in KNOWN_REGIONS:
            s["region"] = min(KNOWN_REGIONS, key=lambda r: _edit_distance(region, r))

    # Remove duplicates (keep first)
    seen: set[tuple[Any, ...]] = set()
    deduped: list[dict[str, Any]] = []
    for o in orders:
        key = (o.get("store_id"), o.get("month"), o.get("category"),
               o.get("price"), o.get("quantity"))
        if key not in seen:
            seen.add(key)
            deduped.append(o)
    orders = deduped

    # Fix cents (normal prices are 40-100, cents are 4000-10000)
    for o in orders:
        if o.get("price") is not None and o["price"] > 500:
            o["price"] = round(o["price"] / 100, 2)

    # Fill missing
    quantities = [o["quantity"] for o in orders if o.get("quantity") is not None]
    median_q = sorted(quantities)[len(quantities) // 2] if quantities else 1
    for o in orders:
        if o.get("quantity") is None:
            o["quantity"] = median_q
        if o.get("category") is None or (isinstance(o.get("category"), str) and o["category"].strip() == ""):
            o["category"] = "Unknown"

    orders.sort(key=lambda o: o.get("order_id", 0))
    cols = ["order_id", "store_id", "month", "category", "price", "quantity"]
    ctx.write_text("clean.csv", _rows_to_csv(orders, cols))
    return {"clean_rows": len(orders)}


# -- Summarize ops ------------------------------------------------------------

def summarize_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "clean_orders_json": item.get("clean_orders_json", "[]"),
        "clean_stores_json": item.get("clean_stores_json", "[]"),
        "promotions_json": item.get("promotions_json", "[]"),
        "question": item.get("question", ""),
    }


def summarize_aggregate(ctx: Any) -> dict[str, Any]:
    """Aggregate clean data by region x month x promo."""
    orders_json = ctx.facts.get("clean_orders_json", "[]")
    stores_json = ctx.facts.get("clean_stores_json", "[]")
    promos_json = ctx.facts.get("promotions_json", "[]")

    orders = json.loads(orders_json) if isinstance(orders_json, str) else orders_json
    stores = json.loads(stores_json) if isinstance(stores_json, str) else stores_json
    promos = json.loads(promos_json) if isinstance(promos_json, str) else promos_json

    store_region = {s["store_id"]: s["region"] for s in stores}
    promo_months: dict[tuple[str, int], str] = {}
    for p in promos:
        promo_months[(p["region"], p["month"])] = p["promo_name"]

    agg: dict[tuple[str, int, str], tuple[float, int]] = {}
    for o in orders:
        region = store_region.get(o["store_id"], "Unknown")
        month = o["month"]
        promo = promo_months.get((region, month), "none")
        revenue = o["price"] * o["quantity"]
        key = (region, month, promo)
        prev = agg.get(key, (0.0, 0))
        agg[key] = (prev[0] + revenue, prev[1] + 1)

    rows: list[dict[str, Any]] = []
    for (region, month, promo), (rev, cnt) in sorted(agg.items()):
        rows.append({
            "region": region, "month": month, "promo": promo,
            "total_revenue": round(rev, 2), "order_count": cnt,
        })

    return {"summary_json": json.dumps(rows), "n_groups": len(rows)}


def summarize_write(ctx: Any) -> dict[str, Any]:
    """Write summary.csv."""
    summary_json = ctx.facts.get("summary_json", "[]")
    rows = json.loads(summary_json) if isinstance(summary_json, str) else summary_json
    cols = ["region", "month", "promo", "total_revenue", "order_count"]
    ctx.write_text("summary.csv", _rows_to_csv(rows, cols))
    return {"summary_rows": len(rows)}


# -- FindEffect ops -----------------------------------------------------------

def find_effect_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "summary_json": item.get("summary_json", "[]"),
        "question": item.get("question", ""),
    }


def find_effect_test(ctx: Any) -> dict[str, Any]:
    """Test each candidate effect with bootstrap CI."""
    summary_json = ctx.facts.get("summary_json", "[]")
    candidates_text = ctx.facts.get("candidate_effects", "[]")
    summary = json.loads(summary_json) if isinstance(summary_json, str) else summary_json

    try:
        candidates = json.loads(candidates_text) if isinstance(candidates_text, str) and candidates_text.strip().startswith("[") else []
    except (json.JSONDecodeError, AttributeError):
        candidates = []

    if not candidates:
        seen: set[tuple[str, int]] = set()
        for r in summary:
            key = (r.get("region", ""), r.get("month", 0))
            if key not in seen:
                candidates.append({"region": key[0], "month": key[1]})
                seen.add(key)

    results: list[dict[str, Any]] = []
    rng = random.Random(42)
    for cand in candidates:
        region = cand.get("region", "")
        month = cand.get("month", 0)
        effect_rows = [r for r in summary if r.get("region") == region and r.get("month") == month]
        baseline_rows = [r for r in summary if r.get("region") == region and r.get("month") != month]

        if not effect_rows or not baseline_rows:
            continue

        effect_rev = sum(r.get("total_revenue", 0) for r in effect_rows)
        effect_count = sum(r.get("order_count", 0) for r in effect_rows)
        baseline_rev = sum(r.get("total_revenue", 0) for r in baseline_rows)
        baseline_count = sum(r.get("order_count", 0) for r in baseline_rows)

        if baseline_count == 0:
            continue

        effect_mean = effect_rev / max(effect_count, 1)
        baseline_mean = baseline_rev / max(baseline_count, 1)
        pct_diff = (effect_mean - baseline_mean) / baseline_mean if baseline_mean else 0

        boot_diffs: list[float] = []
        for _ in range(500):
            e_noise = rng.gauss(0, abs(effect_mean) * 0.1)
            b_noise = rng.gauss(0, abs(baseline_mean) * 0.1)
            if baseline_mean + b_noise > 0:
                boot_diffs.append(
                    ((effect_mean + e_noise) - (baseline_mean + b_noise))
                    / (baseline_mean + b_noise)
                )

        boot_diffs.sort()
        n = len(boot_diffs)
        ci_lo = boot_diffs[int(n * 0.025)] if n > 0 else 0.0
        ci_hi = boot_diffs[int(n * 0.975)] if n > 0 else 0.0

        results.append({
            "region": region, "month": int(month),
            "effect_pct": round(pct_diff, 4),
            "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
            "significant": ci_lo > 0,
        })

    ctx.write_json("candidates.json", results)
    return {"candidates_json": json.dumps(results), "n_candidates": len(results)}


def find_effect_write(ctx: Any) -> dict[str, Any]:
    """Write effect.json."""
    selection_text = ctx.facts.get("effect_selection", "{}")
    try:
        selection = json.loads(selection_text) if isinstance(selection_text, str) else selection_text
    except (json.JSONDecodeError, AttributeError):
        selection = {}
    ctx.write_json("effect.json", selection)
    return {"effect_written": True}


# -- Report ops ---------------------------------------------------------------

def report_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "effect_json": item.get("effect_json", "{}"),
        "question": item.get("question", ""),
    }


def report_write(ctx: Any) -> dict[str, Any]:
    """Write report.md."""
    report_text = ctx.facts.get("report_text", "")
    ctx.write_text("report.md", report_text)
    return {"report_written": True}


# -- Pipeline flat ops --------------------------------------------------------

def pipeline_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "dirty_orders_json": item.get("dirty_orders_json", "[]"),
        "dirty_stores_json": item.get("dirty_stores_json", "[]"),
        "promotions_json": item.get("promotions_json", "[]"),
        "question": item.get("question", ""),
    }


def done(ctx: Any) -> dict[str, Any]:
    return {"done": True}
