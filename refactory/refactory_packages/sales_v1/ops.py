"""Ops for sales_v1 modes: code steps that run as op nodes.

Design principle: code DETECTS candidates and computes statistics;
the model's structured JSON output DECIDES what gets applied.
A wrong or empty model decision degrades the score measurably.
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
from typing import Any


KNOWN_REGIONS = ["North East", "South East", "Mid West", "West", "South"]

REGION_CITIES: dict[str, list[str]] = {
    "North East": ["Boston", "New York", "Philadelphia"],
    "South East": ["Atlanta", "Miami", "Charlotte"],
    "Mid West": ["Chicago", "Detroit", "Minneapolis"],
    "West": ["Denver", "Phoenix", "Seattle"],
    "South": ["Dallas", "Houston", "Nashville"],
}

CITY_TO_REGION = {
    c: r for r, cs in REGION_CITIES.items() for c in cs
}


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        return _edit_distance(b, a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(
                min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)),
            )
        prev = curr
    return prev[-1]


def _rows_to_csv(
    rows: list[dict[str, Any]], cols: list[str],
) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=cols, extrasaction="ignore",
    )
    writer.writeheader()
    for r in rows:
        writer.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()


# -- Clean ops ---------------------------------------------------------------

def clean_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "dirty_orders_json": item.get("dirty_orders_json", "[]"),
        "dirty_stores_json": item.get("dirty_stores_json", "[]"),
        "question": item.get("question", ""),
    }


def clean_detect(ctx: Any) -> dict[str, Any]:
    """Detect issues and flag ambiguous cases for the model."""
    orders_json = ctx.facts.get("dirty_orders_json", "[]")
    stores_json = ctx.facts.get("dirty_stores_json", "[]")
    orders = (
        json.loads(orders_json)
        if isinstance(orders_json, str) else orders_json
    )
    stores = (
        json.loads(stores_json)
        if isinstance(stores_json, str) else stores_json
    )

    issues: list[dict[str, Any]] = []

    # Potential duplicates: same store/month/category/price/quantity
    seen: dict[tuple[Any, ...], int] = {}
    for i, o in enumerate(orders):
        key = (
            o.get("store_id"), o.get("month"),
            o.get("category"), o.get("price"), o.get("quantity"),
        )
        if key in seen:
            first = seen[key]
            ts_first = orders[first].get("timestamp", "")
            ts_this = o.get("timestamp", "")
            issues.append({
                "type": "potential_duplicate",
                "order_id": o.get("order_id"),
                "first_order_id": orders[first].get("order_id"),
                "row": i,
                "first_row": first,
                "timestamp_first": ts_first,
                "timestamp_this": ts_this,
                "same_timestamp": ts_first == ts_this,
                "price_exact_match": True,
            })
        else:
            seen[key] = i

    # Near-duplicates: same store/month/category, tiny price diff
    seen2: dict[tuple[Any, ...], list[int]] = {}
    for i, o in enumerate(orders):
        key2 = (
            o.get("store_id"), o.get("month"), o.get("category"),
        )
        if key2 not in seen2:
            seen2[key2] = []
        for prev_i in seen2[key2]:
            prev = orders[prev_i]
            p1 = prev.get("price", 0)
            p2 = o.get("price", 0)
            if p1 and p2 and abs(p1 - p2) / max(p1, p2) < 0.06:
                ts_p = prev.get("timestamp", "")
                ts_o = o.get("timestamp", "")
                if ts_p != ts_o:
                    issues.append({
                        "type": "near_duplicate",
                        "order_id": o.get("order_id"),
                        "similar_order_id": prev.get("order_id"),
                        "row": i,
                        "similar_row": prev_i,
                        "price_this": p2,
                        "price_similar": p1,
                        "timestamp_this": ts_o,
                        "timestamp_similar": ts_p,
                    })
                    break
        seen2[key2].append(i)

    # High prices: could be cents-for-dollars or premium items
    for i, o in enumerate(orders):
        price = o.get("price")
        if price is not None and price > 120:
            issues.append({
                "type": "high_price",
                "order_id": o.get("order_id"),
                "price": price,
                "category": o.get("category", ""),
                "row": i,
            })

    # Missing values
    for i, o in enumerate(orders):
        for col in ("category", "quantity"):
            val = o.get(col)
            if val is None or (
                isinstance(val, str) and val.strip() == ""
            ):
                issues.append({
                    "type": "missing",
                    "order_id": o.get("order_id"),
                    "column": col,
                    "row": i,
                })

    # Store region issues: unrecognized regions with city evidence
    for i, s in enumerate(stores):
        region = str(s.get("region", ""))
        city = s.get("city", "")
        if region and region not in KNOWN_REGIONS:
            dists = [
                (r, _edit_distance(region, r)) for r in KNOWN_REGIONS
            ]
            dists.sort(key=lambda x: x[1])
            issues.append({
                "type": "region_issue",
                "store_id": s.get("store_id"),
                "found_region": region,
                "city": city,
                "closest_regions": [
                    {"region": d[0], "distance": d[1]}
                    for d in dists[:3]
                ],
                "store_row": i,
            })
        elif region in KNOWN_REGIONS and city:
            expected_region = CITY_TO_REGION.get(city, "")
            if expected_region and expected_region != region:
                issues.append({
                    "type": "region_city_mismatch",
                    "store_id": s.get("store_id"),
                    "region": region,
                    "city": city,
                    "expected_region": expected_region,
                    "store_row": i,
                })

    ctx.write_json("issues.json", issues)
    return {
        "issues_json": json.dumps(issues),
        "n_issues": len(issues),
    }


def clean_apply(ctx: Any) -> dict[str, Any]:
    """Apply fixes based on model decisions."""
    orders_json = ctx.facts["dirty_orders_json"]
    stores_json = ctx.facts["dirty_stores_json"]
    decisions_text = ctx.facts.get("fix_decisions", "[]")
    orders = (
        json.loads(orders_json)
        if isinstance(orders_json, str) else orders_json
    )
    stores = (
        json.loads(stores_json)
        if isinstance(stores_json, str) else stores_json
    )

    try:
        decisions = (
            json.loads(decisions_text)
            if isinstance(decisions_text, str) else decisions_text
        )
    except (json.JSONDecodeError, TypeError):
        decisions = []

    if not isinstance(decisions, list):
        decisions = []

    # Index decisions by order_id and store_row
    order_decisions: dict[int, dict[str, Any]] = {}
    store_decisions: dict[int, dict[str, Any]] = {}
    for d in decisions:
        if not isinstance(d, dict):
            continue
        oid = d.get("order_id")
        if oid is not None:
            order_decisions[int(oid)] = d
        srow = d.get("store_row")
        if srow is not None:
            store_decisions[int(srow)] = d

    # Apply store region fixes from model
    for i, s in enumerate(stores):
        if i in store_decisions:
            dec = store_decisions[i]
            new_region = dec.get("correct_region", "")
            if new_region in KNOWN_REGIONS:
                s["region"] = new_region

    # Build remove set from model decisions
    remove_ids: set[int] = set()
    for oid, dec in order_decisions.items():
        action = dec.get("action", "")
        if action == "remove":
            remove_ids.add(oid)

    # Build price-fix map from model decisions
    price_fixes: dict[int, str] = {}
    for oid, dec in order_decisions.items():
        action = dec.get("action", "")
        if action == "divide_by_100":
            price_fixes[oid] = "divide"
        elif action == "keep_price":
            price_fixes[oid] = "keep"

    # Apply
    cleaned: list[dict[str, Any]] = []
    for o in orders:
        oid = o.get("order_id", 0)
        if oid in remove_ids:
            continue
        row = dict(o)
        if oid in price_fixes:
            if price_fixes[oid] == "divide":
                row["price"] = round(row["price"] / 100, 2)
        # Fill missing
        if row.get("quantity") is None:
            row["quantity"] = 1
        cat = row.get("category")
        if cat is None or (isinstance(cat, str) and not cat.strip()):
            row["category"] = "Unknown"
        cleaned.append(row)

    store_region = {s["store_id"]: s["region"] for s in stores}
    for row in cleaned:
        row["region"] = store_region.get(row.get("store_id"), "Unknown")

    cleaned.sort(key=lambda o: o.get("order_id", 0))
    cols = [
        "order_id", "store_id", "region", "month",
        "category", "price", "quantity",
    ]
    ctx.write_text("clean.csv", _rows_to_csv(cleaned, cols))

    orders_out = [
        {k: v for k, v in o.items() if k != "region"} for o in cleaned
    ]
    return {
        "clean_rows": len(cleaned),
        "clean_orders_json": json.dumps(orders_out),
        "clean_stores_json": json.dumps(stores),
    }


# -- Summarize ops -----------------------------------------------------------

def summarize_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "clean_orders_json": item.get("clean_orders_json", "[]"),
        "clean_stores_json": item.get("clean_stores_json", "[]"),
        "promotions_json": item.get("promotions_json", "[]"),
        "question": item.get("question", ""),
    }


def summarize_aggregate(ctx: Any) -> dict[str, Any]:
    """Aggregate by dimensions the model chose."""
    orders_json = ctx.facts["clean_orders_json"]
    stores_json = ctx.facts["clean_stores_json"]
    promos_json = ctx.facts["promotions_json"]
    choice_text = ctx.facts.get("breakdown_choice", "{}")

    orders = (
        json.loads(orders_json)
        if isinstance(orders_json, str) else orders_json
    )
    stores = (
        json.loads(stores_json)
        if isinstance(stores_json, str) else stores_json
    )
    promos = (
        json.loads(promos_json)
        if isinstance(promos_json, str) else promos_json
    )

    try:
        choice = (
            json.loads(choice_text)
            if isinstance(choice_text, str) else choice_text
        )
    except (json.JSONDecodeError, TypeError):
        choice = {}
    if not isinstance(choice, dict):
        choice = {}

    breakdowns = choice.get("breakdowns", [])
    if not isinstance(breakdowns, list):
        breakdowns = []

    use_region = any("region" in b for b in breakdowns)
    use_month = any("month" in b for b in breakdowns)
    use_promo = any("promo" in b for b in breakdowns)

    store_region = {s["store_id"]: s["region"] for s in stores}
    promo_months: dict[tuple[str, int], str] = {}
    for p in promos:
        promo_months[(p["region"], p["month"])] = p["promo_name"]

    agg: dict[tuple[Any, ...], tuple[float, int]] = {}
    for o in orders:
        region = store_region.get(o["store_id"], "Unknown")
        month = o["month"]
        promo = promo_months.get((region, month), "none")

        key_parts: list[Any] = []
        if use_region:
            key_parts.append(("region", region))
        if use_month:
            key_parts.append(("month", month))
        if use_promo:
            key_parts.append(("promo", promo))
        if not key_parts:
            key_parts = [("all", "all")]
        key = tuple(key_parts)

        revenue = o["price"] * o["quantity"]
        prev = agg.get(key, (0.0, 0))
        agg[key] = (prev[0] + revenue, prev[1] + 1)

    rows: list[dict[str, Any]] = []
    for key_tuple, (rev, cnt) in sorted(agg.items()):
        row: dict[str, Any] = {
            "total_revenue": round(rev, 2),
            "order_count": cnt,
        }
        for name, val in key_tuple:
            row[name] = val
        rows.append(row)

    return {"summary_json": json.dumps(rows), "n_groups": len(rows)}


def summarize_write(ctx: Any) -> dict[str, Any]:
    """Write summary.csv."""
    summary_json = ctx.facts["summary_json"]
    rows = (
        json.loads(summary_json)
        if isinstance(summary_json, str) else summary_json
    )
    if rows:
        cols = list(rows[0].keys())
    else:
        cols = [
            "region", "month", "promo",
            "total_revenue", "order_count",
        ]
    ctx.write_text("summary.csv", _rows_to_csv(rows, cols))
    return {"summary_rows": len(rows)}


# -- FindEffect ops ----------------------------------------------------------

def find_effect_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "summary_json": item.get("summary_json", "[]"),
        "question": item.get("question", ""),
    }


def find_effect_test(ctx: Any) -> dict[str, Any]:
    """Test candidate effects proposed by the model."""
    summary_json = ctx.facts["summary_json"]
    candidates_text = ctx.facts.get("candidate_effects", "[]")
    summary = (
        json.loads(summary_json)
        if isinstance(summary_json, str) else summary_json
    )

    try:
        candidates = (
            json.loads(candidates_text)
            if isinstance(candidates_text, str)
            and candidates_text.strip().startswith("[")
            else []
        )
    except (json.JSONDecodeError, AttributeError):
        candidates = []

    if not isinstance(candidates, list):
        candidates = []

    results: list[dict[str, Any]] = []
    rng = random.Random(42)
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        region = cand.get("region", "")
        month = cand.get("month", 0)
        eff_rows = [
            r for r in summary
            if r.get("region") == region and r.get("month") == month
        ]
        base_rows = [
            r for r in summary
            if r.get("region") == region and r.get("month") != month
        ]
        if not eff_rows or not base_rows:
            continue

        er = sum(r.get("total_revenue", 0) for r in eff_rows)
        ec = sum(r.get("order_count", 0) for r in eff_rows)
        br = sum(r.get("total_revenue", 0) for r in base_rows)
        bc = sum(r.get("order_count", 0) for r in base_rows)
        if bc == 0:
            continue

        em = er / max(ec, 1)
        bm = br / max(bc, 1)
        pct = (em - bm) / bm if bm else 0

        boot: list[float] = []
        for _ in range(500):
            en = rng.gauss(0, abs(em) * 0.1)
            bn = rng.gauss(0, abs(bm) * 0.1)
            if bm + bn > 0:
                boot.append(((em + en) - (bm + bn)) / (bm + bn))
        boot.sort()
        n = len(boot)
        ci_lo = boot[int(n * 0.025)] if n > 0 else 0.0
        ci_hi = boot[int(n * 0.975)] if n > 0 else 0.0

        results.append({
            "region": region,
            "month": int(month),
            "effect_pct": round(pct, 4),
            "ci_lo": round(ci_lo, 4),
            "ci_hi": round(ci_hi, 4),
            "significant": ci_lo > 0,
        })

    ctx.write_json("candidates.json", results)
    return {
        "candidates_json": json.dumps(results),
        "n_candidates": len(results),
    }


def find_effect_write(ctx: Any) -> dict[str, Any]:
    """Write effect.json from model's selection."""
    selection_text = ctx.facts.get("effect_selection", "{}")
    try:
        selection = (
            json.loads(selection_text)
            if isinstance(selection_text, str) else selection_text
        )
    except (json.JSONDecodeError, AttributeError):
        selection = {}
    if not isinstance(selection, dict):
        selection = {}
    ctx.write_json("effect.json", selection)
    return {
        "effect_written": True,
        "effect_json": json.dumps(selection),
    }


# -- Report ops --------------------------------------------------------------

def report_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {
        "effect_json": item.get("effect_json", "{}"),
        "question": item.get("question", ""),
    }


def report_write(ctx: Any) -> dict[str, Any]:
    """Write report.md from model's text."""
    report_text = ctx.facts.get("report_text", "")
    ctx.write_text("report.md", report_text)
    return {"report_written": True}


# -- Pipeline flat ops -------------------------------------------------------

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
