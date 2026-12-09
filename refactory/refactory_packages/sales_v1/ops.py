"""Ops for sales_v1 modes: code steps that run as op nodes.

Design principle: code DETECTS candidates and computes statistics;
the model's structured JSON output DECIDES what gets applied.
A wrong or empty model decision degrades the score measurably.
"""
from __future__ import annotations

import csv
import io
import json
import random
import re
from typing import Any

from . import generate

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

_JSON_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def _extract_json_array(text: str) -> list[Any]:
    """Extract a JSON array from text that may contain prose or code fences."""
    text = text.strip()
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return arr
    except (json.JSONDecodeError, ValueError):
        pass
    m = _JSON_FENCE.search(text)
    if m:
        try:
            arr = json.loads(m.group(1).strip())
            if isinstance(arr, list):
                return arr
        except (json.JSONDecodeError, ValueError):
            pass
    for i, ch in enumerate(text):
        if ch == "[":
            depth = 0
            for j in range(i, len(text)):
                if text[j] == "[":
                    depth += 1
                elif text[j] == "]":
                    depth -= 1
                    if depth == 0:
                        try:
                            arr = json.loads(text[i : j + 1])
                            if isinstance(arr, list):
                                return arr
                        except (json.JSONDecodeError, ValueError):
                            pass
                        break
    raise ValueError(
        f"No JSON array found in model response ({len(text)} chars)",
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from text that may contain prose or code fences."""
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
    raise ValueError(
        f"No JSON object found in model response ({len(text)} chars)",
    )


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


def _compact_issues(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact full issues into a small summary for the model prompt."""
    exact_dups = [
        i for i in issues
        if i["type"] == "potential_duplicate" and i.get("same_timestamp")
    ]
    diff_ts = [
        i for i in issues
        if i["type"] == "potential_duplicate" and not i.get("same_timestamp")
    ]
    high_prices = [i for i in issues if i["type"] == "high_price"]
    region_issues = [
        i for i in issues
        if i["type"] in ("region_issue", "region_city_mismatch")
    ]
    missing = [i for i in issues if i["type"] == "missing"]

    out: list[dict[str, Any]] = []
    if exact_dups:
        out.append({
            "type": "exact_duplicates",
            "count": len(exact_dups),
            "order_ids": [i["order_id"] for i in exact_dups],
            "note": "Same timestamp and price — remove these duplicate rows",
        })
    for d in diff_ts:
        out.append({
            "type": "potential_duplicate",
            "order_id": d["order_id"],
            "first_order_id": d["first_order_id"],
            "timestamp_this": d["timestamp_this"],
            "timestamp_first": d["timestamp_first"],
        })
    for h in high_prices:
        out.append({
            "type": "high_price",
            "order_id": h["order_id"],
            "price": h["price"],
            "category": h.get("category", ""),
        })
    for r in region_issues:
        out.append(r)
    if missing:
        out.append({
            "type": "missing_values",
            "count": len(missing),
            "note": "Missing category/quantity — auto-filled by code",
        })
    return out


# -- Clean ops ---------------------------------------------------------------

def _generate_item(ctx: Any) -> generate.GeneratedDataset:
    """Load seed + dataset_id from current_item.json and generate the dataset."""
    item = ctx.read_json("current_item.json", {}) or {}
    seed = item.get("seed", 1000)
    dataset_id = item.get("dataset_id", item.get("id", "unknown"))
    return generate.generate_one(seed, dataset_id)


def clean_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    ds = _generate_item(ctx)
    ctx.write_json("dirty_orders.json", ds.dirty_orders)
    ctx.write_json("dirty_stores.json", ds.dirty_stores)
    return {
        "n_orders": len(ds.dirty_orders),
        "n_stores": len(ds.dirty_stores),
        "question": item.get("question", ""),
    }


def clean_detect(ctx: Any) -> dict[str, Any]:
    """Detect issues and flag ambiguous cases for the model."""
    orders = ctx.read_json("dirty_orders.json", [])
    stores = ctx.read_json("dirty_stores.json", [])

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
    compact = _compact_issues(issues)
    return {
        "issues_json": json.dumps(compact),
        "n_issues": len(issues),
    }


def clean_apply(ctx: Any) -> dict[str, Any]:
    """Apply fixes based on model decisions.

    Accepts grouped decisions (order_ids list) and single-order decisions.
    """
    orders = ctx.read_json("dirty_orders.json", [])
    stores = ctx.read_json("dirty_stores.json", [])
    issues = ctx.read_json("issues.json", [])
    decisions_text = ctx.facts.get("fix_decisions", "[]")

    decisions = _extract_json_array(decisions_text)

    remove_ids: set[int] = set()
    price_fixes: dict[int, str] = {}
    store_fixes: dict[int, str] = {}
    n_applied = 0

    for d in decisions:
        if not isinstance(d, dict):
            continue
        action = d.get("action", "")
        oids = d.get("order_ids")
        oid = d.get("order_id")
        sid = d.get("store_id")
        region = d.get("correct_region", "")

        if oids and isinstance(oids, list):
            for raw_id in oids:
                int_id = int(raw_id)
                if action == "remove":
                    remove_ids.add(int_id)
                    n_applied += 1
                elif action == "divide_by_100":
                    price_fixes[int_id] = "divide"
                    n_applied += 1
                elif action == "keep":
                    n_applied += 1
        elif oid is not None:
            int_id = int(oid)
            if action == "remove":
                remove_ids.add(int_id)
                n_applied += 1
            elif action == "divide_by_100":
                price_fixes[int_id] = "divide"
                n_applied += 1
            elif action == "keep":
                n_applied += 1

        if sid is not None and region and region in KNOWN_REGIONS:
            store_fixes[int(sid)] = region
            n_applied += 1

    if n_applied == 0 and issues:
        raise RuntimeError(
            f"model returned {len(decisions)} decision(s) but none matched the "
            f"expected schema — zero applicable actions while {len(issues)} "
            f"issues exist"
        )

    for s in stores:
        fixed = store_fixes.get(s.get("store_id"))
        if fixed:
            s["region"] = fixed

    cleaned: list[dict[str, Any]] = []
    for o in orders:
        oid = o.get("order_id", 0)
        if oid in remove_ids:
            continue
        row = dict(o)
        if oid in price_fixes:
            if price_fixes[oid] == "divide":
                row["price"] = round(row["price"] / 100, 2)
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
    ctx.write_json("clean_orders.json", orders_out)
    ctx.write_json("clean_stores.json", stores)
    return {"clean_rows": len(cleaned)}


# -- Summarize ops -----------------------------------------------------------

def summarize_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    ds = _generate_item(ctx)
    ctx.write_json("clean_orders.json", ds.clean_orders)
    ctx.write_json("clean_stores.json", ds.clean_stores)
    ctx.write_json("promotions.json", ds.promotions)
    return {"question": item.get("question", "")}


def summarize_aggregate(ctx: Any) -> dict[str, Any]:
    """Aggregate by dimensions the model chose."""
    orders = ctx.read_json("clean_orders.json", [])
    stores = ctx.read_json("clean_stores.json", [])
    promos = ctx.read_json("promotions.json", [])
    choice_text = ctx.facts.get("breakdown_choice", "{}")

    choice = _extract_json_object(choice_text)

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

    ctx.write_json("summary.json", rows)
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
    summary = ctx.read_json("summary.json", None)
    if not summary:
        raise RuntimeError(
            "summary.json is missing or empty — in the chain this file "
            "comes from the upstream summarize component via a file wire; "
            "in standalone mode the task writes it during item setup"
        )
    return {
        "summary_json": json.dumps(summary),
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

    candidates = _extract_json_array(candidates_text)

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

    selection = _extract_json_object(selection_text)
    ctx.write_json("effect.json", selection)
    return {
        "effect_written": True,
        "effect_json": json.dumps(selection),
    }


# -- Report ops --------------------------------------------------------------

def report_prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    effect = ctx.read_json("effect.json", None)
    if not effect:
        raise RuntimeError(
            "effect.json is missing or empty — in the chain this file "
            "comes from the upstream find_effect component via a file wire; "
            "in standalone mode the task writes it during item setup"
        )
    return {
        "effect_json": json.dumps(effect),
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
    ds = _generate_item(ctx)
    ctx.write_json("dirty_orders.json", ds.dirty_orders)
    ctx.write_json("dirty_stores.json", ds.dirty_stores)
    ctx.write_json("promotions.json", ds.promotions)
    return {
        "n_orders": len(ds.dirty_orders),
        "n_stores": len(ds.dirty_stores),
        "question": item.get("question", ""),
    }


def done(ctx: Any) -> dict[str, Any]:
    return {"done": True}
