"""Seeded generator for simulated retail datasets.

Each dataset has three tables (orders, stores, promotions) with planted data
errors, one true effect and one decoy.  Every dataset is fully determined by
its seed, so nothing large is committed.  Uses only the standard library.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

REGIONS = ["North East", "South East", "Mid West", "West", "South"]
MONTHS = list(range(1, 13))
CATEGORIES = ["Electronics", "Clothing", "Food", "Home", "Sports"]

REGION_TYPOS: dict[str, str] = {
    "North East": "Nrth East",
    "South East": "S East",
    "Mid West": "MidWest",
    "West": "Wset",
    "South": "Suth",
}

ERROR_TYPES = ["duplicate", "cents", "missing", "typo", "wrong_region"]


@dataclass
class DatasetSpec:
    seed: int
    n_orders: int
    effect_region: str
    effect_month: int
    effect_pct: float
    decoy_region: str
    decoy_month: int
    typo_region: str
    wrong_region_store: int
    wrong_region_from: str
    wrong_region_to: str
    n_duplicates: int
    n_cents: int
    n_missing: int


def _make_spec(seed: int) -> DatasetSpec:
    rng = random.Random(seed)
    n_orders = rng.randint(1500, 3000)
    effect_region = rng.choice(REGIONS)
    effect_month = rng.randint(3, 10)
    effect_pct = round(rng.uniform(0.35, 0.60), 3)

    remaining = [r for r in REGIONS if r != effect_region]
    decoy_region = rng.choice(remaining)
    decoy_month = rng.randint(3, 10)

    typo_region = rng.choice(REGIONS)
    wrong_region_store = rng.randint(1, 20)
    wrong_from = effect_region
    wrong_to_choices = [r for r in REGIONS if r != wrong_from]
    wrong_to = rng.choice(wrong_to_choices)

    return DatasetSpec(
        seed=seed,
        n_orders=n_orders,
        effect_region=effect_region,
        effect_month=effect_month,
        effect_pct=effect_pct,
        decoy_region=decoy_region,
        decoy_month=decoy_month,
        typo_region=typo_region,
        wrong_region_store=wrong_region_store,
        wrong_region_from=wrong_from,
        wrong_region_to=wrong_to,
        n_duplicates=max(3, n_orders // 50),
        n_cents=max(2, n_orders // 80),
        n_missing=max(3, n_orders // 60),
    )


Row = dict[str, Any]


def _generate_stores(rng: random.Random) -> list[Row]:
    rows: list[Row] = []
    store_id = 1
    for region in REGIONS:
        n = rng.randint(3, 5)
        for _ in range(n):
            rows.append({"store_id": store_id, "region": region, "store_name": f"Store_{store_id}"})
            store_id += 1
    return rows


def _generate_promotions(rng: random.Random) -> list[Row]:
    promos: list[Row] = []
    pid = 1
    for region in REGIONS:
        n = rng.randint(1, 3)
        for _ in range(n):
            month = rng.randint(1, 12)
            discount = round(rng.uniform(0.05, 0.30), 2)
            promos.append({
                "promo_id": pid, "region": region, "month": month,
                "discount_pct": discount, "promo_name": f"Promo_{pid}",
            })
            pid += 1
    return promos


def _generate_clean_orders(
    spec: DatasetSpec, stores: list[Row], rng: random.Random,
) -> list[Row]:
    store_ids = [s["store_id"] for s in stores]
    store_region = {s["store_id"]: s["region"] for s in stores}
    rows: list[Row] = []
    for i in range(spec.n_orders):
        sid = rng.choice(store_ids)
        month = rng.randint(1, 12)
        category = rng.choice(CATEGORIES)
        base_price = round(rng.uniform(40, 100), 2)
        quantity = rng.randint(1, 4)
        region = store_region[sid]
        if region == spec.effect_region and month == spec.effect_month:
            base_price = round(base_price * (1 + spec.effect_pct), 2)
        rows.append({
            "order_id": i + 1, "store_id": sid, "month": month,
            "category": category, "price": base_price, "quantity": quantity,
        })
    return rows


def _plant_errors(
    orders: list[Row], stores: list[Row], spec: DatasetSpec, rng: random.Random,
) -> tuple[list[Row], list[Row], dict[str, list[int]]]:
    dirty = [dict(r) for r in orders]
    dirty_stores = [dict(s) for s in stores]
    errors: dict[str, list[int]] = {t: [] for t in ERROR_TYPES}

    indices = list(range(len(dirty)))
    dup_idx = rng.sample(indices, min(spec.n_duplicates, len(dirty)))
    max_id = max(r["order_id"] for r in dirty)
    for j, idx in enumerate(dup_idx):
        dup = dict(dirty[idx])
        dup["order_id"] = max_id + 1 + j
        dirty.append(dup)
    errors["duplicate"] = dup_idx

    cents_idx = rng.sample(range(spec.n_orders), min(spec.n_cents, spec.n_orders))
    for idx in cents_idx:
        dirty[idx]["price"] = round(dirty[idx]["price"] * 100, 2)
    errors["cents"] = cents_idx

    missing_idx = rng.sample(range(spec.n_orders), min(spec.n_missing, spec.n_orders))
    for idx in missing_idx:
        col = rng.choice(["category", "quantity"])
        dirty[idx][col] = None if col == "quantity" else ""
    errors["missing"] = missing_idx

    typo_indices = [i for i, s in enumerate(dirty_stores) if s["region"] == spec.typo_region]
    if typo_indices:
        tidx = typo_indices[0]
        dirty_stores[tidx]["region"] = REGION_TYPOS[spec.typo_region]
        errors["typo"] = [tidx]

    # Pick a store that is actually in the effect region
    from_indices = [i for i, s in enumerate(dirty_stores) if s["region"] == spec.wrong_region_from]
    if from_indices:
        sidx = from_indices[rng.randint(0, len(from_indices) - 1)]
        dirty_stores[sidx]["region"] = spec.wrong_region_to
        errors["wrong_region"] = [sidx]

    return dirty, dirty_stores, errors


@dataclass
class GeneratedDataset:
    dataset_id: str
    seed: int
    spec: DatasetSpec
    dirty_orders: list[Row]
    dirty_stores: list[Row]
    promotions: list[Row]
    clean_orders: list[Row]
    clean_stores: list[Row]
    true_effect: dict[str, Any]
    decoy: dict[str, Any]
    errors: dict[str, list[int]]


def generate_one(seed: int, dataset_id: str) -> GeneratedDataset:
    spec = _make_spec(seed)
    rng = random.Random(seed)
    stores = _generate_stores(rng)
    promotions = _generate_promotions(rng)
    clean_orders = _generate_clean_orders(spec, stores, rng)

    clean_stores = [dict(s) for s in stores]
    rng2 = random.Random(seed + 10000)
    dirty_orders, dirty_stores, errors = _plant_errors(clean_orders, stores, spec, rng2)

    true_effect = {
        "region": spec.effect_region,
        "month": spec.effect_month,
        "effect_pct": spec.effect_pct,
    }
    decoy = {
        "region": spec.decoy_region,
        "month": spec.decoy_month,
        "is_decoy": True,
    }
    return GeneratedDataset(
        dataset_id=dataset_id, seed=seed, spec=spec,
        dirty_orders=dirty_orders, dirty_stores=dirty_stores,
        promotions=promotions, clean_orders=clean_orders, clean_stores=clean_stores,
        true_effect=true_effect, decoy=decoy, errors=errors,
    )


TRAIN_SEEDS = list(range(1000, 1024))
VAL_SEEDS = list(range(2000, 2012))
TEST_SEEDS = list(range(3000, 3012))


def _split_datasets(seeds: list[int], prefix: str) -> list[GeneratedDataset]:
    return [generate_one(s, f"{prefix}_{i:03d}") for i, s in enumerate(seeds)]


def train_datasets() -> list[GeneratedDataset]:
    return _split_datasets(TRAIN_SEEDS, "train")


def val_datasets() -> list[GeneratedDataset]:
    return _split_datasets(VAL_SEEDS, "val")


def test_datasets() -> list[GeneratedDataset]:
    return _split_datasets(TEST_SEEDS, "test")


def all_datasets() -> list[GeneratedDataset]:
    return train_datasets() + val_datasets() + test_datasets()


def _rows_to_csv(rows: list[Row], cols: list[str]) -> str:
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(_csv_val(r.get(c)) for c in cols))
    return "\n".join(lines) + "\n"


def _csv_val(v: Any) -> str:
    if v is None:
        return ""
    s = str(v)
    if "," in s or '"' in s or "\n" in s:
        return '"' + s.replace('"', '""') + '"'
    return s


def compute_true_summary(ds: GeneratedDataset) -> list[Row]:
    """The correct region x month x promo aggregate from the clean data."""
    store_region = {s["store_id"]: s["region"] for s in ds.clean_stores}
    promo_months: dict[tuple[str, int], str] = {}
    for p in ds.promotions:
        promo_months[(p["region"], p["month"])] = p["promo_name"]

    agg: dict[tuple[str, int, str], tuple[float, int]] = {}
    for o in ds.clean_orders:
        region = store_region.get(o["store_id"], "Unknown")
        month = o["month"]
        promo = promo_months.get((region, month), "none")
        revenue = o["price"] * o["quantity"]
        key = (region, month, promo)
        prev = agg.get(key, (0.0, 0))
        agg[key] = (prev[0] + revenue, prev[1] + 1)

    rows: list[Row] = []
    for (region, month, promo), (rev, cnt) in sorted(agg.items()):
        rows.append({
            "region": region, "month": month, "promo": promo,
            "total_revenue": round(rev, 2), "order_count": cnt,
        })
    return rows


def compute_true_effect(ds: GeneratedDataset) -> dict[str, Any]:
    """Bootstrap CI for the planted effect."""
    store_region = {s["store_id"]: s["region"] for s in ds.clean_stores}
    effect_revs: list[float] = []
    baseline_revs: list[float] = []
    for o in ds.clean_orders:
        region = store_region.get(o["store_id"], "")
        if region != ds.spec.effect_region:
            continue
        rev = o["price"] * o["quantity"]
        if o["month"] == ds.spec.effect_month:
            effect_revs.append(rev)
        else:
            baseline_revs.append(rev)

    if not effect_revs or not baseline_revs:
        return {"region": ds.spec.effect_region, "month": ds.spec.effect_month, "detected": False}

    effect_mean = sum(effect_revs) / len(effect_revs)
    baseline_mean = sum(baseline_revs) / len(baseline_revs)
    pct_diff = (effect_mean - baseline_mean) / baseline_mean if baseline_mean else 0

    rng = random.Random(ds.seed + 99999)
    boot_diffs: list[float] = []
    for _ in range(1000):
        e_sample = [rng.choice(effect_revs) for _ in range(len(effect_revs))]
        b_sample = [rng.choice(baseline_revs) for _ in range(len(baseline_revs))]
        b_mean = sum(b_sample) / len(b_sample)
        if b_mean > 0:
            e_mean = sum(e_sample) / len(e_sample)
            boot_diffs.append((e_mean - b_mean) / b_mean)

    boot_diffs.sort()
    n = len(boot_diffs)
    ci_lo = boot_diffs[int(n * 0.025)] if n > 0 else 0.0
    ci_hi = boot_diffs[int(n * 0.975)] if n > 0 else 0.0

    return {
        "region": ds.spec.effect_region,
        "month": ds.spec.effect_month,
        "effect_pct": round(pct_diff, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "detected": ci_lo > 0,
    }
