"""Seeded generator for simulated retail datasets.

Each dataset has three tables (orders, stores, promotions) with planted data
errors, one true effect and one decoy.  Every dataset is fully determined by
its seed, so nothing large is committed.  Uses only the standard library.

Ambiguous cases are planted for the model to decide:
- Typos equidistant from two regions (model picks the right one)
- Stores with valid-but-wrong region, evidenced by city field
- High prices that are either cents-for-dollars or genuinely expensive
- Repeated orders with different timestamps (legitimate) vs true duplicates
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REGIONS = ["North East", "South East", "Mid West", "West", "South"]
MONTHS = list(range(1, 13))
CATEGORIES = ["Electronics", "Clothing", "Food", "Home", "Sports"]
PREMIUM_CATEGORIES = ["Electronics", "Sports"]

REGION_CITIES: dict[str, list[str]] = {
    "North East": ["Boston", "New York", "Philadelphia"],
    "South East": ["Atlanta", "Miami", "Charlotte"],
    "Mid West": ["Chicago", "Detroit", "Minneapolis"],
    "West": ["Denver", "Phoenix", "Seattle"],
    "South": ["Dallas", "Houston", "Nashville"],
}

EQUIDISTANT_TYPOS: list[tuple[str, str, str]] = [
    ("Soth East", "South East", "South"),
    ("Noth East", "North East", "South East"),
    ("Mid Wst", "Mid West", "West"),
    ("Weast", "West", "South East"),
    ("Sout", "South", "South East"),
]

ERROR_TYPES = [
    "duplicate", "cents", "missing", "typo",
    "wrong_region", "ambiguous_typo", "ambiguous_price",
    "legitimate_repeat",
]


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
    n_ambiguous_prices: int
    n_legitimate_repeats: int
    ambiguous_typo_idx: int
    premium_price_range: tuple[float, float]


def _make_spec(seed: int) -> DatasetSpec:
    rng = random.Random(seed)
    n_orders = rng.randint(10000, 14000)
    effect_region = rng.choice(REGIONS)
    effect_month = rng.randint(3, 10)
    effect_pct = round(rng.uniform(0.14, 0.25), 3)

    remaining = [r for r in REGIONS if r != effect_region]
    decoy_region = rng.choice(remaining)
    decoy_month = rng.randint(3, 10)

    typo_region = rng.choice(REGIONS)
    wrong_region_store = rng.randint(1, 20)
    wrong_from = effect_region
    wrong_to_choices = [r for r in REGIONS if r != wrong_from]
    wrong_to = rng.choice(wrong_to_choices)

    ambiguous_typo_idx = rng.randint(0, len(EQUIDISTANT_TYPOS) - 1)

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
        n_duplicates=max(5, n_orders // 40),
        n_cents=max(3, n_orders // 60),
        n_missing=max(4, n_orders // 50),
        n_ambiguous_prices=max(3, n_orders // 80),
        n_legitimate_repeats=max(3, n_orders // 60),
        ambiguous_typo_idx=ambiguous_typo_idx,
        premium_price_range=(150.0, 250.0),
    )


Row = dict[str, Any]


def _generate_stores(rng: random.Random) -> list[Row]:
    rows: list[Row] = []
    store_id = 1
    for region in REGIONS:
        cities = REGION_CITIES[region]
        n = rng.randint(3, 5)
        for j in range(n):
            city = cities[j % len(cities)]
            rows.append({
                "store_id": store_id,
                "region": region,
                "city": city,
                "store_name": f"Store_{store_id}",
            })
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
        base_price = round(rng.uniform(20, 60), 2)
        quantity = rng.randint(1, 3)
        region = store_region[sid]
        if region == spec.effect_region and month == spec.effect_month:
            base_price = round(base_price * (1 + spec.effect_pct), 2)
        rows.append({
            "order_id": i + 1, "store_id": sid, "month": month,
            "category": category, "price": base_price,
            "quantity": quantity,
            "timestamp": f"2024-{month:02d}-{rng.randint(1, 28):02d}",
        })
    return rows


def _plant_errors(
    orders: list[Row], stores: list[Row], spec: DatasetSpec,
    rng: random.Random,
) -> tuple[
    list[Row], list[Row], list[Row],
    dict[str, list[int]], dict[str, Any],
]:
    dirty = [dict(r) for r in orders]
    dirty_stores = [dict(s) for s in stores]
    extra_clean: list[Row] = []
    errors: dict[str, list[int]] = {t: [] for t in ERROR_TYPES}
    answer_key: dict[str, Any] = {}

    indices = list(range(len(dirty)))
    max_id = max(r["order_id"] for r in dirty)

    # True duplicates (same everything except order_id)
    dup_idx = rng.sample(indices, min(spec.n_duplicates, len(dirty)))
    dup_copy_ids: list[int] = []
    for j, idx in enumerate(dup_idx):
        dup = dict(dirty[idx])
        copy_id = max_id + 1 + j
        dup["order_id"] = copy_id
        dirty.append(dup)
        dup_copy_ids.append(copy_id)
    errors["duplicate"] = dup_idx
    answer_key["duplicate_copy_ids"] = dup_copy_ids

    # Legitimate repeats: same store/month/category but different
    # timestamp and slightly different price — NOT duplicates.
    # These are real orders that belong in both dirty and clean.
    legit_idx = rng.sample(
        [i for i in indices if i not in dup_idx],
        min(spec.n_legitimate_repeats, len(dirty) - len(dup_idx)),
    )
    legit_new_ids: list[int] = []
    for j, idx in enumerate(legit_idx):
        repeat = dict(dirty[idx])
        new_id = max_id + 1 + len(dup_idx) + j
        repeat["order_id"] = new_id
        repeat["price"] = round(
            repeat["price"] * rng.uniform(0.95, 1.05), 2,
        )
        m = repeat["month"]
        repeat["timestamp"] = (
            f"2024-{m:02d}-{rng.randint(1, 28):02d}"
        )
        dirty.append(repeat)
        extra_clean.append(dict(repeat))
        legit_new_ids.append(len(dirty) - 1)
    errors["legitimate_repeat"] = legit_new_ids
    answer_key["legitimate_repeat_ids"] = [
        dirty[i]["order_id"] for i in legit_new_ids
    ]

    # Genuinely expensive items (premium category, high price).
    # Set in both dirty and clean — the price is real.
    ambig_pool = [
        i for i in range(spec.n_orders)
        if dirty[i]["category"] in PREMIUM_CATEGORIES
    ]
    ambig_price_idx = rng.sample(
        ambig_pool,
        min(spec.n_ambiguous_prices, len(ambig_pool)),
    )
    ambig_prices: dict[int, float] = {}
    for idx in ambig_price_idx:
        new_price = round(
            rng.uniform(*spec.premium_price_range), 2,
        )
        dirty[idx]["price"] = new_price
        ambig_prices[idx] = new_price
    errors["ambiguous_price"] = ambig_price_idx
    answer_key["ambiguous_price_ids"] = [
        dirty[i]["order_id"] for i in ambig_price_idx
    ]
    answer_key["ambiguous_prices"] = ambig_prices

    # Cents-for-dollars (multiply by 100) — only on non-premium orders
    cents_pool = [
        i for i in range(spec.n_orders)
        if i not in ambig_price_idx
    ]
    cents_idx = rng.sample(
        cents_pool, min(spec.n_cents, len(cents_pool)),
    )
    for idx in cents_idx:
        dirty[idx]["price"] = round(dirty[idx]["price"] * 100, 2)
    errors["cents"] = cents_idx

    # Missing values
    miss_pool = [
        i for i in range(spec.n_orders)
        if i not in cents_idx and i not in ambig_price_idx
    ]
    missing_idx = rng.sample(
        miss_pool, min(spec.n_missing, len(miss_pool)),
    )
    for idx in missing_idx:
        col = rng.choice(["category", "quantity"])
        dirty[idx][col] = None if col == "quantity" else ""
    errors["missing"] = missing_idx

    # Clear typo: region name misspelling with one obvious best match
    clear_typo_region = spec.typo_region
    clear_typo_map = {
        "North East": "Nrth East",
        "South East": "S East",
        "Mid West": "MidWest",
        "West": "Wset",
        "South": "Suth",
    }
    clear_typo_indices = [
        i for i, s in enumerate(dirty_stores)
        if s["region"] == clear_typo_region
    ]
    if clear_typo_indices:
        tidx = clear_typo_indices[0]
        dirty_stores[tidx]["region"] = clear_typo_map[clear_typo_region]
        errors["typo"] = [tidx]
        answer_key["typo_corrections"] = {
            str(tidx): clear_typo_region,
        }

    # Ambiguous typo: equidistant from two regions, city disambiguates
    typo_str, correct_r, wrong_r = EQUIDISTANT_TYPOS[
        spec.ambiguous_typo_idx
    ]
    amb_candidates = [
        i for i, s in enumerate(dirty_stores)
        if s["region"] == correct_r and i not in errors.get("typo", [])
    ]
    if amb_candidates:
        aidx = amb_candidates[rng.randint(0, len(amb_candidates) - 1)]
        dirty_stores[aidx]["region"] = typo_str
        errors["ambiguous_typo"] = [aidx]
        answer_key["ambiguous_typo_corrections"] = {
            str(aidx): {
                "typo": typo_str,
                "correct": correct_r,
                "wrong": wrong_r,
                "city": dirty_stores[aidx]["city"],
            },
        }

    # Wrong region: store with valid but wrong region, city proves it
    from_indices = [
        i for i, s in enumerate(dirty_stores)
        if s["region"] == spec.wrong_region_from
        and i not in errors.get("typo", [])
        and i not in errors.get("ambiguous_typo", [])
    ]
    if from_indices:
        sidx = from_indices[rng.randint(0, len(from_indices) - 1)]
        dirty_stores[sidx]["region"] = spec.wrong_region_to
        errors["wrong_region"] = [sidx]
        answer_key["wrong_region_corrections"] = {
            str(sidx): {
                "displayed": spec.wrong_region_to,
                "correct": spec.wrong_region_from,
                "city": dirty_stores[sidx]["city"],
            },
        }

    return dirty, dirty_stores, extra_clean, errors, answer_key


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
    answer_key: dict[str, Any]


# -- Disk cache --------------------------------------------------------------

_CACHE_VERSION: str | None = None


def _cache_version() -> str:
    global _CACHE_VERSION
    if _CACHE_VERSION is None:
        src = Path(__file__).read_bytes()
        _CACHE_VERSION = hashlib.sha256(src).hexdigest()[:16]
    return _CACHE_VERSION


def _cache_dir() -> Path:
    base = Path(os.environ.get(
        "XDG_CACHE_HOME", str(Path.home() / ".cache"),
    ))
    d = base / "sales_v1_gen" / _cache_version()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ds_to_dict(ds: GeneratedDataset) -> dict[str, Any]:
    spec_d: dict[str, Any] = {}
    for f in DatasetSpec.__dataclass_fields__:
        v = getattr(ds.spec, f)
        spec_d[f] = list(v) if isinstance(v, tuple) else v
    return {
        "dataset_id": ds.dataset_id, "seed": ds.seed, "spec": spec_d,
        "dirty_orders": ds.dirty_orders, "dirty_stores": ds.dirty_stores,
        "promotions": ds.promotions, "clean_orders": ds.clean_orders,
        "clean_stores": ds.clean_stores, "true_effect": ds.true_effect,
        "decoy": ds.decoy, "errors": ds.errors,
        "answer_key": ds.answer_key,
    }


def _ds_from_dict(d: dict[str, Any]) -> GeneratedDataset:
    sd = dict(d["spec"])
    sd["premium_price_range"] = tuple(sd["premium_price_range"])
    return GeneratedDataset(
        dataset_id=d["dataset_id"], seed=d["seed"],
        spec=DatasetSpec(**sd),
        dirty_orders=d["dirty_orders"], dirty_stores=d["dirty_stores"],
        promotions=d["promotions"], clean_orders=d["clean_orders"],
        clean_stores=d["clean_stores"], true_effect=d["true_effect"],
        decoy=d["decoy"], errors=d["errors"],
        answer_key=d["answer_key"],
    )


def _load_cached(seed: int) -> GeneratedDataset | None:
    try:
        p = _cache_dir() / f"{seed}.json"
        if p.exists():
            return _ds_from_dict(json.loads(p.read_text()))
    except Exception:
        pass
    return None


def _save_cached(ds: GeneratedDataset) -> None:
    try:
        p = _cache_dir() / f"{ds.seed}.json"
        p.write_text(json.dumps(_ds_to_dict(ds)))
    except Exception:
        pass


def generate_one(seed: int, dataset_id: str) -> GeneratedDataset:
    if seed in _DATASET_CACHE:
        return _DATASET_CACHE[seed]
    cached = _load_cached(seed)
    if cached is not None:
        _DATASET_CACHE[seed] = cached
        return cached

    spec = _make_spec(seed)
    rng = random.Random(seed)
    stores = _generate_stores(rng)
    promotions = _generate_promotions(rng)

    # Resample order noise until the planted effect is the strongest
    # significant bin at its planned size.  Each attempt uses a different
    # sub-seed for the order RNG while keeping stores/promos fixed.
    for noise_attempt in range(50):
        order_rng = random.Random(seed + noise_attempt * 100000)
        clean_orders = _generate_clean_orders(spec, stores, order_rng)

        clean_stores = [dict(s) for s in stores]
        rng2 = random.Random(seed + 10000 + noise_attempt * 100000)
        dirty_orders, dirty_stores, extra_clean, errors, answer_key = (
            _plant_errors(clean_orders, stores, spec, rng2)
        )

        clean_orders = clean_orders + extra_clean
        for idx, new_price in answer_key.get(
            "ambiguous_prices", {},
        ).items():
            clean_orders[int(idx)]["price"] = new_price

        summary = compute_true_summary_from(
            clean_orders, clean_stores, promotions,
        )
        strongest = find_strongest_effect(summary)
        if (
            strongest is not None
            and strongest["region"] == spec.effect_region
            and strongest["month"] == spec.effect_month
        ):
            measured = compute_true_effect_from(
                clean_orders, clean_stores, spec, seed,
            )
            if 0.14 <= measured["effect_pct"] <= 0.25:
                break

    measured = compute_true_effect_from(
        clean_orders, clean_stores, spec, seed,
    )
    true_effect = {
        "region": spec.effect_region,
        "month": spec.effect_month,
        "effect_pct": measured["effect_pct"],
    }
    decoy = {
        "region": spec.decoy_region,
        "month": spec.decoy_month,
        "is_decoy": True,
    }
    ds = GeneratedDataset(
        dataset_id=dataset_id, seed=seed, spec=spec,
        dirty_orders=dirty_orders, dirty_stores=dirty_stores,
        promotions=promotions,
        clean_orders=clean_orders, clean_stores=clean_stores,
        true_effect=true_effect, decoy=decoy,
        errors=errors, answer_key=answer_key,
    )
    _save_cached(ds)
    _DATASET_CACHE[seed] = ds
    return ds


TRAIN_SEEDS = list(range(1000, 1024))
VAL_SEEDS = list(range(2000, 2012))
TEST_SEEDS = list(range(3000, 3012))

_DATASET_CACHE: dict[int, GeneratedDataset] = {}


def _split_datasets(
    seeds: list[int], prefix: str,
) -> list[GeneratedDataset]:
    return [generate_one(s, f"{prefix}_{i:03d}") for i, s in enumerate(seeds)]


def train_datasets() -> list[GeneratedDataset]:
    return _split_datasets(TRAIN_SEEDS, "train")


def val_datasets() -> list[GeneratedDataset]:
    return _split_datasets(VAL_SEEDS, "val")


def test_datasets() -> list[GeneratedDataset]:
    return _split_datasets(TEST_SEEDS, "test")


def all_datasets() -> list[GeneratedDataset]:
    return train_datasets() + val_datasets() + test_datasets()


def all_seed_ids() -> list[tuple[int, str]]:
    """Return (seed, dataset_id) for all 48 datasets without generating them."""
    result: list[tuple[int, str]] = []
    for seeds, prefix in [
        (TRAIN_SEEDS, "train"),
        (VAL_SEEDS, "val"),
        (TEST_SEEDS, "test"),
    ]:
        for i, seed in enumerate(seeds):
            result.append((seed, f"{prefix}_{i:03d}"))
    return result


_ID_TO_SEED: dict[str, int] | None = None


def get_by_id(dataset_id: str) -> GeneratedDataset:
    """Look up a dataset by its id, generating only that one."""
    global _ID_TO_SEED
    if _ID_TO_SEED is None:
        _ID_TO_SEED = {did: seed for seed, did in all_seed_ids()}
    return generate_one(_ID_TO_SEED[dataset_id], dataset_id)


def _csv_val(v: Any) -> str:
    if v is None:
        return ""
    s = str(v)
    if "," in s or '"' in s or "\n" in s:
        return '"' + s.replace('"', '""') + '"'
    return s


def compute_true_summary_from(
    orders: list[Row], stores: list[Row], promotions: list[Row],
) -> list[Row]:
    """The correct region x month x promo aggregate from given data."""
    store_region = {s["store_id"]: s["region"] for s in stores}
    promo_months: dict[tuple[str, int], str] = {}
    for p in promotions:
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

    rows: list[Row] = []
    for (region, month, promo), (rev, cnt) in sorted(agg.items()):
        rows.append({
            "region": region, "month": month, "promo": promo,
            "total_revenue": round(rev, 2), "order_count": cnt,
        })
    return rows


def compute_true_summary(ds: GeneratedDataset) -> list[Row]:
    """The correct region x month x promo aggregate from clean data."""
    return compute_true_summary_from(
        ds.clean_orders, ds.clean_stores, ds.promotions,
    )


def find_strongest_effect(
    summary_rows: list[Row],
) -> dict[str, Any] | None:
    """Bootstrap analysis on summary to find the strongest significant effect.

    Deterministic: always uses seed 42.
    """
    regions: set[str] = set()
    months: set[int] = set()
    for r in summary_rows:
        regions.add(str(r.get("region", "")))
        try:
            months.add(int(r.get("month", 0)))
        except (ValueError, TypeError):
            pass

    best: dict[str, Any] | None = None
    rng = random.Random(42)

    for region in sorted(regions):
        for month in sorted(months):
            eff = [
                r for r in summary_rows
                if str(r.get("region", "")) == region
                and int(r.get("month", 0)) == month
            ]
            base = [
                r for r in summary_rows
                if str(r.get("region", "")) == region
                and int(r.get("month", 0)) != month
            ]
            if not eff or not base:
                continue
            er = sum(float(r.get("total_revenue", 0)) for r in eff)
            ec = sum(int(float(r.get("order_count", 0))) for r in eff)
            br = sum(float(r.get("total_revenue", 0)) for r in base)
            bc = sum(int(float(r.get("order_count", 0))) for r in base)
            if bc == 0 or ec == 0:
                continue
            em = er / ec
            bm = br / bc
            if bm <= 0:
                continue
            pct = (em - bm) / bm

            boot: list[float] = []
            e_se = abs(em) * 0.5 / max(ec, 1) ** 0.5
            b_se = abs(bm) * 0.5 / max(bc, 1) ** 0.5
            for _ in range(500):
                en = rng.gauss(0, e_se)
                bn = rng.gauss(0, b_se)
                if bm + bn > 0:
                    boot.append(
                        ((em + en) - (bm + bn)) / (bm + bn),
                    )
            boot.sort()
            n = len(boot)
            ci_lo = boot[int(n * 0.025)] if n > 0 else 0.0

            if ci_lo > 0 and (
                best is None or pct > best["effect_pct"]
            ):
                best = {
                    "region": region,
                    "month": month,
                    "effect_pct": round(pct, 4),
                }

    return best


def compute_true_effect_from(
    orders: list[Row], stores: list[Row],
    spec: DatasetSpec, seed: int,
) -> dict[str, Any]:
    """Bootstrap CI for the planted effect on given data."""
    store_region = {s["store_id"]: s["region"] for s in stores}
    effect_revs: list[float] = []
    baseline_revs: list[float] = []
    for o in orders:
        region = store_region.get(o["store_id"], "")
        if region != spec.effect_region:
            continue
        rev = o["price"] * o["quantity"]
        if o["month"] == spec.effect_month:
            effect_revs.append(rev)
        else:
            baseline_revs.append(rev)

    if not effect_revs or not baseline_revs:
        return {
            "region": spec.effect_region,
            "month": spec.effect_month,
            "detected": False,
            "effect_pct": 0.0,
        }

    effect_mean = sum(effect_revs) / len(effect_revs)
    baseline_mean = sum(baseline_revs) / len(baseline_revs)
    pct_diff = (
        (effect_mean - baseline_mean) / baseline_mean
        if baseline_mean else 0
    )

    rng = random.Random(seed + 99999)
    boot_diffs: list[float] = []
    for _ in range(1000):
        e_sample = [rng.choice(effect_revs) for _ in range(len(effect_revs))]
        b_sample = [
            rng.choice(baseline_revs) for _ in range(len(baseline_revs))
        ]
        b_mean = sum(b_sample) / len(b_sample)
        if b_mean > 0:
            e_mean = sum(e_sample) / len(e_sample)
            boot_diffs.append((e_mean - b_mean) / b_mean)

    boot_diffs.sort()
    n = len(boot_diffs)
    ci_lo = boot_diffs[int(n * 0.025)] if n > 0 else 0.0
    ci_hi = boot_diffs[int(n * 0.975)] if n > 0 else 0.0

    return {
        "region": spec.effect_region,
        "month": spec.effect_month,
        "effect_pct": round(pct_diff, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "detected": ci_lo > 0,
    }


def compute_true_effect(ds: GeneratedDataset) -> dict[str, Any]:
    """Bootstrap CI for the planted effect on clean data."""
    return compute_true_effect_from(
        ds.clean_orders, ds.clean_stores, ds.spec, ds.seed,
    )


def compute_correct_decisions(ds: GeneratedDataset) -> dict[str, Any]:
    """The decisions the model should make, keyed by stage."""
    ak = ds.answer_key
    dups = []
    for copy_id in ak.get("duplicate_copy_ids", []):
        dups.append({
            "order_id": copy_id,
            "action": "remove",
        })
    legit = []
    for oid in ak.get("legitimate_repeat_ids", []):
        legit.append({"order_id": oid, "action": "keep"})
    cents_fixes = []
    for idx in ds.errors["cents"]:
        cents_fixes.append({
            "order_id": ds.dirty_orders[idx]["order_id"],
            "action": "divide_by_100",
        })
    premium_keeps = []
    for oid in ak.get("ambiguous_price_ids", []):
        premium_keeps.append({
            "order_id": oid,
            "action": "keep_price",
        })
    typo_fixes = {}
    for sidx, correct in ak.get("typo_corrections", {}).items():
        typo_fixes[sidx] = correct
    for sidx, info in ak.get(
        "ambiguous_typo_corrections", {},
    ).items():
        typo_fixes[sidx] = info["correct"]
    wr_fixes = {}
    for sidx, info in ak.get(
        "wrong_region_corrections", {},
    ).items():
        wr_fixes[sidx] = info["correct"]

    return {
        "clean": {
            "duplicates": dups,
            "legitimate_repeats": legit,
            "cents_fixes": cents_fixes,
            "premium_keeps": premium_keeps,
            "typo_fixes": typo_fixes,
            "wrong_region_fixes": wr_fixes,
        },
        "find_effect": {
            "region": ds.true_effect["region"],
            "month": ds.true_effect["month"],
            "effect_pct": ds.spec.effect_pct,
            "decoy_reported": False,
        },
    }
