"""Tests for the sales_v1 benchmark package."""
from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import nn
from refactory_dsh.task import node_item
from refactory_dsh.tasks import ScorerOutput


# ── generator determinism ───────────────────────────────────────────────


def test_generator_determinism():
    from refactory_packages.sales_v1.generate import generate_one

    a = generate_one(1000, "det_000")
    b = generate_one(1000, "det_000")
    assert a.clean_orders == b.clean_orders
    assert a.dirty_orders == b.dirty_orders
    assert a.clean_stores == b.clean_stores
    assert a.dirty_stores == b.dirty_stores
    assert a.promotions == b.promotions
    assert a.errors == b.errors
    assert a.true_effect == b.true_effect
    assert a.decoy == b.decoy
    assert a.answer_key == b.answer_key


def test_different_seeds_differ():
    from refactory_packages.sales_v1.generate import generate_one

    a = generate_one(1000, "diff_000")
    b = generate_one(1001, "diff_001")
    assert a.clean_orders != b.clean_orders


@pytest.mark.slow
def test_split_counts():
    from refactory_packages.sales_v1.generate import (
        train_datasets, val_datasets, test_datasets,
    )

    assert len(train_datasets()) == 24
    assert len(val_datasets()) == 12
    assert len(test_datasets()) == 12


@pytest.mark.slow
def test_split_ids_disjoint():
    from refactory_packages.sales_v1.generate import (
        train_datasets, val_datasets, test_datasets,
    )

    train_ids = {ds.dataset_id for ds in train_datasets()}
    val_ids = {ds.dataset_id for ds in val_datasets()}
    test_ids = {ds.dataset_id for ds in test_datasets()}
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)
    assert len(train_ids | val_ids | test_ids) == 48


# ── planted errors ──────────────────────────────────────────────────────


@pytest.mark.slow
def test_all_error_types_present():
    from refactory_packages.sales_v1.generate import all_datasets

    for ds in all_datasets():
        for etype in [
            "duplicate", "cents", "missing", "typo",
            "wrong_region", "ambiguous_typo", "ambiguous_price",
            "legitimate_repeat",
        ]:
            assert ds.errors.get(etype), (
                f"{ds.dataset_id}: error type {etype!r} not planted"
            )


def test_duplicates_exist_in_dirty():
    from refactory_packages.sales_v1.generate import generate_one

    ds = generate_one(1000, "dup_check")
    clean_ids = {o["order_id"] for o in ds.clean_orders}
    dirty_ids = [o["order_id"] for o in ds.dirty_orders]
    assert len(dirty_ids) > len(clean_ids)


def test_cents_errors_present():
    from refactory_packages.sales_v1.generate import generate_one

    ds = generate_one(1000, "cents_check")
    cents_idx = ds.errors["cents"]
    for idx in cents_idx:
        assert ds.dirty_orders[idx]["price"] > 300


def test_missing_values_present():
    from refactory_packages.sales_v1.generate import generate_one

    ds = generate_one(1000, "missing_check")
    missing_idx = ds.errors["missing"]
    for idx in missing_idx:
        o = ds.dirty_orders[idx]
        has_missing = (
            o.get("category") is None
            or o.get("category") == ""
            or o.get("quantity") is None
        )
        assert has_missing, f"order {idx} has no missing value"


def test_typo_present():
    from refactory_packages.sales_v1.generate import (
        generate_one, REGIONS,
    )

    ds = generate_one(1000, "typo_check")
    KNOWN = set(REGIONS)
    typo_idx = ds.errors["typo"]
    for idx in typo_idx:
        assert ds.dirty_stores[idx]["region"] not in KNOWN


def test_wrong_region_present():
    from refactory_packages.sales_v1.generate import generate_one

    ds = generate_one(1000, "wr_check")
    wr_idx = ds.errors["wrong_region"]
    assert len(wr_idx) > 0
    for idx in wr_idx:
        assert (
            ds.dirty_stores[idx]["region"]
            != ds.clean_stores[idx]["region"]
        )


def test_ambiguous_typo_present():
    from refactory_packages.sales_v1.generate import generate_one

    ds = generate_one(1000, "amb_typo")
    assert ds.errors["ambiguous_typo"]
    idx = ds.errors["ambiguous_typo"][0]
    region = ds.dirty_stores[idx]["region"]
    assert region not in {"North East", "South East", "Mid West", "West", "South"}


def test_ambiguous_price_present():
    from refactory_packages.sales_v1.generate import generate_one

    ds = generate_one(1000, "amb_price")
    assert ds.errors["ambiguous_price"]
    for idx in ds.errors["ambiguous_price"]:
        assert ds.dirty_orders[idx]["price"] >= 150


def test_legitimate_repeat_present():
    from refactory_packages.sales_v1.generate import generate_one

    ds = generate_one(1000, "legit_rep")
    assert ds.errors["legitimate_repeat"]
    legit_ids = set(ds.answer_key["legitimate_repeat_ids"])
    assert len(legit_ids) > 0


# ── effect detection ────────────────────────────────────────────────────


@pytest.mark.slow
def test_planted_effect_detectable():
    """Effect detectable on clean data >= 90% of datasets."""
    from refactory_packages.sales_v1.generate import (
        all_datasets, compute_true_effect,
    )

    detected = 0
    total = 0
    for ds in all_datasets():
        effect = compute_true_effect(ds)
        total += 1
        if effect.get("detected", False):
            detected += 1

    rate = detected / total
    assert rate >= 0.90, (
        f"detection rate {rate:.1%} < 90% ({detected}/{total})"
    )


@pytest.mark.slow
def test_decoy_disappears_on_clean():
    """Decoy absent in clean data aggregates."""
    from refactory_packages.sales_v1.generate import (
        train_datasets, compute_true_summary,
    )

    for ds in train_datasets()[:6]:
        summary = compute_true_summary(ds)
        decoy_region = ds.decoy["region"]
        decoy_month = ds.decoy["month"]
        effect_rows = [
            r for r in summary
            if r["region"] == decoy_region
            and r["month"] == decoy_month
        ]
        baseline_rows = [
            r for r in summary
            if r["region"] == decoy_region
            and r["month"] != decoy_month
        ]
        if not effect_rows or not baseline_rows:
            continue
        effect_rev = sum(
            r["total_revenue"] for r in effect_rows
        )
        effect_cnt = sum(
            r["order_count"] for r in effect_rows
        )
        baseline_rev = sum(
            r["total_revenue"] for r in baseline_rows
        )
        baseline_cnt = sum(
            r["order_count"] for r in baseline_rows
        )
        if effect_cnt == 0 or baseline_cnt == 0:
            continue
        effect_mean = effect_rev / effect_cnt
        baseline_mean = baseline_rev / baseline_cnt
        if baseline_mean > 0:
            pct = abs(effect_mean - baseline_mean) / baseline_mean
            assert pct < 0.30, (
                f"{ds.dataset_id}: decoy {decoy_region}/"
                f"{decoy_month} shows {pct:.1%} deviation"
            )


# ── scorers ─────────────────────────────────────────────────────────────


def test_clean_scorer_perfect(tmp_path: Path):
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.tasks import clean_scorer

    ds = generate_one(1000, "train_000")
    item = {"id": ds.dataset_id, "answer": "{}"}
    store_region = {
        s["store_id"]: s["region"] for s in ds.clean_stores
    }

    csv_path = tmp_path / "clean.csv"
    cols = [
        "order_id", "store_id", "region", "month",
        "category", "price", "quantity",
    ]
    rows = sorted(ds.clean_orders, key=lambda r: r["order_id"])
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=cols, extrasaction="ignore",
    )
    writer.writeheader()
    for r in rows:
        row = {c: r[c] for c in cols if c != "region"}
        row["region"] = store_region.get(r["store_id"], "Unknown")
        writer.writerow(row)
    csv_path.write_text(buf.getvalue())

    out = ScorerOutput(reply="", files={"clean.csv": csv_path})
    verdict = clean_scorer(item, out)
    assert verdict.score == 1.0, (
        f"expected 1.0, got {verdict.score}: {verdict.prediction}"
    )


def test_clean_scorer_no_file():
    from refactory_packages.sales_v1.tasks import clean_scorer

    out = ScorerOutput(reply="", files={})
    verdict = clean_scorer(
        {"id": "train_000", "answer": "{}"}, out,
    )
    assert verdict.score == 0.0
    assert "no clean.csv" in verdict.prediction


def test_find_effect_scorer_correct(tmp_path: Path):
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_summary, compute_true_effect,
        find_strongest_effect,
    )
    from refactory_packages.sales_v1.tasks import find_effect_scorer

    ds = generate_one(1000, "train_000")
    true_summary = compute_true_summary(ds)
    local = find_strongest_effect(true_summary)
    item = {
        "id": ds.dataset_id,
        "summary_json": json.dumps(true_summary),
        "answer": json.dumps({
            "region": ds.true_effect["region"],
            "month": ds.true_effect["month"],
            "effect_pct": ds.spec.effect_pct,
            "decoy_region": ds.decoy["region"],
            "decoy_month": ds.decoy["month"],
        }),
    }
    effect_path = tmp_path / "effect.json"
    effect_path.write_text(json.dumps({
        "region": local["region"],
        "month": local["month"],
        "effect_pct": local["effect_pct"],
        "decoy_reported": False,
    }))

    out = ScorerOutput(
        reply="", files={"effect.json": effect_path},
    )
    verdict = find_effect_scorer(item, out)
    assert verdict.score == 1.0, (
        f"expected 1.0, got {verdict.score}: {verdict.prediction}"
    )


def test_find_effect_scorer_wrong_region(tmp_path: Path):
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_summary,
    )
    from refactory_packages.sales_v1.tasks import find_effect_scorer

    ds = generate_one(1000, "train_000")
    item = {
        "id": ds.dataset_id,
        "summary_json": json.dumps(compute_true_summary(ds)),
        "answer": json.dumps({
            "region": ds.true_effect["region"],
            "month": ds.true_effect["month"],
            "effect_pct": ds.spec.effect_pct,
            "decoy_region": ds.decoy["region"],
            "decoy_month": ds.decoy["month"],
        }),
    }
    effect_path = tmp_path / "effect.json"
    effect_path.write_text(json.dumps({
        "region": "WRONG",
        "month": ds.true_effect["month"],
        "effect_pct": ds.spec.effect_pct,
        "decoy_reported": False,
    }))
    out = ScorerOutput(
        reply="", files={"effect.json": effect_path},
    )
    verdict = find_effect_scorer(item, out)
    assert verdict.score < 1.0


def test_report_scorer_all_elements(tmp_path: Path):
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_effect,
    )
    from refactory_packages.sales_v1.tasks import report_scorer

    ds = generate_one(1000, "train_000")
    effect = compute_true_effect(ds)
    item = {
        "id": ds.dataset_id,
        "effect_json": json.dumps(effect),
        "answer": json.dumps(effect),
    }

    report_path = tmp_path / "report.md"
    pct = effect.get("effect_pct", 0.0)
    ci_lo = effect.get("ci_lo", 0.0)
    ci_hi = effect.get("ci_hi", 0.0)
    report_path.write_text(
        f"# Sales Analysis Findings\n\n"
        f"Region: {effect['region']}\n"
        f"Month: {effect['month']}\n"
        f"Effect size: {round(pct * 100, 1)}%\n"
        f"CI: [{ci_lo:.4f}, {ci_hi:.4f}]\n"
    )
    out = ScorerOutput(
        reply="", files={"report.md": report_path},
    )
    verdict = report_scorer(item, out)
    assert verdict.score >= 0.8, (
        f"expected >= 0.8, got {verdict.score}: "
        f"{verdict.prediction}"
    )


# ── test-split sealing ──────────────────────────────────────────────────


def test_test_split_ground_truth_not_in_inputs():
    from refactory_packages.sales_v1.tasks import CleanTask

    task = CleanTask()
    for inst in task.instances():
        item = {"id": inst.id, **inst.metadata}
        visible = node_item(item, task)
        assert "answer" not in visible
        assert "clean_orders" not in str(visible)


def test_find_effect_inputs_no_ground_truth():
    from refactory_packages.sales_v1.tasks import FindEffectTask

    task = FindEffectTask()
    for inst in task.instances():
        item = {"id": inst.id, **inst.metadata}
        visible = node_item(item, task)
        assert "answer" not in visible
        assert "decoy_region" not in str(visible)


# ── mode validation ─────────────────────────────────────────────────────


def test_clean_mode_validates():
    from refactory_packages.sales_v1.clean_mode import Clean

    mode = Clean()
    errors = nn.validate_state(mode.state_dict())
    assert not errors, errors


def test_summarize_mode_validates():
    from refactory_packages.sales_v1.summarize_mode import Summarize

    mode = Summarize()
    errors = nn.validate_state(mode.state_dict())
    assert not errors, errors


def test_find_effect_mode_validates():
    from refactory_packages.sales_v1.find_effect_mode import (
        FindEffect,
    )

    mode = FindEffect()
    errors = nn.validate_state(mode.state_dict())
    assert not errors, errors


def test_report_mode_validates():
    from refactory_packages.sales_v1.report_mode import Report

    mode = Report()
    errors = nn.validate_state(mode.state_dict())
    assert not errors, errors


def test_pipeline_flat_mode_validates():
    from refactory_packages.sales_v1.pipeline_flat_mode import (
        PipelineFlat,
    )

    mode = PipelineFlat()
    errors = nn.validate_state(mode.state_dict())
    assert not errors, errors


# ── ports ───────────────────────────────────────────────────────────────


def test_clean_mode_ports():
    from refactory_packages.sales_v1.clean_mode import Clean

    mode = Clean()
    ports = mode.ports()
    assert len(ports) == 1
    assert ports[0].name == "clean_csv"
    assert ports[0].path == "clean.csv"


def test_summarize_mode_ports():
    from refactory_packages.sales_v1.summarize_mode import Summarize

    mode = Summarize()
    ports = mode.ports()
    assert len(ports) == 1
    assert ports[0].name == "summary_csv"
    assert ports[0].path == "summary.csv"


def test_find_effect_mode_ports():
    from refactory_packages.sales_v1.find_effect_mode import (
        FindEffect,
    )

    mode = FindEffect()
    ports = mode.ports()
    assert len(ports) == 1
    assert ports[0].name == "effect_json"
    assert ports[0].path == "effect.json"


def test_report_mode_ports():
    from refactory_packages.sales_v1.report_mode import Report

    mode = Report()
    ports = mode.ports()
    assert len(ports) == 1
    assert ports[0].name == "report_md"
    assert ports[0].path == "report.md"


def test_pipeline_flat_ports():
    from refactory_packages.sales_v1.pipeline_flat_mode import (
        PipelineFlat,
    )

    mode = PipelineFlat()
    ports = mode.ports()
    assert len(ports) == 4
    names = {p.name for p in ports}
    assert names == {
        "clean_csv", "summary_csv", "effect_json", "report_md",
    }


# ── ops: code steps ─────────────────────────────────────────────────────


class _FakeCtx:
    """Minimal context for testing ops without the walker."""

    def __init__(
        self,
        item: dict[str, Any] | None = None,
        facts: dict[str, Any] | None = None,
    ) -> None:
        self._item = item or {}
        self.facts: dict[str, Any] = dict(facts or {})
        self.written_files: dict[str, str] = {}
        self.written_json: dict[str, Any] = {}

    def read_json(self, path: str, default: Any = None) -> Any:
        if path in self.written_json:
            return copy.deepcopy(self.written_json[path])
        return self._item

    def write_text(self, path: str, content: str) -> None:
        self.written_files[path] = content

    def write_json(self, path: str, data: Any) -> None:
        self.written_json[path] = data


def test_clean_detect_finds_issues():
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import clean_detect

    ds = generate_one(1000, "ops_test")
    ctx = _FakeCtx()
    ctx.written_json["dirty_orders.json"] = ds.dirty_orders
    ctx.written_json["dirty_stores.json"] = ds.dirty_stores
    result = clean_detect(ctx)
    assert result["n_issues"] > 0
    compact = json.loads(result["issues_json"])
    types_found = {i["type"] for i in compact}
    assert "exact_duplicates" in types_found or "high_price" in types_found


def test_clean_apply_uses_model_decisions():
    """clean_apply with correct decisions produces clean output."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_correct_decisions,
    )
    from refactory_packages.sales_v1.ops import clean_apply

    ds = generate_one(1000, "ops_test")
    decisions = compute_correct_decisions(ds)["clean"]
    model_decisions = []

    for d in decisions["duplicates"]:
        model_decisions.append(d)
    for d in decisions["legitimate_repeats"]:
        model_decisions.append(d)
    for d in decisions["cents_fixes"]:
        model_decisions.append(d)
    for d in decisions["premium_keeps"]:
        model_decisions.append(d)
    for sidx, correct in decisions["typo_fixes"].items():
        model_decisions.append({
            "store_row": int(sidx),
            "correct_region": correct,
        })
    for sidx, correct in decisions["wrong_region_fixes"].items():
        model_decisions.append({
            "store_row": int(sidx),
            "correct_region": correct,
        })

    ctx = _FakeCtx(facts={
        "fix_decisions": json.dumps(model_decisions),
    })
    ctx.written_json["dirty_orders.json"] = ds.dirty_orders
    ctx.written_json["dirty_stores.json"] = ds.dirty_stores
    result = clean_apply(ctx)
    assert result["clean_rows"] > 0
    assert "clean.csv" in ctx.written_files


def test_clean_apply_empty_decisions_degrades():
    """clean_apply with empty decisions produces wrong output."""
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import clean_apply

    ds = generate_one(1000, "ops_empty")
    ctx = _FakeCtx(facts={"fix_decisions": "[]"})
    ctx.written_json["dirty_orders.json"] = ds.dirty_orders
    ctx.written_json["dirty_stores.json"] = ds.dirty_stores
    result = clean_apply(ctx)
    # With no decisions: no duplicates removed, no prices fixed
    assert result["clean_rows"] > len(ds.clean_orders)


def test_summarize_aggregate_uses_model_choice():
    """summarize_aggregate with correct breakdowns produces groups."""
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import summarize_aggregate

    ds = generate_one(1000, "ops_test")
    ctx = _FakeCtx(facts={
        "breakdown_choice": json.dumps({
            "breakdowns": ["region_month_promo"],
        }),
    })
    ctx.written_json["clean_orders.json"] = ds.clean_orders
    ctx.written_json["clean_stores.json"] = ds.clean_stores
    ctx.written_json["promotions.json"] = ds.promotions
    result = summarize_aggregate(ctx)
    rows = json.loads(result["summary_json"])
    assert all(
        "region" in r and "month" in r for r in rows
    )
    assert result["n_groups"] > 10


def test_summarize_aggregate_empty_choice_degrades():
    """With empty breakdowns, all data collapses to one group."""
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import summarize_aggregate

    ds = generate_one(1000, "ops_empty")
    ctx = _FakeCtx(facts={"breakdown_choice": "{}"})
    ctx.written_json["clean_orders.json"] = ds.clean_orders
    ctx.written_json["clean_stores.json"] = ds.clean_stores
    ctx.written_json["promotions.json"] = ds.promotions
    result = summarize_aggregate(ctx)
    assert result["n_groups"] == 1


def test_find_effect_test_uses_model_candidates():
    """find_effect_test with right candidates finds the effect."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_summary,
    )
    from refactory_packages.sales_v1.ops import find_effect_test

    ds = generate_one(1000, "ops_test")
    summary = compute_true_summary(ds)
    ctx = _FakeCtx(facts={
        "summary_json": json.dumps(summary),
        "candidate_effects": json.dumps([
            {
                "region": ds.true_effect["region"],
                "month": ds.true_effect["month"],
            },
        ]),
    })
    result = find_effect_test(ctx)
    assert result["n_candidates"] > 0
    candidates = json.loads(result["candidates_json"])
    assert any(
        c["region"] == ds.true_effect["region"]
        and c["month"] == ds.true_effect["month"]
        for c in candidates
    )


def test_find_effect_test_empty_candidates_returns_nothing():
    """With empty candidates, nothing is tested."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_summary,
    )
    from refactory_packages.sales_v1.ops import find_effect_test

    ds = generate_one(1000, "ops_empty")
    summary = compute_true_summary(ds)
    ctx = _FakeCtx(facts={
        "summary_json": json.dumps(summary),
        "candidate_effects": "[]",
    })
    result = find_effect_test(ctx)
    assert result["n_candidates"] == 0


# ── model-matters mutation tests ────────────────────────────────────────


def _build_clean_decisions(decisions: dict, *, skip_region: bool = False) -> list:
    """Build the fix_decisions list from compute_correct_decisions output."""
    result: list[dict] = []
    for d in decisions["duplicates"]:
        result.append(d)
    for d in decisions["legitimate_repeats"]:
        result.append(d)
    for d in decisions["cents_fixes"]:
        result.append(d)
    for d in decisions["premium_keeps"]:
        result.append(d)
    if not skip_region:
        for sidx, correct in decisions["typo_fixes"].items():
            result.append({
                "store_row": int(sidx),
                "correct_region": correct,
            })
        for sidx, correct in decisions["wrong_region_fixes"].items():
            result.append({
                "store_row": int(sidx),
                "correct_region": correct,
            })
    return result


def test_clean_model_matters(tmp_path: Path):
    """Three levels: right > no-region-fixes > empty, gap ≥ 0.05."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_correct_decisions,
    )
    from refactory_packages.sales_v1.ops import clean_apply
    from refactory_packages.sales_v1.tasks import clean_scorer

    ds = generate_one(1000, "train_000")
    decisions = compute_correct_decisions(ds)["clean"]
    item = {"id": ds.dataset_id, "answer": "{}"}

    def _score(decs: list) -> float:
        ctx = _FakeCtx(facts={"fix_decisions": json.dumps(decs)})
        ctx.written_json["dirty_orders.json"] = ds.dirty_orders
        ctx.written_json["dirty_stores.json"] = ds.dirty_stores
        clean_apply(ctx)
        p = tmp_path / f"clean_{id(decs)}.csv"
        p.write_text(ctx.written_files["clean.csv"])
        v = clean_scorer(
            item, ScorerOutput(reply="", files={"clean.csv": p}),
        )
        return v.score

    right = _score(_build_clean_decisions(decisions))
    no_region = _score(
        _build_clean_decisions(decisions, skip_region=True),
    )
    empty = _score([])

    assert right > no_region > empty, (
        f"ordering failed: right={right}, "
        f"no_region={no_region}, empty={empty}"
    )
    assert right - no_region >= 0.05, (
        f"right-no_region={right - no_region:.4f} < 0.05 "
        f"(right={right}, no_region={no_region})"
    )


def test_summarize_model_matters(tmp_path: Path):
    """Three levels: right > dirty-stores > empty, gap ≥ 0.05.

    The scorer is local (truth from item inputs). Middle level feeds
    dirty stores to the OP while the item keeps clean stores, so the
    scorer detects the region errors in the aggregation.
    """
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import (
        summarize_aggregate, summarize_write,
    )
    from refactory_packages.sales_v1.tasks import summarize_scorer

    ds = generate_one(1000, "train_000")
    item = {
        "id": ds.dataset_id,
        "clean_orders_json": json.dumps(ds.clean_orders),
        "clean_stores_json": json.dumps(ds.clean_stores),
        "answer": json.dumps({
            "effect_region": ds.true_effect["region"],
            "effect_month": ds.true_effect["month"],
        }),
    }
    right_choice = json.dumps({
        "breakdowns": ["region_month_promo"],
    })

    def _score(stores: list, choice: str) -> float:
        ctx = _FakeCtx(facts={"breakdown_choice": choice})
        ctx.written_json["clean_orders.json"] = ds.clean_orders
        ctx.written_json["clean_stores.json"] = stores
        ctx.written_json["promotions.json"] = ds.promotions
        agg = summarize_aggregate(ctx)
        ctx.facts["summary_json"] = agg["summary_json"]
        summarize_write(ctx)
        p = tmp_path / f"summary_{id(stores)}_{id(choice)}.csv"
        p.write_text(ctx.written_files["summary.csv"])
        v = summarize_scorer(
            item,
            ScorerOutput(reply="", files={"summary.csv": p}),
        )
        return v.score

    right = _score(ds.clean_stores, right_choice)
    dirty = _score(ds.dirty_stores, right_choice)
    empty = _score(ds.clean_stores, "{}")

    assert right > dirty > empty, (
        f"ordering failed: right={right}, "
        f"dirty={dirty}, empty={empty}"
    )
    assert right - dirty >= 0.05, (
        f"right-dirty={right - dirty:.4f} < 0.05 "
        f"(right={right}, dirty={dirty})"
    )


def test_find_effect_model_matters(tmp_path: Path):
    """Three levels: right > wrong-pct+decoy > empty, gap ≥ 0.05."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_summary, find_strongest_effect,
    )
    from refactory_packages.sales_v1.ops import find_effect_write
    from refactory_packages.sales_v1.tasks import find_effect_scorer

    ds = generate_one(1000, "train_000")
    true_summary = compute_true_summary(ds)
    local = find_strongest_effect(true_summary)
    item = {
        "id": ds.dataset_id,
        "summary_json": json.dumps(true_summary),
        "answer": json.dumps({
            "region": ds.true_effect["region"],
            "month": ds.true_effect["month"],
            "effect_pct": ds.spec.effect_pct,
            "decoy_region": ds.decoy["region"],
            "decoy_month": ds.decoy["month"],
        }),
    }

    def _score(selection: dict) -> float:
        ctx = _FakeCtx(facts={
            "effect_selection": json.dumps(selection),
        })
        find_effect_write(ctx)
        p = tmp_path / f"effect_{id(selection)}.json"
        p.write_text(json.dumps(ctx.written_json["effect.json"]))
        v = find_effect_scorer(
            item,
            ScorerOutput(reply="", files={"effect.json": p}),
        )
        return v.score

    right = _score({
        "region": local["region"],
        "month": local["month"],
        "effect_pct": local["effect_pct"],
        "decoy_reported": False,
    })
    partial = _score({
        "region": local["region"],
        "month": local["month"],
        "effect_pct": 0.99,
        "decoy_reported": True,
    })
    empty = _score({})

    assert right > partial > empty, (
        f"ordering failed: right={right}, "
        f"partial={partial}, empty={empty}"
    )
    assert right - partial >= 0.05, (
        f"right-partial={right - partial:.4f} < 0.05 "
        f"(right={right}, partial={partial})"
    )


def test_report_model_matters(tmp_path: Path):
    """Three levels: right > no-ci > empty, gap ≥ 0.05."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_effect,
    )
    from refactory_packages.sales_v1.ops import report_write
    from refactory_packages.sales_v1.tasks import report_scorer

    ds = generate_one(1000, "train_000")
    effect = compute_true_effect(ds)
    item = {
        "id": ds.dataset_id,
        "effect_json": json.dumps(effect),
        "answer": json.dumps(effect),
    }
    pct = effect.get("effect_pct", 0.0)
    ci_lo = effect.get("ci_lo", 0.0)
    ci_hi = effect.get("ci_hi", 0.0)

    def _score(text: str) -> float:
        ctx = _FakeCtx(facts={"report_text": text})
        report_write(ctx)
        p = tmp_path / f"report_{id(text)}.md"
        p.write_text(ctx.written_files["report.md"])
        v = report_scorer(
            item,
            ScorerOutput(reply="", files={"report.md": p}),
        )
        return v.score

    right = _score(
        f"# Findings\n\n"
        f"Region: {effect['region']}\n"
        f"Month: {effect['month']}\n"
        f"Effect: {round(pct * 100, 1)}%\n"
        f"CI: [{ci_lo:.4f}, {ci_hi:.4f}]\n"
    )
    no_ci = _score(
        f"# Findings\n\n"
        f"Region: {effect['region']}\n"
        f"Month: {effect['month']}\n"
    )
    empty = _score("")

    assert right > no_ci > empty, (
        f"ordering failed: right={right}, "
        f"no_ci={no_ci}, empty={empty}"
    )
    assert right - no_ci >= 0.05, (
        f"right-no_ci={right - no_ci:.4f} < 0.05 "
        f"(right={right}, no_ci={no_ci})"
    )


# ── chain locality ─────────────────────────────────────────────────────


def test_chain_summarize_local_isolates_error(tmp_path: Path):
    """Sabotaged clean drops clean's score but summarize's local score stays near 1."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_correct_decisions,
    )
    from refactory_packages.sales_v1.ops import (
        clean_apply, summarize_aggregate, summarize_write,
    )
    from refactory_packages.sales_v1.tasks import (
        clean_scorer, summarize_scorer,
    )

    ds = generate_one(1000, "train_000")
    decisions = compute_correct_decisions(ds)["clean"]
    sabotaged_decs = _build_clean_decisions(
        decisions, skip_region=True,
    )

    ctx = _FakeCtx(facts={
        "fix_decisions": json.dumps(sabotaged_decs),
    })
    ctx.written_json["dirty_orders.json"] = ds.dirty_orders
    ctx.written_json["dirty_stores.json"] = ds.dirty_stores
    clean_apply(ctx)
    clean_csv = ctx.written_files["clean.csv"]

    clean_path = tmp_path / "clean.csv"
    clean_path.write_text(clean_csv)
    clean_item = {"id": ds.dataset_id, "answer": "{}"}
    clean_v = clean_scorer(
        clean_item,
        ScorerOutput(reply="", files={"clean.csv": clean_path}),
    )

    reader = csv.DictReader(io.StringIO(clean_csv))
    sabotaged_orders = []
    for r in reader:
        sabotaged_orders.append({
            "order_id": int(r["order_id"]),
            "store_id": int(r["store_id"]),
            "month": int(r["month"]),
            "category": r["category"],
            "price": float(r["price"]),
            "quantity": int(r["quantity"]),
        })

    sabotaged_stores = [dict(s) for s in ds.dirty_stores]
    for d in sabotaged_decs:
        srow = d.get("store_row")
        cr = d.get("correct_region")
        if srow is not None and cr:
            sabotaged_stores[int(srow)]["region"] = cr

    sum_item = {
        "id": ds.dataset_id,
        "clean_orders_json": json.dumps(sabotaged_orders),
        "clean_stores_json": json.dumps(sabotaged_stores),
        "answer": "{}",
    }
    sum_ctx = _FakeCtx(facts={
        "breakdown_choice": json.dumps({
            "breakdowns": ["region_month_promo"],
        }),
    })
    sum_ctx.written_json["clean_orders.json"] = sabotaged_orders
    sum_ctx.written_json["clean_stores.json"] = sabotaged_stores
    sum_ctx.written_json["promotions.json"] = ds.promotions
    agg = summarize_aggregate(sum_ctx)
    sum_ctx.facts["summary_json"] = agg["summary_json"]
    summarize_write(sum_ctx)
    sum_path = tmp_path / "summary.csv"
    sum_path.write_text(sum_ctx.written_files["summary.csv"])
    sum_v = summarize_scorer(
        sum_item,
        ScorerOutput(reply="", files={"summary.csv": sum_path}),
    )

    assert clean_v.score < 0.9, (
        f"clean should be damaged: {clean_v.score}"
    )
    assert sum_v.score >= 0.95, (
        f"summarize local score should stay near 1: {sum_v.score}"
    )


# ── generator guarantees ───────────────────────────────────────────────


@pytest.mark.slow
def test_local_truth_equals_planted_all_datasets():
    """On every dataset, find_strongest_effect on clean data returns the planted effect."""
    from refactory_packages.sales_v1.generate import (
        all_datasets, compute_true_summary, find_strongest_effect,
    )

    for ds in all_datasets():
        summary = compute_true_summary(ds)
        local = find_strongest_effect(summary)
        assert local is not None, (
            f"{ds.dataset_id}: no significant effect found"
        )
        assert local["region"] == ds.true_effect["region"], (
            f"{ds.dataset_id}: region {local['region']} "
            f"!= planted {ds.true_effect['region']}"
        )
        assert local["month"] == ds.true_effect["month"], (
            f"{ds.dataset_id}: month {local['month']} "
            f"!= planted {ds.true_effect['month']}"
        )


@pytest.mark.slow
def test_answer_key_matches_measured_truth():
    """Answer key region, month, effect_pct, decoy equal measured values on final data."""
    from refactory_packages.sales_v1.generate import (
        all_datasets, compute_true_effect,
    )

    for ds in all_datasets():
        measured = compute_true_effect(ds)
        assert ds.true_effect["region"] == measured["region"], (
            f"{ds.dataset_id}: region"
        )
        assert ds.true_effect["month"] == measured["month"], (
            f"{ds.dataset_id}: month"
        )
        assert ds.true_effect["effect_pct"] == measured["effect_pct"], (
            f"{ds.dataset_id}: effect_pct "
            f"{ds.true_effect['effect_pct']} != {measured['effect_pct']}"
        )
        assert measured["detected"], (
            f"{ds.dataset_id}: effect not detectable, "
            f"ci_lo={measured.get('ci_lo', 0)}"
        )
        assert 0.14 <= measured["effect_pct"] <= 0.25, (
            f"{ds.dataset_id}: effect_pct {measured['effect_pct']} "
            f"outside 14-25% range"
        )


@pytest.mark.slow
def test_lazy_equals_eager():
    """Disk-cached (lazy) datasets are identical to freshly generated ones."""
    from refactory_packages.sales_v1.generate import (
        all_seed_ids, generate_one, _DATASET_CACHE,
    )

    eager = {}
    for seed, did in all_seed_ids():
        ds = generate_one(seed, did)
        eager[seed] = ds

    _DATASET_CACHE.clear()

    for seed, did in all_seed_ids():
        cached = generate_one(seed, did)
        orig = eager[seed]
        assert cached.dirty_orders == orig.dirty_orders, (
            f"seed {seed}: dirty_orders differ"
        )
        assert cached.clean_orders == orig.clean_orders, (
            f"seed {seed}: clean_orders differ"
        )
        assert cached.dirty_stores == orig.dirty_stores, (
            f"seed {seed}: dirty_stores differ"
        )
        assert cached.clean_stores == orig.clean_stores, (
            f"seed {seed}: clean_stores differ"
        )
        assert cached.promotions == orig.promotions, (
            f"seed {seed}: promotions differ"
        )
        assert cached.true_effect == orig.true_effect, (
            f"seed {seed}: true_effect differ"
        )
        assert cached.decoy == orig.decoy, (
            f"seed {seed}: decoy differ"
        )


# ── flat-vs-chain parity ──────────────────────────────────────────────


def test_flat_matches_chain_prompts_and_knobs():
    """Pipeline flat uses the same prompts and knob defaults as the four chain stages."""
    from refactory_packages.sales_v1.clean_mode import Clean
    from refactory_packages.sales_v1.find_effect_mode import FindEffect
    from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat
    from refactory_packages.sales_v1.report_mode import Report
    from refactory_packages.sales_v1.summarize_mode import Summarize

    flat_knobs = PipelineFlat.declare()
    chain_knobs = {
        **Clean.declare(),
        **Summarize.declare(),
        **FindEffect.declare(),
        **Report.declare(),
    }

    shared = set(flat_knobs) & set(chain_knobs)
    for name in sorted(shared):
        assert flat_knobs[name].default == chain_knobs[name].default, (
            f"knob {name!r} default differs: "
            f"flat={flat_knobs[name].default!r} vs chain={chain_knobs[name].default!r}"
        )

    flat_graph = PipelineFlat().build()
    chain_templates = {}
    for cls, node_name in [
        (Clean, "decide"),
        (Summarize, "choose"),
        (FindEffect, "propose"),
        (FindEffect, "select"),
        (Report, "write_report"),
    ]:
        g = cls().build()
        chain_templates[node_name] = g.nodes[node_name].prompt_template

    flat_map = {
        "decide": "clean_decide",
        "choose": "summarize_choose",
        "propose": "effect_propose",
        "select": "effect_select",
        "write_report": "report_agent",
    }
    for chain_name, flat_name in flat_map.items():
        assert flat_graph.nodes[flat_name].prompt_template == chain_templates[chain_name], (
            f"prompt template {chain_name}/{flat_name} differs"
        )


# ── package ─────────────────────────────────────────────────────────────


def test_package_loads():
    from refactory_packages.sales_v1 import PACKAGE

    assert PACKAGE.name == "sales_v1"
    assert len(PACKAGE.modes) == 6
    names = {m.name for m in PACKAGE.modes}
    assert names == {
        "clean", "summarize", "find_effect",
        "report", "pipeline_flat", "sales_chain",
    }


def test_package_ids():
    from refactory_packages.sales_v1 import PACKAGE

    ids = PACKAGE.ids()
    assert "sales_v1/clean" in ids
    assert "sales_v1/pipeline_flat" in ids
    assert "sales_v1/sales_chain" in ids


# ── agent node properties ──────────────────────────────────────────────


def test_agent_nodes_have_tool_policy_none():
    from refactory_packages.sales_v1.clean_mode import Clean
    from refactory_packages.sales_v1.find_effect_mode import (
        FindEffect,
    )
    from refactory_packages.sales_v1.report_mode import Report
    from refactory_packages.sales_v1.summarize_mode import Summarize

    for cls, node_name in [
        (Clean, "decide"),
        (Summarize, "choose"),
        (FindEffect, "propose"),
        (FindEffect, "select"),
        (Report, "write_report"),
    ]:
        mode = cls()
        graph = mode.build()
        node = graph.nodes[node_name]
        assert node.tool_policy == "none", (
            f"{cls.name}/{node_name}"
        )


# ── walker end-to-end (stubbed model) ──────────────────────────────────


class _FakeModel:
    def __init__(
        self,
        answer: str = "[]",
        answers: dict[str, str] | None = None,
    ) -> None:
        self.answer = answer
        self._answers = answers or {}

    def complete(
        self, prompt: str, *, system: str = "", **kwargs: Any,
    ) -> str:
        for key, val in self._answers.items():
            if key in prompt:
                return val
        return self.answer

    def with_tool_policy(self, policy: Any) -> "_FakeModel":
        return self


def test_clean_walker_runs(tmp_path: Path):
    from refactory_packages.sales_v1.clean_mode import Clean

    mode = Clean()
    model = _FakeModel("[]")
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error


def test_summarize_walker_runs(tmp_path: Path):
    from refactory_packages.sales_v1.summarize_mode import Summarize

    mode = Summarize()
    model = _FakeModel(
        '{"breakdowns": ["region_month_promo"]}',
    )
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error


def test_find_effect_walker_runs(tmp_path: Path):
    from refactory_packages.sales_v1.find_effect_mode import (
        FindEffect,
    )

    mode = FindEffect()
    model = _FakeModel(answers={
        "Summary data:": '[{"region": "North East", "month": 10}]',
        "Test results:": (
            '{"region": "North East", "month": 10,'
            ' "effect_pct": 0.2, "decoy_reported": false}'
        ),
    })
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error


def test_report_walker_runs(tmp_path: Path):
    from refactory_packages.sales_v1.report_mode import Report

    mode = Report()
    model = _FakeModel("# Report\n\nNo findings.")
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error


# ── task-check tests ──────────────────────────────────────────────────


_TASK_REFS = [
    "refactory_packages.sales_v1.tasks:CleanTask",
    "refactory_packages.sales_v1.tasks:SummarizeTask",
    "refactory_packages.sales_v1.tasks:FindEffectTask",
    "refactory_packages.sales_v1.tasks:ReportTask",
    "refactory_packages.sales_v1.tasks:PipelineFlatTask",
]


@pytest.mark.slow
@pytest.mark.parametrize("task_ref", _TASK_REFS, ids=[
    r.split(":")[-1] for r in _TASK_REFS
])
def test_task_check_passes(task_ref: str):
    from refactory_dsh.task_check import run_checks

    report = run_checks(task_ref, items_limit=2)
    for check in report.checks:
        assert check.status in ("PASS", "SKIP", "WARN"), (
            f"{check.name}: {check.status} — {check.message}"
        )
    assert report.exit_code == 0, report.render()


# ── regression: recorded find_effect parse ────────────────────────────

# Recorded model response from val_000: prose with embedded JSON.
# On the old code, startswith("[") check failed → candidates_json="[]".
_RECORDED_PROPOSE = (
    "\n\nLooking at the data, I need to identify region/month combinations "
    "where a promotion was active and revenue deviates notably from that "
    "region's baseline (median/mean of non-promo months).\n\n"
    "**Analysis by region:**\n\n"
    "**North East** — Month 10 (Promo_1): 40,436 — nearly 2× the mean.\n\n"
    "**South East** — Month 11 (Promo_3): 43,443 — ~66% above mean.\n\n"
    "**Conclusion:**\n\n"
    "```json\n"
    '[\n  {"region": "North East", "month": 10},\n'
    '  {"region": "South East", "month": 11}\n'
    "]\n```\n"
)


def test_find_effect_parse_recorded_prose():
    """Recorded prose response must be parsed to a JSON array of candidates."""
    from refactory_packages.sales_v1.ops import _extract_json_array

    candidates = _extract_json_array(_RECORDED_PROPOSE)
    assert len(candidates) == 2
    assert candidates[0] == {"region": "North East", "month": 10}
    assert candidates[1] == {"region": "South East", "month": 11}


def test_find_effect_recorded_north_east_10():
    """Recorded val_000 propose response through find_effect_test finds North East, 10."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_summary,
    )
    from refactory_packages.sales_v1.ops import find_effect_test

    ds = generate_one(2000, "val_000")
    summary = compute_true_summary(ds)
    assert ds.true_effect["region"] == "North East"
    assert ds.true_effect["month"] == 10

    ctx = _FakeCtx(facts={
        "summary_json": json.dumps(summary),
        "candidate_effects": _RECORDED_PROPOSE,
    })
    result = find_effect_test(ctx)
    assert result["n_candidates"] > 0
    candidates = json.loads(result["candidates_json"])
    north_east = [
        c for c in candidates
        if c["region"] == "North East" and c["month"] == 10
    ]
    assert len(north_east) == 1, f"expected North East/10 in {candidates}"
    assert north_east[0]["effect_pct"] > 0, (
        f"North East/10 should have positive effect: {north_east[0]}"
    )


# ── file declaration enforcement ───────────────────────────────────────


def test_walker_enforces_declared_files(tmp_path: Path):
    """All modes run with enforce_writes on; ops only touch declared files."""
    from refactory_packages.sales_v1.clean_mode import Clean
    from refactory_packages.sales_v1.find_effect_mode import FindEffect
    from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat
    from refactory_packages.sales_v1.summarize_mode import Summarize

    _all_answers = {
        "Issues found:": "[]",
        "Question:": '{"breakdowns": ["region_month_promo"]}',
        "Summary data:": '[{"region": "North East", "month": 10}]',
        "Test results:": (
            '{"region": "North East", "month": 10,'
            ' "effect_pct": 0.2, "decoy_reported": false}'
        ),
        "Effect analysis": "# Report\n\nNo findings.",
    }
    for cls in [Clean, Summarize, FindEffect, PipelineFlat]:
        mode = cls()
        model = _FakeModel(answers=_all_answers)
        d = tmp_path / cls.name
        result = mode.evaluate(d, model=model)
        assert result.exit_ok, f"{cls.name}: {result.error}"


# ── item sizes ─────────────────────────────────────────────────────────


def test_item_sizes_small():
    """Task items carry only id/seed/dataset_id/question, not full datasets."""
    from refactory_dsh.task import node_item, record_metadata
    from refactory_packages.sales_v1.tasks import PipelineFlatTask

    task = PipelineFlatTask()
    items = list(task.instances())
    item = {"id": items[0].id, **items[0].metadata}
    visible = node_item(item, task)
    assert "dirty_orders_json" not in visible
    assert len(json.dumps(visible)) < 1000, "node-visible item should be < 1 KB"
    meta = record_metadata(item, task)
    assert "dirty_orders_json" not in meta
    total = len(json.dumps([
        {"id": it.id, "score": 0.5, "metadata": record_metadata(
            {"id": it.id, **it.metadata}, task)}
        for it in items[:12]
    ]))
    assert total < 10_000, f"12 item_scores records = {total} bytes, should be < 10 KB"
