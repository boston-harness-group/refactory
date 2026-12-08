"""Tests for the sales_v1 benchmark package."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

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


def test_split_counts():
    from refactory_packages.sales_v1.generate import (
        train_datasets, val_datasets, test_datasets,
    )

    assert len(train_datasets()) == 24
    assert len(val_datasets()) == 12
    assert len(test_datasets()) == 12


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

    csv_path = tmp_path / "clean.csv"
    cols = [
        "order_id", "store_id", "month",
        "category", "price", "quantity",
    ]
    rows = sorted(ds.clean_orders, key=lambda r: r["order_id"])
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=cols, extrasaction="ignore",
    )
    writer.writeheader()
    for r in rows:
        writer.writerow({c: r[c] for c in cols})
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
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.tasks import find_effect_scorer

    ds = generate_one(1000, "train_000")
    item = {
        "id": ds.dataset_id,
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
        "region": ds.true_effect["region"],
        "month": ds.true_effect["month"],
        "effect_pct": ds.spec.effect_pct,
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
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.tasks import find_effect_scorer

    ds = generate_one(1000, "train_000")
    item = {
        "id": ds.dataset_id,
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
    item = {"id": ds.dataset_id, "answer": json.dumps(effect)}

    report_path = tmp_path / "report.md"
    pct = effect.get("effect_pct", 0.0)
    report_path.write_text(
        f"# Sales Analysis Findings\n\n"
        f"Region: {effect['region']}\n"
        f"Month: {effect['month']}\n"
        f"Effect size: {round(pct * 100, 1)}%\n"
    )
    out = ScorerOutput(
        reply="", files={"report.md": report_path},
    )
    verdict = report_scorer(item, out)
    assert verdict.score >= 0.75, (
        f"expected >= 0.75, got {verdict.score}: "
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
        return self._item

    def write_text(self, path: str, content: str) -> None:
        self.written_files[path] = content

    def write_json(self, path: str, data: Any) -> None:
        self.written_json[path] = data


def test_clean_detect_finds_issues():
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import clean_detect

    ds = generate_one(1000, "ops_test")
    ctx = _FakeCtx(facts={
        "dirty_orders_json": json.dumps(ds.dirty_orders),
        "dirty_stores_json": json.dumps(ds.dirty_stores),
    })
    result = clean_detect(ctx)
    assert result["n_issues"] > 0
    issues = json.loads(result["issues_json"])
    types_found = {i["type"] for i in issues}
    assert "potential_duplicate" in types_found
    assert "high_price" in types_found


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
        "dirty_orders_json": json.dumps(ds.dirty_orders),
        "dirty_stores_json": json.dumps(ds.dirty_stores),
        "fix_decisions": json.dumps(model_decisions),
    })
    result = clean_apply(ctx)
    assert result["clean_rows"] > 0
    assert "clean.csv" in ctx.written_files


def test_clean_apply_empty_decisions_degrades():
    """clean_apply with empty decisions produces wrong output."""
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import clean_apply

    ds = generate_one(1000, "ops_empty")
    ctx = _FakeCtx(facts={
        "dirty_orders_json": json.dumps(ds.dirty_orders),
        "dirty_stores_json": json.dumps(ds.dirty_stores),
        "fix_decisions": "[]",
    })
    result = clean_apply(ctx)
    # With no decisions: no duplicates removed, no prices fixed
    assert result["clean_rows"] > len(ds.clean_orders)


def test_summarize_aggregate_uses_model_choice():
    """summarize_aggregate with correct breakdowns produces groups."""
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import summarize_aggregate

    ds = generate_one(1000, "ops_test")
    ctx = _FakeCtx(facts={
        "clean_orders_json": json.dumps(ds.clean_orders),
        "clean_stores_json": json.dumps(ds.clean_stores),
        "promotions_json": json.dumps(ds.promotions),
        "breakdown_choice": json.dumps({
            "breakdowns": ["region_month_promo"],
        }),
    })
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
    ctx = _FakeCtx(facts={
        "clean_orders_json": json.dumps(ds.clean_orders),
        "clean_stores_json": json.dumps(ds.clean_stores),
        "promotions_json": json.dumps(ds.promotions),
        "breakdown_choice": "{}",
    })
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


def test_clean_model_matters(tmp_path: Path):
    """Right decisions → high score; empty decisions → score drops ≥ 0.3."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_correct_decisions,
    )
    from refactory_packages.sales_v1.ops import clean_apply
    from refactory_packages.sales_v1.tasks import clean_scorer

    ds = generate_one(1000, "train_000")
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

    # Good decisions
    good_ctx = _FakeCtx(facts={
        "dirty_orders_json": json.dumps(ds.dirty_orders),
        "dirty_stores_json": json.dumps(ds.dirty_stores),
        "fix_decisions": json.dumps(model_decisions),
    })
    clean_apply(good_ctx)
    good_csv = tmp_path / "good_clean.csv"
    good_csv.write_text(good_ctx.written_files["clean.csv"])
    item = {"id": ds.dataset_id, "answer": "{}"}
    good_verdict = clean_scorer(
        item, ScorerOutput(reply="", files={"clean.csv": good_csv}),
    )

    # Empty decisions
    bad_ctx = _FakeCtx(facts={
        "dirty_orders_json": json.dumps(ds.dirty_orders),
        "dirty_stores_json": json.dumps(ds.dirty_stores),
        "fix_decisions": "[]",
    })
    clean_apply(bad_ctx)
    bad_csv = tmp_path / "bad_clean.csv"
    bad_csv.write_text(bad_ctx.written_files["clean.csv"])
    bad_verdict = clean_scorer(
        item, ScorerOutput(reply="", files={"clean.csv": bad_csv}),
    )

    assert good_verdict.score >= 0.85, (
        f"good decisions score {good_verdict.score} < 0.85"
    )
    assert good_verdict.score - bad_verdict.score >= 0.3, (
        f"score drop {good_verdict.score - bad_verdict.score} < 0.3 "
        f"(good={good_verdict.score}, bad={bad_verdict.score})"
    )


def test_summarize_model_matters(tmp_path: Path):
    """Right breakdowns → high score; empty → score drops ≥ 0.3."""
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import (
        summarize_aggregate, summarize_write,
    )
    from refactory_packages.sales_v1.tasks import summarize_scorer

    ds = generate_one(1000, "train_000")
    item = {
        "id": ds.dataset_id,
        "answer": json.dumps({
            "effect_region": ds.true_effect["region"],
            "effect_month": ds.true_effect["month"],
        }),
    }
    base_facts = {
        "clean_orders_json": json.dumps(ds.clean_orders),
        "clean_stores_json": json.dumps(ds.clean_stores),
        "promotions_json": json.dumps(ds.promotions),
    }

    # Good choice
    good_ctx = _FakeCtx(facts={
        **base_facts,
        "breakdown_choice": json.dumps({
            "breakdowns": ["region_month_promo"],
        }),
    })
    agg_result = summarize_aggregate(good_ctx)
    good_ctx.facts["summary_json"] = agg_result["summary_json"]
    summarize_write(good_ctx)
    good_csv = tmp_path / "good_summary.csv"
    good_csv.write_text(good_ctx.written_files["summary.csv"])
    good_verdict = summarize_scorer(
        item,
        ScorerOutput(reply="", files={"summary.csv": good_csv}),
    )

    # Empty choice
    bad_ctx = _FakeCtx(facts={**base_facts, "breakdown_choice": "{}"})
    agg_bad = summarize_aggregate(bad_ctx)
    bad_ctx.facts["summary_json"] = agg_bad["summary_json"]
    summarize_write(bad_ctx)
    bad_csv = tmp_path / "bad_summary.csv"
    bad_csv.write_text(bad_ctx.written_files["summary.csv"])
    bad_verdict = summarize_scorer(
        item,
        ScorerOutput(reply="", files={"summary.csv": bad_csv}),
    )

    assert good_verdict.score >= 0.8, (
        f"good score {good_verdict.score} < 0.8"
    )
    assert good_verdict.score - bad_verdict.score >= 0.3, (
        f"score drop {good_verdict.score - bad_verdict.score} < 0.3 "
        f"(good={good_verdict.score}, bad={bad_verdict.score})"
    )


def test_find_effect_model_matters(tmp_path: Path):
    """Right selection → score 1.0; empty → score 0.0."""
    from refactory_packages.sales_v1.generate import generate_one
    from refactory_packages.sales_v1.ops import find_effect_write
    from refactory_packages.sales_v1.tasks import find_effect_scorer

    ds = generate_one(1000, "train_000")
    answer = {
        "region": ds.true_effect["region"],
        "month": ds.true_effect["month"],
        "effect_pct": ds.spec.effect_pct,
        "decoy_region": ds.decoy["region"],
        "decoy_month": ds.decoy["month"],
    }
    item = {
        "id": ds.dataset_id,
        "answer": json.dumps(answer),
    }

    # Good selection
    good_sel = json.dumps({
        "region": ds.true_effect["region"],
        "month": ds.true_effect["month"],
        "effect_pct": ds.spec.effect_pct,
        "decoy_reported": False,
    })
    good_ctx = _FakeCtx(facts={"effect_selection": good_sel})
    find_effect_write(good_ctx)
    good_path = tmp_path / "good_effect.json"
    good_path.write_text(
        json.dumps(good_ctx.written_json["effect.json"]),
    )
    good_verdict = find_effect_scorer(
        item,
        ScorerOutput(
            reply="", files={"effect.json": good_path},
        ),
    )

    # Empty selection
    bad_ctx = _FakeCtx(facts={"effect_selection": "{}"})
    find_effect_write(bad_ctx)
    bad_path = tmp_path / "bad_effect.json"
    bad_path.write_text(
        json.dumps(bad_ctx.written_json["effect.json"]),
    )
    bad_verdict = find_effect_scorer(
        item,
        ScorerOutput(
            reply="", files={"effect.json": bad_path},
        ),
    )

    assert good_verdict.score == 1.0, (
        f"good score {good_verdict.score}"
    )
    assert good_verdict.score - bad_verdict.score >= 0.3, (
        f"score drop {good_verdict.score - bad_verdict.score} < 0.3"
    )


def test_report_model_matters(tmp_path: Path):
    """Good report → score ≥ 0.75; empty → score 0.0."""
    from refactory_packages.sales_v1.generate import (
        generate_one, compute_true_effect,
    )
    from refactory_packages.sales_v1.ops import report_write
    from refactory_packages.sales_v1.tasks import report_scorer

    ds = generate_one(1000, "train_000")
    effect = compute_true_effect(ds)
    item = {"id": ds.dataset_id, "answer": json.dumps(effect)}
    pct = effect.get("effect_pct", 0.0)

    # Good report
    good_text = (
        f"# Findings\n\n"
        f"Region: {effect['region']}\n"
        f"Month: {effect['month']}\n"
        f"Effect: {round(pct * 100, 1)}%\n"
    )
    good_ctx = _FakeCtx(facts={"report_text": good_text})
    report_write(good_ctx)
    good_path = tmp_path / "good_report.md"
    good_path.write_text(good_ctx.written_files["report.md"])
    good_verdict = report_scorer(
        item,
        ScorerOutput(
            reply="", files={"report.md": good_path},
        ),
    )

    # Empty report
    bad_ctx = _FakeCtx(facts={"report_text": ""})
    report_write(bad_ctx)
    bad_path = tmp_path / "bad_report.md"
    bad_path.write_text(bad_ctx.written_files["report.md"])
    bad_verdict = report_scorer(
        item,
        ScorerOutput(
            reply="", files={"report.md": bad_path},
        ),
    )

    assert good_verdict.score >= 0.75, (
        f"good score {good_verdict.score}"
    )
    assert good_verdict.score - bad_verdict.score >= 0.3, (
        f"score drop {good_verdict.score - bad_verdict.score} < 0.3"
    )


# ── package ─────────────────────────────────────────────────────────────


def test_package_loads():
    from refactory_packages.sales_v1 import PACKAGE

    assert PACKAGE.name == "sales_v1"
    assert len(PACKAGE.modes) == 5
    names = {m.name for m in PACKAGE.modes}
    assert names == {
        "clean", "summarize", "find_effect",
        "report", "pipeline_flat",
    }


def test_package_ids():
    from refactory_packages.sales_v1 import PACKAGE

    ids = PACKAGE.ids()
    assert "sales_v1/clean" in ids
    assert "sales_v1/pipeline_flat" in ids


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
    def __init__(self, answer: str = "[]") -> None:
        self.answer = answer

    def complete(
        self, prompt: str, *, system: str = "", **kwargs: Any,
    ) -> str:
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
    model = _FakeModel("[]")
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error


def test_report_walker_runs(tmp_path: Path):
    from refactory_packages.sales_v1.report_mode import Report

    mode = Report()
    model = _FakeModel("# Report\n\nNo findings.")
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error
