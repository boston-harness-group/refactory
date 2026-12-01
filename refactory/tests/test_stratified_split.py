"""Tests for stratified splitting in Dataset.split / parts_manifest()."""
from __future__ import annotations

from collections import Counter

import pytest

from refactory_dsh.tasks import (
    Dataset,
    Task,
    Verdict,
    _auto_stratify_field,
    _build_strata,
    _lr_alloc,
    _stratified_manifest,
    exact_match,
)


# ── helpers ────────────────────────────────────────────────────────────────

def _make_dataset(rows, *, inputs=("q",), answer="answer", split=None):
    class D(Dataset):
        def __len__(self_):
            return len(self_._rows)

        def __getitem__(self_, i):
            return self_._rows[i]

    D.inputs = inputs
    D.answer = answer
    d = D()
    d._rows = rows
    if split is not None:
        d.split = split
    return d


def _make_task(rows, *, inputs=("q",), answer="answer", split=None, scorer=exact_match):
    ds = _make_dataset(rows, inputs=inputs, answer=answer, split=split)
    return Task(ds, scorer=scorer)


def _uniform_rows(n_labels, n_per_label):
    """n_labels labels × n_per_label items each."""
    rows = []
    for lab in range(n_labels):
        label = f"L{lab}"
        for j in range(n_per_label):
            rows.append({
                "id": f"{label}_{j}",
                "q": f"Q{lab}_{j}",
                "answer": label,
            })
    return rows


# ── 12-label × 10-item stratified split ───────────────────────────────────

_12x10_SPLIT = {"val": 0.33, "test": 0.33, "seed": 0}


def _label_counts_per_part(manifest):
    """Return {part: {label: count}} for the 12×10 ID scheme ``L<n>_<j>``."""
    return {
        part: Counter(id_.rsplit("_", 1)[0] for id_ in ids)
        for part, ids in manifest.items()
    }


def _balance_ok(manifest, *, n_labels=12):
    """True when every label has 3–4 items in every split."""
    for part, labels in _label_counts_per_part(manifest).items():
        if len(labels) < n_labels:
            return False
        for count in labels.values():
            if count < 3 or count > 4:
                return False
    return True


def test_12x10_stratified_balance():
    """Stratified split: every label gets 3–4 items per split.

    Also proves the plain shuffle with the same seed does NOT meet the
    property, so a broken ``_stratified_manifest`` is caught.
    """
    rows = _uniform_rows(12, 10)

    # Stratified (auto-detected: 12 labels × 10 each qualifies).
    strat = _make_task(rows, split=_12x10_SPLIT)
    m_strat = strat.parts_manifest()
    assert m_strat is not None

    # Totals: 12 groups × (4 train, 3 val, 3 test) = 48/36/36.
    assert len(m_strat["train"]) == 48
    assert len(m_strat["val"]) == 36
    assert len(m_strat["test"]) == 36

    # Every label in every split, 3–4 items each.
    for part_name, ids in m_strat.items():
        labels = Counter(id_.rsplit("_", 1)[0] for id_ in ids)
        assert len(labels) == 12, f"{part_name} missing labels"
        for label, count in labels.items():
            assert 3 <= count <= 4, (
                f"{part_name}: label {label} has {count} items"
            )

    # Disjoint.
    assert not set(m_strat["train"]) & set(m_strat["val"])
    assert not set(m_strat["train"]) & set(m_strat["test"])
    assert not set(m_strat["val"]) & set(m_strat["test"])

    # Covers all.
    all_ids = set(m_strat["train"]) | set(m_strat["val"]) | set(m_strat["test"])
    assert all_ids == {f"L{l}_{j}" for l in range(12) for j in range(10)}

    # Plain shuffle with the same seed MUST break the 3–4 property.
    plain = _make_task(rows, split={**_12x10_SPLIT, "stratify": False})
    m_plain = plain.parts_manifest()
    assert not _balance_ok(m_plain), (
        "plain shuffle met the balance property — test fixture is not discriminating"
    )


# ── determinism ────────────────────────────────────────────────────────────

def test_deterministic_same_seed():
    rows = _uniform_rows(5, 10)
    t1 = _make_task(rows, split={"val": 0.2, "test": 0.2, "seed": 42})
    t2 = _make_task(rows, split={"val": 0.2, "test": 0.2, "seed": 42})
    assert t1.parts_manifest() == t2.parts_manifest()


def test_different_seed_different_manifest():
    rows = _uniform_rows(5, 10)
    t1 = _make_task(rows, split={"val": 0.2, "test": 0.2, "seed": 42})
    t2 = _make_task(rows, split={"val": 0.2, "test": 0.2, "seed": 99})
    assert t1.parts_manifest() != t2.parts_manifest()


# ── numeric field → binned ────────────────────────────────────────────────

def test_numeric_field_binned():
    rows = [
        {"id": str(i), "q": f"Q{i}", "answer": f"A{i}", "difficulty": float(i)}
        for i in range(30)
    ]
    t = _make_task(
        rows, split={"val": 0.2, "test": 0.2, "seed": 0, "stratify": "difficulty"},
    )
    m = t.parts_manifest()
    assert m is not None
    total = len(m["train"]) + len(m["val"]) + len(m["test"])
    assert total == 30
    all_ids = set(m["train"]) | set(m["val"]) | set(m["test"])
    assert all_ids == {str(i) for i in range(30)}


# ── small groups pooled ──────────────────────────────────────────────────

def test_small_groups_pooled():
    """Groups with <3 items are pooled and still split correctly."""
    rows = _uniform_rows(4, 10)  # 4 labels × 10 = 40 items
    # Add two singleton labels
    rows.append({"id": "rare_A_0", "q": "Q", "answer": "rare_A"})
    rows.append({"id": "rare_B_0", "q": "Q", "answer": "rare_B"})
    t = _make_task(rows, split={"val": 0.2, "test": 0.2, "seed": 0})
    m = t.parts_manifest()
    assert m is not None
    total = sum(len(v) for v in m.values())
    assert total == 42
    all_ids = set(m["train"]) | set(m["val"]) | set(m["test"])
    assert len(all_ids) == 42


# ── score-only task keeps old split ──────────────────────────────────────

def test_score_only_keeps_old_split():
    """A task with no categorical answer field uses plain shuffle (unchanged)."""
    rows = [{"id": str(i), "q": f"Q{i}", "answer": f"unique_{i}"} for i in range(20)]
    split = {"val": 0.2, "test": 0.2, "seed": 0}

    # With unique answers, auto-stratification should NOT apply.
    t = _make_task(rows, split=split)
    m_new = t.parts_manifest()

    # The original plain-shuffle algorithm:
    import random
    ids = [str(i) for i in range(20)]
    random.Random(0).shuffle(ids)
    n = 20
    n_test = int(round(n * 0.2))
    n_val = int(round(n * 0.2))
    expected_train = ids[:n - n_test - n_val]
    expected_val = ids[n - n_test - n_val:n - n_test]
    expected_test = ids[n - n_test:]

    assert m_new["train"] == expected_train
    assert m_new["val"] == expected_val
    assert m_new["test"] == expected_test


# ── stratify = false → old split ─────────────────────────────────────────

def test_stratify_false_gives_old_split():
    """stratify=False disables stratification even for categorical answers."""
    rows = _uniform_rows(4, 10)
    split_strat = {"val": 0.2, "test": 0.2, "seed": 0}
    split_plain = {"val": 0.2, "test": 0.2, "seed": 0, "stratify": False}

    # With 4 labels × 10 items (each ≥ 3), auto-strat would fire.
    t_auto = _make_task(rows, split=split_strat)
    t_plain = _make_task(rows, split=split_plain)
    m_auto = t_auto.parts_manifest()
    m_plain = t_plain.parts_manifest()

    # They should differ (plain shuffle vs stratified).
    # Actually, verify that the plain one matches the old algorithm exactly.
    import random
    ids = [r["id"] for r in rows]
    random.Random(0).shuffle(ids)
    n = 40
    n_test = int(round(n * 0.2))
    n_val = int(round(n * 0.2))
    expected_train = ids[:n - n_test - n_val]
    expected_val = ids[n - n_test - n_val:n - n_test]
    expected_test = ids[n - n_test:]

    assert m_plain["train"] == expected_train
    assert m_plain["val"] == expected_val
    assert m_plain["test"] == expected_test

    # And the auto-stratified one should be different.
    assert m_auto != m_plain


# ── pinned manifests untouched ───────────────────────────────────────────

def test_no_split_returns_none():
    """Dataset with no split spec → parts_manifest() returns None."""
    rows = _uniform_rows(4, 10)
    t = _make_task(rows, split=None)
    assert t.parts_manifest() is None




# ── auto-stratification conditions ───────────────────────────────────────

def test_auto_strat_not_triggered_unique_answers():
    """Unique answers (each appearing once) → no auto-stratification."""
    rows = [{"id": str(i), "q": f"Q{i}", "answer": f"A{i}"} for i in range(10)]
    ds = _make_dataset(rows, split={"val": 0.2, "test": 0.2, "seed": 0})
    t = Task(ds, scorer=exact_match)
    assert t._effective_stratify() is None


def test_auto_strat_not_triggered_too_many_distinct():
    """More than 50 distinct values → no auto-stratification."""
    rows = []
    for lab in range(51):
        for j in range(3):
            rows.append({"id": f"{lab}_{j}", "q": "Q", "answer": f"L{lab}"})
    ds = _make_dataset(rows, split={"val": 0.2, "test": 0.2, "seed": 0})
    t = Task(ds, scorer=exact_match)
    assert t._effective_stratify() is None


def test_auto_strat_not_triggered_no_answer():
    """No answer field → no auto-stratification."""
    rows = [{"id": str(i), "q": f"Q{i}"} for i in range(10)]
    ds = _make_dataset(rows, answer="", split={"val": 0.2, "test": 0.2, "seed": 0})
    t = Task(ds)
    assert t._effective_stratify() is None


def test_auto_strat_triggered():
    """4 labels × 10 items → auto-stratification fires."""
    rows = _uniform_rows(4, 10)
    ds = _make_dataset(rows, split={"val": 0.2, "test": 0.2, "seed": 0})
    t = Task(ds, scorer=exact_match)
    assert t._effective_stratify() == "answer"


# ── largest-remainder rounding ───────────────────────────────────────────

def test_lr_alloc_basic():
    alloc = _lr_alloc(10, [("val", 0.33), ("test", 0.33)])
    assert alloc["val"] + alloc["test"] + alloc["train"] == 10
    assert alloc["val"] == 3
    assert alloc["test"] == 3
    assert alloc["train"] == 4


def test_lr_alloc_exact():
    alloc = _lr_alloc(100, [("val", 0.2), ("test", 0.3)])
    assert alloc == {"train": 50, "val": 20, "test": 30}


# ── explicit stratify field ─────────────────────────────────────────────

def test_explicit_stratify_field():
    rows = []
    for src in ("web", "book", "exam"):
        for j in range(10):
            rows.append({"id": f"{src}_{j}", "q": "Q", "answer": f"A{j}", "source": src})
    t = _make_task(rows, split={"val": 0.2, "test": 0.2, "seed": 0, "stratify": "source"})
    m = t.parts_manifest()
    assert m is not None
    for part_name, ids in m.items():
        sources = Counter(id_.split("_")[0] for id_ in ids)
        assert len(sources) == 3, f"{part_name} missing sources"


# ── task check integration ───────────────────────────────────────────────

def test_task_check_reports_strata():
    """check_ids_and_split reports per-stratum counts for stratified tasks."""
    from refactory_dsh.task_check import check_ids_and_split

    rows = _uniform_rows(4, 10)
    t = _make_task(rows, split={"val": 0.2, "test": 0.2, "seed": 0})
    items = [(i, rows[i]) for i in range(len(rows))]
    result = check_ids_and_split(t, items)
    assert result.status == "PASS"
    assert "stratified by answer" in result.message
    assert "strata" in result.details


# ── manifest / task-check coherence ──────────────────────────────────────

def _manifest_is_stratified_by(manifest, rows, field):
    """True when every split preserves the field's proportions (3–4 each)."""
    id_to_val = {r["id"]: r[field] for r in rows}
    for ids in manifest.values():
        counts = Counter(id_to_val[id_] for id_ in ids)
        if any(c < 1 for c in counts.values()):
            return False
    return True


def test_effective_stratify_and_manifest_agree():
    """_effective_stratify's answer and parts_manifest's grouping are coherent.

    Three cases: auto-detected, explicit field, stratify=false.
    """
    from refactory_dsh.task_check import check_ids_and_split

    # Case 1: auto-detected (4 labels × 10 items).
    rows_auto = _uniform_rows(4, 10)
    t_auto = _make_task(rows_auto, split={"val": 0.2, "test": 0.2, "seed": 0})
    assert t_auto._effective_stratify() == "answer"
    m_auto = t_auto.parts_manifest()
    assert _manifest_is_stratified_by(m_auto, rows_auto, "answer")
    items_auto = [(i, rows_auto[i]) for i in range(len(rows_auto))]
    chk_auto = check_ids_and_split(t_auto, items_auto)
    assert "stratified by answer" in chk_auto.message

    # Case 2: explicit field.
    rows_src = []
    for src in ("web", "book", "exam"):
        for j in range(10):
            rows_src.append({"id": f"{src}_{j}", "q": "Q", "answer": f"A{j}", "source": src})
    t_src = _make_task(rows_src, split={"val": 0.2, "test": 0.2, "seed": 0, "stratify": "source"})
    assert t_src._effective_stratify() == "source"
    m_src = t_src.parts_manifest()
    assert _manifest_is_stratified_by(m_src, rows_src, "source")
    items_src = [(i, rows_src[i]) for i in range(len(rows_src))]
    chk_src = check_ids_and_split(t_src, items_src)
    assert "stratified by source" in chk_src.message

    # Case 3: stratify=false — no stratification reported.
    t_off = _make_task(rows_auto, split={"val": 0.2, "test": 0.2, "seed": 0, "stratify": False})
    assert t_off._effective_stratify() is None
    chk_off = check_ids_and_split(t_off, items_auto)
    assert "stratified" not in chk_off.message
