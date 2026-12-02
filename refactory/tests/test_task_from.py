"""Tests for ``refactory task from``: card generation from data sources."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from refactory_dsh.task_from import (
    _infer_answer_field,
    _infer_id_field,
    _infer_kind,
    task_from,
)
from refactory_dsh.tasks import (
    ScorerOutput,
    load_card,
    numeric_close,
)


# ── helpers ──────────────────────────────────────────────────────────────

def _jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _csv_file(path: Path, rows: list[dict[str, Any]]) -> Path:
    import csv
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _classification_rows(n: int = 30) -> list[dict[str, Any]]:
    labels = ["cat", "dog", "bird"]
    return [
        {"qid": f"q{i}", "text": f"item {i}", "answer": labels[i % 3]}
        for i in range(n)
    ]


def _exact_answer_rows() -> list[dict[str, Any]]:
    return [
        {"id": "1", "question": "Capital of France?", "answer": "Paris"},
        {"id": "2", "question": "7 * 8?", "answer": "56"},
        {"id": "3", "question": "Largest ocean?", "answer": "Pacific Ocean"},
        {"id": "4", "question": "H2O common name?", "answer": "Water"},
        {"id": "5", "question": "Sides of a triangle?", "answer": "3"},
    ]


def _numeric_rows() -> list[dict[str, Any]]:
    return [
        {"id": str(i), "prompt": f"q{i}", "answer": float(i) * 1.1}
        for i in range(20)
    ]


def _score_only_rows() -> list[dict[str, Any]]:
    return [{"id": "single", "code": "print('hello')"}]


# ── classification end-to-end (JSONL) ───────────────────────────────────

def test_classification_from_jsonl(tmp_path):
    data = _jsonl(tmp_path / "cls.jsonl", _classification_rows())
    out = tmp_path / "cls.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    assert out.exists()
    task = load_card(out)
    items = task.instances()
    assert len(items) == 30
    manifest = task.parts_manifest()
    assert manifest is not None
    assert "train" in manifest
    assert "val" in manifest
    assert "test" in manifest
    all_ids = set(manifest["train"]) | set(manifest["val"]) | set(manifest["test"])
    assert len(all_ids) == 30
    # Verify stratified (classification default)
    card_text = out.read_text()
    assert 'stratify = "answer"' in card_text
    assert 'kind = "classification"' in card_text


def test_classification_from_csv(tmp_path):
    data = _csv_file(tmp_path / "cls.csv", _classification_rows())
    out = tmp_path / "cls.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    task = load_card(out)
    items = task.instances()
    assert len(items) == 30
    manifest = task.parts_manifest()
    assert manifest is not None
    card_text = out.read_text()
    assert 'kind = "classification"' in card_text


# ── exact-answer end-to-end ─────────────────────────────────────────────

def test_exact_answer_from_jsonl(tmp_path):
    data = _jsonl(tmp_path / "qa.jsonl", _exact_answer_rows())
    out = tmp_path / "qa.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    task = load_card(out)
    items = task.instances()
    assert len(items) == 5
    manifest = task.parts_manifest()
    assert manifest is not None
    assert "stratify" not in out.read_text() or 'stratify = false' in out.read_text() or 'stratify' not in out.read_text()
    card_text = out.read_text()
    assert 'kind = "exact-answer"' in card_text
    assert 'scorer = "answer_match"' in card_text


def test_exact_answer_from_csv(tmp_path):
    data = _csv_file(tmp_path / "qa.csv", _exact_answer_rows())
    out = tmp_path / "qa.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    task = load_card(out)
    assert len(task.instances()) == 5


# ── numeric end-to-end ──────────────────────────────────────────────────

def test_numeric_from_jsonl(tmp_path):
    data = _jsonl(tmp_path / "num.jsonl", _numeric_rows())
    out = tmp_path / "num.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    task = load_card(out)
    items = task.instances()
    assert len(items) == 20
    manifest = task.parts_manifest()
    assert manifest is not None
    # Not stratified for numeric
    card_text = out.read_text()
    assert "stratify" not in card_text
    assert 'kind = "numeric"' in card_text
    assert 'scorer = "numeric_close"' in card_text


def test_numeric_from_csv(tmp_path):
    data = _csv_file(tmp_path / "num.csv", _numeric_rows())
    out = tmp_path / "num.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    task = load_card(out)
    assert len(task.instances()) == 20


# ── score-only end-to-end ───────────────────────────────────────────────

def test_score_only_no_split(tmp_path):
    """Single-item score-only task has no split."""
    data = _jsonl(tmp_path / "single.jsonl", _score_only_rows())
    # score-only requires --scorer
    scorer_mod = tmp_path / "my_scorer.py"
    scorer_mod.write_text(textwrap.dedent("""\
        def score(item, output):
            from refactory_dsh.tasks import Verdict
            return Verdict(score=0.5, passed=True, prediction="")
    """))
    import sys
    sys.path.insert(0, str(tmp_path))
    try:
        out = tmp_path / "single.toml"
        code = task_from(
            str(data), out=str(out),
            scorer="my_scorer:score",
        )
        assert code == 0
        task = load_card(out)
        items = task.instances()
        assert len(items) == 1
        manifest = task.parts_manifest()
        assert manifest is None
        assert 'kind = "score-only"' in out.read_text()
    finally:
        sys.path.pop(0)


def test_score_only_requires_scorer(tmp_path):
    """score-only without --scorer should fail."""
    data = _jsonl(tmp_path / "single.jsonl", _score_only_rows())
    out = tmp_path / "single.toml"
    code = task_from(str(data), out=str(out))
    assert code == 1
    assert not out.exists()


# ── inference tests ──────────────────────────────────────────────────────

def test_infer_id_field():
    assert _infer_id_field(["qid", "text", "answer"]) == "qid"
    assert _infer_id_field(["uid", "text", "answer"]) == "uid"
    assert _infer_id_field(["id", "text", "answer"]) == "id"
    assert _infer_id_field(["text", "answer"]) is None


def test_infer_answer_field():
    assert _infer_answer_field(["question", "answer"]) == "answer"
    assert _infer_answer_field(["question", "label"]) == "label"
    assert _infer_answer_field(["question", "target"]) == "target"
    assert _infer_answer_field(["question", "output"]) == "output"
    assert _infer_answer_field(["question", "text"]) is None


def test_infer_kind_classification():
    rows = _classification_rows()
    assert _infer_kind(rows, "answer") == "classification"


def test_infer_kind_numeric():
    rows = _numeric_rows()
    assert _infer_kind(rows, "answer") == "numeric"


def test_infer_kind_exact_answer():
    rows = _exact_answer_rows()
    assert _infer_kind(rows, "answer") == "exact-answer"


def test_infer_kind_score_only():
    rows = _score_only_rows()
    assert _infer_kind(rows, None) == "score-only"


def test_inference_prints_reasons(tmp_path, capsys):
    data = _jsonl(tmp_path / "cls.jsonl", _classification_rows())
    out = tmp_path / "cls.toml"
    task_from(str(data), out=str(out))
    captured = capsys.readouterr()
    assert "id:" in captured.out
    assert "answer:" in captured.out
    assert "inputs:" in captured.out
    assert "kind:" in captured.out
    assert "scorer:" in captured.out


# ── numeric_close scorer boundaries ─────────────────────────────────────

def test_numeric_close_exact():
    item = {"answer": "42.0"}
    output = ScorerOutput(reply="42.0", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0
    assert result.passed is True


def test_numeric_close_within_abs_tol():
    item = {"answer": "0.0"}
    output = ScorerOutput(reply="0.0000005", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0


def test_numeric_close_outside_abs_tol():
    item = {"answer": "0.0"}
    output = ScorerOutput(reply="0.001", files={})
    result = numeric_close(item, output)
    assert result.score == 0.0


def test_numeric_close_within_rel_tol():
    item = {"answer": "1000.0"}
    output = ScorerOutput(reply="1000.05", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0


def test_numeric_close_outside_rel_tol():
    item = {"answer": "1000.0"}
    output = ScorerOutput(reply="1001.0", files={})
    result = numeric_close(item, output)
    assert result.score == 0.0


def test_numeric_close_custom_tolerances():
    item = {"answer": "100.0"}
    output = ScorerOutput(reply="101.0", files={})
    result = numeric_close(item, output, abs_tol=0.0, rel_tol=0.02)
    assert result.score == 1.0
    result2 = numeric_close(item, output, abs_tol=0.0, rel_tol=0.005)
    assert result2.score == 0.0


def test_numeric_close_non_numeric_reply():
    item = {"answer": "42.0"}
    output = ScorerOutput(reply="forty-two", files={})
    result = numeric_close(item, output)
    assert result.score == 0.0


def test_numeric_close_negative():
    item = {"answer": "-5.0"}
    output = ScorerOutput(reply="-5.0000001", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0


# ── custom scorer reference ─────────────────────────────────────────────

def test_custom_scorer_in_card(tmp_path):
    """A card can reference a custom scorer as module:fn."""
    scorer_mod = tmp_path / "my_scorer.py"
    scorer_mod.write_text(textwrap.dedent("""\
        def score(item, output):
            from refactory_dsh.tasks import Verdict
            ok = output.reply.strip() == str(item.get("answer", ""))
            return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=output.reply.strip())
    """))
    _jsonl(tmp_path / "data.jsonl", [
        {"id": "1", "question": "Q?", "answer": "A"},
    ])
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["question"]
        answer = "answer"
        scorer = "my_scorer:score"

        [meta]
        source = "test"
        license = "unknown"
    """))
    import sys
    sys.path.insert(0, str(tmp_path))
    try:
        task = load_card(card)
        items = task.instances()
        assert len(items) == 1
    finally:
        sys.path.pop(0)


# ── HF path with faked datasets module ──────────────────────────────────

def test_hf_source_with_fake_datasets(tmp_path, monkeypatch):
    """HF path works when datasets is importable (faked)."""
    rows = [
        {"question": "What?", "answer": "Nothing", "id": "0"},
        {"question": "Why?", "answer": "Because", "id": "1"},
        {"question": "How?", "answer": "Somehow", "id": "2"},
        {"question": "Who?", "answer": "Someone", "id": "3"},
        {"question": "When?", "answer": "Tomorrow", "id": "4"},
    ]

    class FakeDataset:
        def __iter__(self):
            return iter(rows)

    fake_datasets = type("module", (), {
        "load_dataset": staticmethod(lambda *a, **kw: FakeDataset()),
    })()

    monkeypatch.setitem(__import__("sys").modules, "datasets", fake_datasets)
    out = tmp_path / "test_hf.toml"
    code = task_from(
        "hf:test/dataset:train",
        out=str(out),
    )
    assert code == 0
    assert out.exists()
    card_text = out.read_text()
    assert 'source = "data/test_dataset.jsonl"' in card_text


def test_hf_source_missing_datasets(tmp_path, monkeypatch):
    """When datasets is not installed, print install command."""
    monkeypatch.setitem(__import__("sys").modules, "datasets", None)
    monkeypatch.delitem(__import__("sys").modules, "datasets", raising=False)

    # Also need to prevent actual import
    original_import = __builtins__.__import__ if hasattr(__builtins__, '__import__') else __import__

    def fake_import(name, *args, **kwargs):
        if name == "datasets":
            raise ImportError("No module named 'datasets'")
        return original_import(name, *args, **kwargs)

    out = tmp_path / "test_hf.toml"
    with pytest.raises(SystemExit, match="datasets"):
        with mock.patch("builtins.__import__", side_effect=fake_import):
            task_from("hf:test/dataset:train", out=str(out))


# ── overwrite refusal ───────────────────────────────────────────────────

def test_overwrite_refusal(tmp_path):
    data = _jsonl(tmp_path / "data.jsonl", _exact_answer_rows())
    out = tmp_path / "task.toml"
    out.write_text("existing content")
    code = task_from(str(data), out=str(out))
    assert code == 1
    assert out.read_text() == "existing content"


def test_overwrite_with_force(tmp_path):
    data = _jsonl(tmp_path / "data.jsonl", _exact_answer_rows())
    out = tmp_path / "task.toml"
    out.write_text("existing content")
    code = task_from(str(data), out=str(out), force=True)
    assert code == 0
    assert out.read_text() != "existing content"


# ── bad field name ──────────────────────────────────────────────────────

def test_bad_answer_field(tmp_path, capsys):
    data = _jsonl(tmp_path / "data.jsonl", _exact_answer_rows())
    out = tmp_path / "task.toml"
    code = task_from(str(data), out=str(out), answer="nonexistent")
    assert code == 1
    captured = capsys.readouterr()
    assert "nonexistent" in captured.err
    assert "not in fields" in captured.err


def test_bad_id_field(tmp_path, capsys):
    data = _jsonl(tmp_path / "data.jsonl", _exact_answer_rows())
    out = tmp_path / "task.toml"
    code = task_from(str(data), out=str(out), id_field="nonexistent")
    assert code == 1
    captured = capsys.readouterr()
    assert "nonexistent" in captured.err


def test_bad_inputs_field(tmp_path, capsys):
    data = _jsonl(tmp_path / "data.jsonl", _exact_answer_rows())
    out = tmp_path / "task.toml"
    code = task_from(str(data), out=str(out), inputs=["nonexistent"])
    assert code == 1
    captured = capsys.readouterr()
    assert "nonexistent" in captured.err


# ── load_card round-trip ────────────────────────────────────────────────

def test_load_card_roundtrip_classification(tmp_path):
    data = _jsonl(tmp_path / "cls.jsonl", _classification_rows())
    out = tmp_path / "cls.toml"
    task_from(str(data), out=str(out))
    task = load_card(out)
    items = task.instances()
    assert len(items) == 30
    assert items[0].metadata.get("text") is not None


def test_load_card_roundtrip_numeric(tmp_path):
    data = _jsonl(tmp_path / "num.jsonl", _numeric_rows())
    out = tmp_path / "num.toml"
    task_from(str(data), out=str(out))
    task = load_card(out)
    items = task.instances()
    assert len(items) == 20


# ── task check integration ──────────────────────────────────────────────

def test_task_check_runs_on_generated_card(tmp_path):
    """task_from runs task check and exits 0 on a good card."""
    data = _jsonl(tmp_path / "qa.jsonl", _exact_answer_rows())
    out = tmp_path / "qa.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0


# ── meta table in card ──────────────────────────────────────────────────

def test_meta_table_in_card(tmp_path):
    data = _jsonl(tmp_path / "qa.jsonl", _exact_answer_rows())
    out = tmp_path / "qa.toml"
    task_from(str(data), out=str(out))
    card_text = out.read_text()
    assert "[meta]" in card_text
    assert 'license = "unknown"' in card_text


# ── kind field in card ──────────────────────────────────────────────────

def test_kind_field_in_card(tmp_path):
    data = _jsonl(tmp_path / "cls.jsonl", _classification_rows())
    out = tmp_path / "cls.toml"
    task_from(str(data), out=str(out))
    card_text = out.read_text()
    assert 'kind = "classification"' in card_text


# ── limit flag ──────────────────────────────────────────────────────────

def test_limit_flag(tmp_path):
    data = _jsonl(tmp_path / "cls.jsonl", _classification_rows(60))
    out = tmp_path / "cls.toml"
    task_from(str(data), out=str(out), limit=10)
    task = load_card(out)
    assert len(task.instances()) == 10
