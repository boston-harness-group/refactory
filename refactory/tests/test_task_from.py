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
    card_text = out.read_text()
    assert "stratify" not in card_text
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


# ── Fix 1: answer field not called "answer" ─────────────────────────────

def test_label_field_scores_correctly(tmp_path):
    """Cards whose gold field is 'label' must score correctly, not fail every item."""
    rows = [
        {"id": str(i), "text": f"msg {i}", "label": ["cat", "dog", "bird"][i % 3]}
        for i in range(30)
    ]
    _jsonl(tmp_path / "data.jsonl", rows)
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["text"]
        answer = "label"
        kind = "classification"
        scorer = "exact_match"

        [meta]
        source = "test"
        license = "unknown"
    """))
    task = load_card(card)
    items = task.instances()
    from refactory_dsh.tasks import ScorerOutput, exact_match
    item = items[0]
    output = ScorerOutput(reply=str(item.metadata["label"]), files={})
    result = exact_match(item.metadata, output)
    assert result.score == 1.0


def test_unicode_answer_field(tmp_path):
    """A card with a unicode answer field name must score correctly."""
    rows = [
        {"key": i, "Frage": f"Q{i}", "Öffnung": ["A", "B", "C"][i % 3]}
        for i in range(9)
    ]
    _jsonl(tmp_path / "data.jsonl", rows)
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        id = "key"
        inputs = ["Frage"]
        answer = "Öffnung"
        kind = "classification"
        scorer = "exact_match"

        [meta]
        source = "test"
        license = "unknown"
    """))
    task = load_card(card)
    items = task.instances()
    from refactory_dsh.tasks import exact_match
    item = items[0]
    output = ScorerOutput(reply=str(item.metadata.get("answer", "")), files={})
    result = exact_match(item.metadata, output)
    assert result.score == 1.0


# ── Fix 2: integer class labels ─────────────────────────────────────────

def test_integer_labels_inferred_as_classification():
    """Integer labels (0/1/2) repeated enough should be classification, not numeric."""
    rows = [{"text": f"msg {i}", "label": i % 3} for i in range(30)]
    assert _infer_kind(rows, "label") == "classification"


def test_integer_labels_card(tmp_path):
    """Integer labels produce a classification card, not numeric."""
    rows = [{"id": str(i), "text": f"msg {i}", "label": i % 3} for i in range(30)]
    data = _jsonl(tmp_path / "intlab.jsonl", rows)
    out = tmp_path / "intlab.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    card_text = out.read_text()
    assert 'kind = "classification"' in card_text
    assert 'scorer = "exact_match"' in card_text


# ── Fix 3: custom scorer import path ────────────────────────────────────

def test_custom_scorer_loads_from_card_dir(tmp_path):
    """A module:fn scorer should be importable from the card's directory."""
    scorer_mod = tmp_path / "card_scorer_unique_42.py"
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
        scorer = "card_scorer_unique_42:score"

        [meta]
        source = "test"
        license = "unknown"
    """))
    task = load_card(card)
    items = task.instances()
    assert len(items) == 1


def test_scorer_sibling_import(tmp_path):
    """A scorer module that imports a sibling module from the card dir."""
    helper = tmp_path / "scorer_helper_xz.py"
    helper.write_text("BONUS = 0.5\n")
    scorer_mod = tmp_path / "scorer_with_sibling_xz.py"
    scorer_mod.write_text(textwrap.dedent("""\
        from scorer_helper_xz import BONUS
        def score(item, output):
            from refactory_dsh.tasks import Verdict
            return Verdict(score=BONUS, passed=True, prediction="")
    """))
    _jsonl(tmp_path / "data.jsonl", [{"id": "1", "question": "Q?", "answer": "A"}])
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["question"]
        answer = "answer"
        scorer = "scorer_with_sibling_xz:score"

        [meta]
        source = "test"
        license = "unknown"
    """))
    task = load_card(card)
    assert len(task.instances()) == 1


def test_scorer_named_types_loads_local_file(tmp_path):
    """A scorer named types.py must load the local file, not stdlib types."""
    scorer_mod = tmp_path / "types.py"
    scorer_mod.write_text(textwrap.dedent("""\
        def score(item, output):
            from refactory_dsh.tasks import Verdict
            return Verdict(score=1.0, passed=True, prediction="")
    """))
    _jsonl(tmp_path / "data.jsonl", [{"id": "1", "q": "Q?", "answer": "A"}])
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["q"]
        answer = "answer"
        scorer = "types:score"

        [meta]
        source = "test"
        license = "unknown"
    """))
    task = load_card(card)
    assert len(task.instances()) == 1


def test_bad_scorer_rejected_before_card_written(tmp_path):
    """A bad module:fn scorer should fail before the card is written."""
    rows = _exact_answer_rows()
    data = _jsonl(tmp_path / "data.jsonl", rows)
    out = tmp_path / "task.toml"
    code = task_from(str(data), out=str(out), scorer="nonexistent_module:fn")
    assert code == 1
    assert not out.exists()


# ── Fix 4: relative source path ─────────────────────────────────────────

def test_source_path_is_relative(tmp_path):
    """The card's source field should be a relative path, not absolute."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data = _jsonl(data_dir / "qa.jsonl", _exact_answer_rows())
    out = tmp_path / "qa.toml"
    code = task_from(str(data), out=str(out))
    assert code == 0
    card_text = out.read_text()
    assert 'source = "data/qa.jsonl"' in card_text
    assert str(tmp_path) not in card_text.split("\n")[0]


# ── Fix 5: TOML quoting ─────────────────────────────────────────────────

def test_toml_quoting_roundtrip(tmp_path):
    """Field names with quotes and backslashes produce a loadable card."""
    rows = [
        {"id": str(i), "q\\path": "x", 'say "hi"': f"a{i}"}
        for i in range(6)
    ]
    data = _jsonl(tmp_path / "quote.jsonl", rows)
    out = tmp_path / "quote.toml"
    code = task_from(str(data), out=str(out), answer='say "hi"')
    assert code == 0
    task = load_card(out)
    items = task.instances()
    assert len(items) == 6


# ── Fix 7: score-only scorer validation ──────────────────────────────────

def test_score_only_scorer_called_during_check(tmp_path):
    """Score-only cards should have their scorer called during task check."""
    scorer_mod = tmp_path / "bad_scorer.py"
    scorer_mod.write_text("def score(item, output):\n    raise RuntimeError('boom')\n")
    rows = [{"id": "0", "prompt": "hello"}]
    _jsonl(tmp_path / "data.jsonl", rows)
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["prompt"]
        kind = "score-only"
        scorer = "bad_scorer:score"

        [meta]
        source = "test"
        license = "unknown"
    """))
    import sys
    sys.path.insert(0, str(tmp_path))
    try:
        from refactory_dsh.task_check import run_checks
        report = run_checks(str(card.resolve()))
        statuses = {c.name: c.status for c in report.checks}
        assert statuses.get("scorer_callable") == "FAIL"
    finally:
        sys.path.pop(0)


# ── Fix 8: error messages ───────────────────────────────────────────────

def test_no_answer_suggests_flag(tmp_path, capsys):
    """With no answer field, suggest --answer <field>."""
    rows = [{"id": str(i), "text": f"msg {i}", "value": i} for i in range(5)]
    data = _jsonl(tmp_path / "data.jsonl", rows)
    out = tmp_path / "task.toml"
    task_from(str(data), out=str(out), scorer="my_scorer:fn")
    captured = capsys.readouterr()
    assert "--answer" in captured.out
    assert "text" in captured.out or "value" in captured.out


def test_small_split_warning(tmp_path, capsys):
    """Warn when val or test has fewer than 10 items."""
    rows = [{"id": str(i), "question": f"q{i}", "answer": f"a{i}"} for i in range(15)]
    data = _jsonl(tmp_path / "data.jsonl", rows)
    out = tmp_path / "task.toml"
    task_from(str(data), out=str(out))
    captured = capsys.readouterr()
    assert "warning" in captured.out.lower()


# ── Fix 9: scorer_options warning ────────────────────────────────────────

def test_scorer_options_warns_for_non_numeric(tmp_path):
    """[scorer_options] on a non-numeric scorer should warn."""
    rows = _exact_answer_rows()
    _jsonl(tmp_path / "data.jsonl", rows)
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["question"]
        answer = "answer"
        scorer = "answer_match"

        [scorer_options]
        abs_tol = 0.5

        [meta]
        source = "test"
        license = "unknown"
    """))
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        load_card(card)
        assert any("ignored" in str(x.message).lower() for x in w)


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


def test_numeric_close_negative_distinguishes_sign():
    """abs(expected) must not be used where expected is needed (mutation test).

    With answer=-1000, reply=-1000.05: the gap 0.05 is within
    rel_tol=1e-4 of |answer|=1000 (tol=0.1). But if the code uses
    ``expected`` instead of ``abs(expected)``, tol = max(1e-6, 1e-4*(-1000))
    = 1e-6, and the test fails.
    """
    item = {"answer": "-1000.0"}
    output = ScorerOutput(reply="-1000.05", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0, (
        "gap 0.05 within rel_tol of |answer|=1000 must pass"
    )


def test_numeric_close_comma_thousands():
    """Accept '1,000' as 1000."""
    item = {"answer": "1000"}
    output = ScorerOutput(reply="1,000", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0


def test_numeric_close_unicode_minus():
    """Accept Unicode minus sign −."""
    item = {"answer": "-5.0"}
    output = ScorerOutput(reply="−5.0", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0


def test_numeric_close_boxed():
    r"""Accept \\boxed{5}."""
    item = {"answer": "5"}
    output = ScorerOutput(reply="\\boxed{5}", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0


def test_numeric_close_inf():
    """Accept inf."""
    item = {"answer": "inf"}
    output = ScorerOutput(reply="inf", files={})
    result = numeric_close(item, output)
    assert result.score == 1.0
    item_neg = {"answer": "-inf"}
    output_neg = ScorerOutput(reply="-inf", files={})
    result_neg = numeric_close(item_neg, output_neg)
    assert result_neg.score == 1.0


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


# ── Fix 6: label_balance with kind ──────────────────────────────────────

def test_label_balance_runs_for_classification_card(tmp_path):
    """A classification card should not SKIP label_balance."""
    data = _jsonl(tmp_path / "cls.jsonl", _classification_rows())
    out = tmp_path / "cls.toml"
    task_from(str(data), out=str(out))
    from refactory_dsh.task_check import run_checks
    report = run_checks(str(out.resolve()))
    statuses = {c.name: c.status for c in report.checks}
    assert statuses.get("label_balance") in ("PASS", "WARN")


# ── Fix 2 (round 2): blanks and non-integer floats ──────────────────────

def test_blanks_dont_flip_numeric(tmp_path):
    """Blank answer values must be ignored; numeric kind should survive."""
    rows = [
        {"id": "0", "q": "a", "answer": "3.0"},
        {"id": "1", "q": "b", "answer": "1e3"},
        {"id": "2", "q": "c", "answer": ""},
        {"id": "3", "q": "d", "answer": 4},
        {"id": "4", "q": "e", "answer": -2.5},
        {"id": "5", "q": "f", "answer": 0},
        {"id": "6", "q": "g", "answer": "7"},
        {"id": "7", "q": "h", "answer": None},
        {"id": "8", "q": "i", "answer": "12"},
        {"id": "9", "q": "j", "answer": "0.001"},
    ]
    assert _infer_kind(rows, "answer") == "numeric"


def test_blanks_named_in_output(tmp_path, capsys):
    """When blanks exist in a numeric field, name them."""
    rows = [
        {"id": f"q{i}", "q": f"q{i}", "answer": str(float(i))} for i in range(20)
    ]
    rows[3]["answer"] = ""
    rows[7]["answer"] = ""
    data = _jsonl(tmp_path / "data.jsonl", rows)
    out = tmp_path / "task.toml"
    task_from(str(data), out=str(out))
    captured = capsys.readouterr()
    assert "q3" in captured.out
    assert "q7" in captured.out


def test_non_integer_floats_are_numeric():
    """Non-integer floats like 1.5 repeated should be numeric, not classification."""
    rows = [{"q": f"q{i}", "answer": [1.5, 2.5, 3.5][i % 3]} for i in range(12)]
    assert _infer_kind(rows, "answer") == "numeric"


# ── Fix 4 (round 2): scorer loading ─────────────────────────────────────
# (scorer sibling and types.py tests are above in the Fix 3 section)


# ── Fix 6 (round 2): smaller fixes ──────────────────────────────────────

def test_split_warning_uses_actual_manifest(tmp_path, capsys):
    """Split-size warnings should come from the real manifest."""
    rows = [{"id": str(i), "q": f"q{i}", "answer": f"a{i}"} for i in range(15)]
    data = _jsonl(tmp_path / "data.jsonl", rows)
    out = tmp_path / "task.toml"
    task_from(str(data), out=str(out))
    captured = capsys.readouterr()
    assert "warning" in captured.out.lower()


def test_answer_label_collision_refused(tmp_path):
    """A card with answer='label' but rows also having 'answer' must refuse."""
    rows = [
        {"id": "0", "text": "hi", "label": "cat", "answer": "other"},
    ]
    _jsonl(tmp_path / "data.jsonl", rows)
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["text"]
        answer = "label"
        kind = "classification"
        scorer = "exact_match"

        [meta]
        source = "test"
        license = "unknown"
    """))
    from refactory_dsh.task import TaskError
    with pytest.raises(TaskError, match="ambiguity"):
        load_card(card)


# ── Round 3 fixes ──────────────────────────────────────────────────────


def test_scorer_lazy_sibling_import(tmp_path):
    """A scorer whose function body does ``import helper`` must work at score time."""
    helper = tmp_path / "lazy_helper_q7.py"
    helper.write_text("BONUS = 0.5\n")
    scorer_mod = tmp_path / "lazy_scorer_q7.py"
    scorer_mod.write_text(textwrap.dedent("""\
        def score(item, output):
            import lazy_helper_q7
            from refactory_dsh.tasks import Verdict
            ok = output.reply.strip() == str(item.get("answer", ""))
            return Verdict(score=lazy_helper_q7.BONUS if ok else 0.0, passed=ok, prediction=output.reply.strip())
    """))
    _jsonl(tmp_path / "data.jsonl", [
        {"id": "1", "question": "Q?", "answer": "A"},
    ])
    card = tmp_path / "task.toml"
    card.write_text(textwrap.dedent("""\
        source = "data.jsonl"
        inputs = ["question"]
        answer = "answer"
        kind = "exact-answer"
        scorer = "lazy_scorer_q7:score"

        [meta]
        source = "test"
        license = "unknown"
    """))
    from refactory_dsh.task_check import run_checks
    report = run_checks(str(card))
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status != "FAIL", f"lazy sibling import failed: {ref_check.message}"


def test_task_from_answer_collision_refused(tmp_path, capsys):
    """``task from --answer label`` with an 'answer' column in data must fail early."""
    rows = [
        {"id": str(i), "text": "hi", "label": "cat", "answer": "other"}
        for i in range(6)
    ]
    data = _jsonl(tmp_path / "both.jsonl", rows)
    out = tmp_path / "both.toml"
    code = task_from(str(data), out=str(out), answer="label")
    assert code == 1
    assert not out.exists(), "card should not be written on collision"
    captured = capsys.readouterr()
    assert "refactory:" in captured.err
    assert "answer" in captured.err


def test_empty_split_warning(tmp_path, capsys):
    """Warn when a split part gets 0 items (e.g. 2 rows with val=0.2)."""
    rows = [{"id": str(i), "q": f"q{i}", "answer": f"a{i}"} for i in range(2)]
    data = _jsonl(tmp_path / "tiny.jsonl", rows)
    out = tmp_path / "tiny.toml"
    task_from(str(data), out=str(out), val=0.2, test=0.2)
    captured = capsys.readouterr()
    assert "split is empty" in captured.out
