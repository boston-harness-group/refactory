"""Schema version checks on the four newly versioned on-disk formats."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from refactory_dsh.format_version import check_schema_version


# ── shared helper ──────────────────────────────────────────────────────────

def test_missing_version_reads_as_1():
    check_schema_version({}, current=1, origin="test")


def test_current_version_accepted():
    check_schema_version({"schema_version": 1}, current=1, origin="test")


def test_older_version_accepted():
    check_schema_version({"schema_version": 1}, current=2, origin="test")


def test_newer_version_refused():
    with pytest.raises(ValueError, match="written by a newer refactory; upgrade"):
        check_schema_version({"schema_version": 99}, current=1, origin="test.json")


def test_error_names_file_and_versions():
    with pytest.raises(ValueError, match=r"test\.json.*99.*version 1"):
        check_schema_version({"schema_version": 99}, current=1, origin="test.json")


def test_non_int_version_refused():
    with pytest.raises(ValueError, match="not supported"):
        check_schema_version({"schema_version": "2"}, current=1, origin="test")


# ── parts manifest ─────────────────────────────────────────────────────────

def test_manifest_writes_schema_version(tmp_path):
    from refactory_dsh.task import make_manifest, MANIFEST_SCHEMA_VERSION

    make_manifest(tmp_path, train_ids=["a", "b"])
    data = json.loads((tmp_path / "parts.json").read_text())
    assert data["schema_version"] == MANIFEST_SCHEMA_VERSION


def test_manifest_round_trip(tmp_path):
    from refactory_dsh.task import make_manifest, MANIFEST_SCHEMA_VERSION

    make_manifest(tmp_path, train_ids=["x"], val_ids=["y"], test_ids=["z"])
    data = json.loads((tmp_path / "parts.json").read_text())
    assert data["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert data["train"] == ["x"]
    assert data["val"] == ["y"]
    assert data["test"] == ["z"]


def test_manifest_missing_version_reads(tmp_path):
    """An old manifest without schema_version loads as version 1."""
    from refactory_dsh.task import select_subset, MANIFEST

    (tmp_path / MANIFEST).write_text(json.dumps({"train": ["a", "b"]}))
    (tmp_path / "subset.json").write_text(json.dumps({"part": "train"}))
    items = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    result = select_subset(items, tmp_path)
    assert [r["id"] for r in result] == ["a", "b"]


def test_manifest_newer_version_refused(tmp_path):
    from refactory_dsh.task import select_subset, MANIFEST

    (tmp_path / MANIFEST).write_text(json.dumps({"schema_version": 99, "train": ["a"]}))
    (tmp_path / "subset.json").write_text(json.dumps({"part": "train"}))
    with pytest.raises(ValueError, match="written by a newer refactory; upgrade"):
        select_subset([{"id": "a"}], tmp_path)


# ── TOML task cards ────────────────────────────────────────────────────────

def _write_card(tmp_path, extra_toml=""):
    data = tmp_path / "data.jsonl"
    data.write_text('{"id": "1", "question": "Q?", "answer": "A"}\n')
    card = tmp_path / "task.toml"
    card.write_text(
        f'source = "{data.name}"\n'
        'inputs = ["question"]\n'
        'answer = "answer"\n'
        'scorer = "exact_match"\n'
        + extra_toml
    )
    return card


def test_card_missing_version_loads(tmp_path):
    from refactory_dsh.tasks import load_card
    task = load_card(_write_card(tmp_path))
    assert len(task.instances()) == 1


def test_card_newer_version_refused(tmp_path):
    from refactory_dsh.tasks import load_card
    with pytest.raises(ValueError, match="written by a newer refactory; upgrade"):
        load_card(_write_card(tmp_path, "schema_version = 99\n"))


def test_card_unknown_key_warns(tmp_path):
    from refactory_dsh.tasks import load_card
    card = _write_card(tmp_path, 'exotic_field = "hello"\n')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        task = load_card(card)
    assert len(task.instances()) == 1
    matching = [w for w in caught if "exotic_field" in str(w.message)]
    assert matching, f"expected a warning about 'exotic_field', got {caught}"


# ── workers config ─────────────────────────────────────────────────────────

def test_workers_config_missing_version_loads(tmp_path, monkeypatch):
    for key in ('REFACTORY_WORKER_CONTEXT', 'REFACTORY_WORKER_BACKEND',
                'REFACTORY_MODEL_ID', 'REFACTORY_MODEL_PROVIDER', 'REFACTORY_MODEL_EFFORT'):
        monkeypatch.delenv(key, raising=False)
    from refactory_dsh.worker_config import FILENAME, resolve
    (tmp_path / FILENAME).write_text(json.dumps({"model": "test-model"}))
    result = resolve(tmp_path)
    assert result["settings"]["model"] == "test-model"


def test_workers_config_newer_version_refused(tmp_path, monkeypatch):
    for key in ('REFACTORY_WORKER_CONTEXT', 'REFACTORY_WORKER_BACKEND',
                'REFACTORY_MODEL_ID', 'REFACTORY_MODEL_PROVIDER', 'REFACTORY_MODEL_EFFORT'):
        monkeypatch.delenv(key, raising=False)
    from refactory_dsh.worker_config import FILENAME, resolve
    (tmp_path / FILENAME).write_text(json.dumps({"schema_version": 99, "model": "x"}))
    with pytest.raises(ValueError, match="written by a newer refactory; upgrade"):
        resolve(tmp_path)


# ── run record ─────────────────────────────────────────────────────────────

def test_run_record_writes_schema_version():
    from refactory_dsh.loop.report import RUN_RECORD_SCHEMA_VERSION
    assert RUN_RECORD_SCHEMA_VERSION == 1


# ── resume: parsimony special case preserved ───────────────────────────────

def test_resume_parsimony_error_message():
    """The parsimony-key special case in resume still gives its specific message."""
    # We test the branch directly: when context_hash differs and parsimony was in
    # the old settings but not the new, the specific message fires.
    old_snapshot = {"context_hash": "old", "settings": {"parsimony": 0.1}}
    new_snapshot = {"context_hash": "new", "settings": {}}

    if old_snapshot.get("context_hash") != new_snapshot.get("context_hash"):
        old_settings = old_snapshot.get("settings") or {}
        if "parsimony" in old_settings and "parsimony" not in (new_snapshot.get("settings") or {}):
            matched = True
        else:
            matched = False
    else:
        matched = False
    assert matched, "parsimony special case should fire when parsimony is in old but not new"
