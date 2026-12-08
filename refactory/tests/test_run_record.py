"""The run record: every field a finished run needs for reproducibility and citation.

A complete run must carry its code commit, dirty status, versions, model routing,
seeds, parts manifest hash, dataset identity, evaluator, and timing -- everything
needed to rerun the same search or cite it in a benchmark report.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh.loop import Loop, LoopConfig

MODE = "circle_packing/adaptive"

RUN_RECORD_FIELDS = {
    "schema_version",
    "git",
    "refactory_version",
    "python_version",
    "model",
    "provider",
    "effort",
    "node_routes",
    "role_routes",
    "optimizer",
    "evaluator",
    "worker_backend",
    "profile_schema_version",
    "method_packages",
    "seed",
    "strategy",
    "dataset",
    "edit_route",
    "parts_manifest_hash",
    "start_time",
    "end_time",
    "files",
}

GIT_FIELDS = {"commit", "dirty"}
DATASET_FIELDS = {"mode", "package", "package_version"}


def _config(root: Path, **overrides: object) -> LoopConfig:
    base = dict(epochs=2, batch_size=2, optimizer="random", seed=5, runs_root=root)
    base.update(overrides)
    return LoopConfig(**base)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def _finished_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    root = tmp_path_factory.mktemp("run-record") / "run"
    report = Loop(MODE, _config(root), project=Path(".")).run()
    return root, report


@pytest.fixture
def finished_run(_finished_run: tuple[Path, dict]) -> tuple[Path, dict]:
    root, report = _finished_run
    return root, copy.deepcopy(report)


def test_run_record_has_every_field(finished_run):
    _root, report = finished_run
    record = report["run_record"]
    assert set(record.keys()) == RUN_RECORD_FIELDS


def test_git_identity_has_commit_and_dirty(finished_run):
    _root, report = finished_run
    git = report["run_record"]["git"]
    assert set(git.keys()) == GIT_FIELDS
    if git["commit"] is not None:
        assert len(git["commit"]) == 40
    assert git["dirty"] is None or isinstance(git["dirty"], bool)


def test_dirty_checkout_is_flagged(tmp_path, monkeypatch):
    """A run in a directory with uncommitted changes must set dirty=True."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "--allow-empty", "-m", "init"],
                   capture_output=True, check=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "test",
                        "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "test",
                        "GIT_COMMITTER_EMAIL": "t@t"})
    (repo / "dirty.txt").write_text("uncommitted")
    from refactory_dsh.loop.report import _git_identity
    info = _git_identity(repo)
    assert info["dirty"] is True
    assert info["commit"] is not None


def test_clean_checkout_is_not_flagged(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "--allow-empty", "-m", "init"],
                   capture_output=True, check=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "test",
                        "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "test",
                        "GIT_COMMITTER_EMAIL": "t@t"})
    from refactory_dsh.loop.report import _git_identity
    info = _git_identity(repo)
    assert info["dirty"] is False


def test_versions_are_present(finished_run):
    _root, report = finished_run
    record = report["run_record"]
    assert record["python_version"] == (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    assert record["refactory_version"] is not None


def test_timing_is_recorded(finished_run):
    _root, report = finished_run
    record = report["run_record"]
    assert isinstance(record["start_time"], float)
    assert isinstance(record["end_time"], float)
    assert record["end_time"] >= record["start_time"]


def test_dataset_identity(finished_run):
    _root, report = finished_run
    dataset = report["run_record"]["dataset"]
    assert set(dataset.keys()) == DATASET_FIELDS
    assert dataset["mode"] == MODE


def test_seed_and_strategy(finished_run):
    _root, report = finished_run
    record = report["run_record"]
    assert record["seed"] == 5
    assert record["optimizer"] == "random"
    assert record["evaluator"] == "walker"
    assert record["strategy"] == "default"


def test_files_list(finished_run):
    root, report = finished_run
    for name in report["run_record"]["files"]:
        assert (root / name).exists() or name == "manifest.json", (
            f"run record names {name} but it does not exist in {root}")


def test_run_record_in_report_json(finished_run):
    root, _report = finished_run
    on_disk = json.loads((root / "report.json").read_text())
    assert "run_record" in on_disk
    assert set(on_disk["run_record"].keys()) == RUN_RECORD_FIELDS


def test_parts_manifest_hash_with_manifest(tmp_path):
    from refactory_dsh.loop.report import _parts_manifest_hash
    manifest = {"train": ["a", "c", "b"], "val": ["d", "e"]}
    hashes = _parts_manifest_hash(manifest)
    assert set(hashes.keys()) == {"train", "val"}
    assert all(len(h) == 64 for h in hashes.values())
    same = _parts_manifest_hash({"train": ["a", "c", "b"], "val": ["d", "e"]})
    assert hashes == same


def test_parts_manifest_hash_none_without_manifest():
    from refactory_dsh.loop.report import _parts_manifest_hash
    assert _parts_manifest_hash(None) is None


# ── mutation checks ──────────────────────────────────────────────────────


def test_mutation_removing_start_time_fails(finished_run):
    """MUTATION: drop _start_time recording. start_time would be None."""
    _root, report = finished_run
    assert report["run_record"]["start_time"] is not None


def test_mutation_removing_end_time_fails(finished_run):
    """MUTATION: drop end_time recording. end_time would be None or missing."""
    _root, report = finished_run
    assert report["run_record"]["end_time"] is not None


def test_mutation_removing_git_commit_detection(tmp_path):
    """MUTATION: drop git rev-parse call. commit would be None in a repo."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "--allow-empty", "-m", "init"],
                   capture_output=True, check=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "test",
                        "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "test",
                        "GIT_COMMITTER_EMAIL": "t@t"})
    from refactory_dsh.loop.report import _git_identity
    info = _git_identity(repo)
    assert info["commit"] is not None, "removing git rev-parse would leave commit=None"


def test_mutation_removing_dirty_detection(tmp_path):
    """MUTATION: drop git status call. dirty would be None, not True."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "--allow-empty", "-m", "init"],
                   capture_output=True, check=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "test",
                        "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "test",
                        "GIT_COMMITTER_EMAIL": "t@t"})
    (repo / "uncommitted.txt").write_text("x")
    from refactory_dsh.loop.report import _git_identity
    info = _git_identity(repo)
    assert info["dirty"] is True, "removing git status would leave dirty=None"


def test_mutation_manifest_hash_order_independent():
    """MUTATION: use unsorted ids. Same ids in different order must hash the same."""
    from refactory_dsh.loop.report import _parts_manifest_hash
    a = _parts_manifest_hash({"train": ["c", "a", "b"]})
    b = _parts_manifest_hash({"train": ["a", "b", "c"]})
    assert a == b, "removing sorted() in _parts_manifest_hash would break this"


def test_mutation_removing_run_record_from_payload(finished_run):
    """MUTATION: drop the run_record key from report.json. The field must exist."""
    root, _report = finished_run
    on_disk = json.loads((root / "report.json").read_text())
    assert "run_record" in on_disk, "removing the run_record line would break this"
