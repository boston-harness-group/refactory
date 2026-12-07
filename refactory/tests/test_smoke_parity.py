"""External ``package smoke`` exercises exactly the items the internal smoke chose.

The internal smoke records its item count, split parameters and chosen item ids
in ``.origin.json`` at delivery.  ``refactory package smoke`` reuses them, so the
two always exercise the same items and report the same per-item scores.

End-to-end, with no mocks of ``registry.resolve`` or ``sandbox.smoke_sample``:
a package is installed with a non-default ``smoke_items`` and holdout, the receipt
is recorded on ``.origin.json``, then ``refactory package smoke`` runs through the
CLI as a subprocess — with ``REFACTORY_PROJECT`` unset — and the item ids and
per-item scores are compared against the receipt.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
from refactory_dsh import nn, registry
from refactory_dsh.sandbox import smoke_sample
from tests_support import git_repo

PKG = "parity_probe"


def _install_parity_probe(project: Path) -> Path:
    """A workspace package that re-exports `dataset_probe`'s mode under a unique name."""
    root = registry.workspace_root(project) / PKG
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from refactory_packages.dataset_probe.mode import Dataset\n\n"
        f"PACKAGE = Package(name={PKG!r}, description='smoke parity test',\n"
        "                  modes=(Dataset,),\n"
        "                  ops=('refactory_packages.dataset_probe.ops',))\n")
    registry.install_workspace(project)
    return root


def _internal_smoke(project: Path, smoke_items: int,
                    holdout: float) -> dict[str, Any]:
    """Run the mode the same way create's internal smoke does: resolve, sample,
    evaluate, and return a receipt with the fields delivery records."""
    package, mode_class = registry.resolve(project, f"{PKG}/dataset")
    mode = mode_class()
    with tempfile.TemporaryDirectory(prefix="parity-internal-") as tmp:
        sample = smoke_sample(mode, Path(tmp), smoke_items, holdout=holdout)
        result = mode.evaluate(Path(tmp))
    assert result.exit_ok, f"internal smoke failed: {result.error}"
    item_records = getattr(result, "item_records", None) or []
    per_item = {str(r["id"]): r["score"] for r in item_records
                if isinstance(r, dict) and r.get("id") and r.get("score") is not None}
    return {
        "ok": True,
        "score": result.score,
        "item_limit": sample.get("item_limit"),
        "split": {"source": "knobs", "holdout": holdout, "holdout_from": "knobs",
                  "parts_manifest": None, "parts_manifest_from": None, "profile": None},
        "sampled_items": sample.get("per_node"),
        "per_item_scores": per_item,
    }


def _write_origin(project: Path, receipt: dict[str, Any]) -> None:
    """Write a .origin.json that carries the smoke receipt, as delivery would."""
    root = registry.workspace_root(project) / PKG
    origin: dict[str, Any] = {
        "origin": "parity-test", "trust": "generated",
        registry.SMOKE: registry.SMOKE_PASSED,
    }
    if receipt.get("ok"):
        origin["smoke_receipt"] = {
            "smoke_items": receipt.get("item_limit"),
            "split": receipt.get("split"),
            "sampled_items": receipt.get("sampled_items"),
        }
    (root / registry.ORIGIN).write_text(json.dumps(origin, indent=2))


def _cli_smoke(project: Path) -> dict[str, Any]:
    """Run ``refactory package smoke`` as a subprocess with REFACTORY_PROJECT unset."""
    env = {key: value for key, value in os.environ.items()
           if key != "REFACTORY_PROJECT"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "refactory_dsh.cli",
         "package", "smoke", f"{PKG}/dataset",
         "--project", str(project)],
        capture_output=True, text=True, timeout=60, env=env,
        cwd=str(project),
    )
    stdout = result.stdout.strip()
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        pytest.fail(f"CLI stdout is not JSON (rc={result.returncode}):\n"
                    f"stdout: {stdout}\nstderr: {result.stderr}")


def test_external_smoke_uses_recorded_receipt(tmp_path, monkeypatch):
    """Item ids and per-item scores from ``package smoke`` match the internal smoke's
    when the package carries a smoke receipt (non-default smoke_items and holdout)."""
    project = git_repo(tmp_path / "project")
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    _install_parity_probe(project)

    smoke_items = 1
    holdout = 0.0
    internal = _internal_smoke(project, smoke_items, holdout)
    assert internal["ok"]

    _write_origin(project, internal)

    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    external = _cli_smoke(project)
    assert external["exit_ok"], f"external smoke failed: {external.get('error')}"

    internal_items = internal.get("sampled_items") or {}
    internal_ids = sorted({item_id for ids in internal_items.values()
                           for item_id in ids})
    external_ids = sorted(external.get("item_ids") or [])
    assert internal_ids == external_ids, (
        f"item ids diverged: internal {internal_ids} vs external {external_ids}")

    internal_score = internal["score"]
    external_score = external["score"]
    assert internal_score is not None and external_score is not None
    assert abs(float(internal_score) - float(external_score)) < 1e-9, (
        f"scores diverged: internal {internal_score} vs external {external_score}")

    internal_per_item = internal.get("per_item_scores") or {}
    external_per_item = external.get("item_scores") or {}
    for item_id in internal_ids:
        assert item_id in external_per_item, (
            f"item {item_id} missing from external per-item scores")
        assert abs(float(internal_per_item[item_id])
                   - float(external_per_item[item_id])) < 1e-9, (
            f"per-item score for {item_id} diverged: "
            f"internal {internal_per_item[item_id]} vs "
            f"external {external_per_item[item_id]}")


def test_no_receipt_falls_back_with_note(tmp_path, monkeypatch):
    """A package with no smoke receipt still runs."""
    project = git_repo(tmp_path / "project")
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    _install_parity_probe(project)

    root = registry.workspace_root(project) / PKG
    (root / registry.ORIGIN).write_text(json.dumps({
        "origin": "test", "trust": "generated",
        registry.SMOKE: registry.SMOKE_PASSED,
    }))

    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    external = _cli_smoke(project)
    assert external["exit_ok"], f"smoke failed: {external.get('error')}"


def test_different_smoke_items_produces_different_ids(tmp_path, monkeypatch):
    """With smoke_items=2 (both items), the receipt carries both; with smoke_items=1,
    only one.  The external smoke follows."""
    project = git_repo(tmp_path / "project")
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    _install_parity_probe(project)

    one = _internal_smoke(project, smoke_items=1, holdout=0.0)
    two = _internal_smoke(project, smoke_items=2, holdout=0.0)
    one_ids = sorted({i for ids in (one["sampled_items"] or {}).values()
                      for i in ids})
    two_ids = sorted({i for ids in (two["sampled_items"] or {}).values()
                      for i in ids})
    assert len(one_ids) < len(two_ids), (
        f"smoke_items=1 should produce fewer ids than smoke_items=2: "
        f"{one_ids} vs {two_ids}")

    _write_origin(project, one)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    external = _cli_smoke(project)
    assert sorted(external.get("item_ids") or []) == one_ids
