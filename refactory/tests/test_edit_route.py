"""End-to-end tests for the edit_route setting ("code" vs "graph").

Covers:
- a small run on each route, verifying report/journal carry the route
- a resume-mismatch refusal (start with one route, resume with the other)
- the graph route's winner can be adopted
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh.loop import Loop, LoopConfig, LoopError
from refactory_dsh.loop.edit_route import ROUTES, EditRoute

MODE = "circle_packing/adaptive"
ROOT = Path(__file__).resolve().parent.parent.parent


def _config(root: Path, **overrides: object) -> LoopConfig:
    base = dict(
        epochs=1, batch_size=2, optimizer="random", seed=5,
        runs_root=root, max_evaluations=4,
    )
    base.update(overrides)
    return LoopConfig(**base)  # type: ignore[arg-type]


# ── EditRoute object ─────────────────────────────────────────────────────

class TestEditRouteObject:
    def test_valid_routes(self):
        for name in ROUTES:
            route = EditRoute(name)
            assert route.name == name

    def test_invalid_route(self):
        with pytest.raises(ValueError, match="edit_route must be"):
            EditRoute("neither")

    def test_is_code(self):
        assert EditRoute("code").is_code
        assert not EditRoute("code").is_graph

    def test_is_graph(self):
        assert EditRoute("graph").is_graph
        assert not EditRoute("graph").is_code


# ── end-to-end: code route ───────────────────────────────────────────────

@pytest.fixture(scope="module")
def code_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    root = tmp_path_factory.mktemp("code-run")
    report = Loop(MODE, _config(root, edit_route="code"), project=Path(".")).run()
    return root, report


def test_code_route_completes(code_run):
    _root, report = code_run
    assert report["exit_ok"]
    assert report["evaluations"] >= 1


def test_code_route_records_edit_route_in_config(code_run):
    root, _report = code_run
    config = json.loads((root / "config.json").read_text())
    assert config["edit_route"] == "code"


def test_code_route_records_edit_route_in_journal(code_run):
    root, _report = code_run
    journal_lines = (root / "journal.jsonl").read_text().splitlines()
    start = next(
        (json.loads(line) for line in journal_lines
         if json.loads(line).get("event") == "start"),
        None,
    )
    assert start is not None
    assert start["config"]["edit_route"] == "code"


def test_code_route_records_edit_route_in_report(code_run):
    root, _report = code_run
    report = json.loads((root / "report.json").read_text())
    assert report.get("edit_route") == "code"


def test_code_route_records_edit_route_in_leaderboard(code_run):
    _root, report = code_run
    assert report.get("edit_route") == "code"


# ── end-to-end: graph route ─────────────────────────────────────────────

@pytest.fixture(scope="module")
def graph_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    root = tmp_path_factory.mktemp("graph-run")
    report = Loop(MODE, _config(root, edit_route="graph"), project=Path(".")).run()
    return root, report


def test_graph_route_completes(graph_run):
    _root, report = graph_run
    assert report["exit_ok"]
    assert report["evaluations"] >= 1


def test_graph_route_records_edit_route_in_config(graph_run):
    root, _report = graph_run
    config = json.loads((root / "config.json").read_text())
    assert config["edit_route"] == "graph"


def test_graph_route_records_edit_route_in_journal(graph_run):
    root, _report = graph_run
    journal_lines = (root / "journal.jsonl").read_text().splitlines()
    start = next(
        (json.loads(line) for line in journal_lines
         if json.loads(line).get("event") == "start"),
        None,
    )
    assert start is not None
    assert start["config"]["edit_route"] == "graph"


def test_graph_route_records_edit_route_in_report(graph_run):
    root, _report = graph_run
    report = json.loads((root / "report.json").read_text())
    assert report.get("edit_route") == "graph"


def test_graph_route_candidates_have_no_source(graph_run):
    """Graph-route candidates carry state but not source code."""
    _root, report = graph_run
    for row in report["leaderboard"]:
        assert row.get("source") in (None, "", ("", "", "", "")), (
            f"graph-route candidate {row['id']} carries source code"
        )


# ── both routes produce a scored leaderboard ─────────────────────────────

def test_both_routes_produce_scored_winners(code_run, graph_run):
    _, code_report = code_run
    _, graph_report = graph_run
    assert code_report["seed_score"] is not None
    assert graph_report["seed_score"] is not None
    assert code_report["best_score"] is not None
    assert graph_report["best_score"] is not None


# ── resume mismatch ──────────────────────────────────────────────────────

def test_resume_code_to_graph_is_refused(tmp_path):
    """A run started on the code route cannot be resumed on the graph route."""
    Loop(MODE, _config(tmp_path, edit_route="code"), project=Path(".")).run()
    with pytest.raises(LoopError, match="edit_route"):
        Loop(MODE, _config(tmp_path, edit_route="graph", resume=True),
             project=Path(".")).run()


def test_resume_graph_to_code_is_refused(tmp_path):
    """A run started on the graph route cannot be resumed on the code route."""
    Loop(MODE, _config(tmp_path, edit_route="graph"), project=Path(".")).run()
    with pytest.raises(LoopError, match="edit_route"):
        Loop(MODE, _config(tmp_path, edit_route="code", resume=True),
             project=Path(".")).run()


def test_resume_same_route_is_allowed(tmp_path):
    """Resuming on the same route works."""
    Loop(MODE, _config(tmp_path, edit_route="code", epochs=1),
         project=Path(".")).run()
    report = Loop(MODE, _config(tmp_path, edit_route="code", epochs=2, resume=True),
                  project=Path(".")).run()
    assert report["exit_ok"]


# ── adoption: graph route ────────────────────────────────────────────────

def test_graph_route_winner_can_be_adopted(tmp_path):
    """The winner of a graph-route run can be adopted."""
    from refactory_dsh.adopt import adopt, best

    root = tmp_path / "run"
    Loop(MODE, _config(root, edit_route="graph"), project=ROOT).run()
    winner = best(root)
    assert winner["state"]
    assert winner["score"] is not None
    result = adopt(root, as_name="graph_adopted", project=tmp_path)
    assert result["adopted_from"] == MODE
    assert (tmp_path / ".factory" / "packages" / "graph_adopted" / "mode.py").exists()


# ── LoopConfig round-trip ────────────────────────────────────────────────

def test_edit_route_round_trips_through_config():
    for route in ROUTES:
        cfg = LoopConfig(edit_route=route)
        d = cfg.to_dict()
        assert d["edit_route"] == route
        restored = LoopConfig.from_dict(d)
        assert restored.edit_route == route
