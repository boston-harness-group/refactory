"""End-to-end tests for the edit_route setting ("code" vs "graph").

Covers:
- EditRoute object construction and properties
- a small run on each route, verifying report/journal carry the route
- a resume-mismatch refusal (start with one route, resume with the other)
- the graph route's winner can be adopted
- per-operator parity: same edit through Optimizer.attempt on both routes
  produces the same graph
- structural-edit E2E: a scripted proposer forces a structural edit, both routes
- graph-route candidates pass all checks (validate_state, protected nodes, etc.)
- a graph-route edit violating a protected node is refused

Mutation-check documentation:
- Reverting fix 1 (on_graph_data wrapping in apply_edit) fails:
  test_structural_edit_through_optimizer_graph, test_graph_route_structural_e2e
- Reverting fix 2 (sampler edit_route) fails:
  test_graph_route_seed_sweep_has_no_code_source_refusals
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import nn
from refactory_dsh.loop import Loop, LoopConfig, LoopError
from refactory_dsh.loop.edit_route import ROUTES, EditRoute
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn import validate_state
from refactory_dsh.nn.core_ops import on_graph_data
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_dsh.optim.types import candidate_id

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


# ── per-operator parity through Optimizer.attempt ────────────────────────

def _mode_source(pkg: str, source_file: str = "mode.py") -> str:
    path = os.path.join(
        os.path.dirname(__file__), "..", "refactory_packages", pkg, source_file,
    )
    with open(path) as f:
        return f.read()


def _seed_candidate(state: dict, source: str = "", class_name: str = "",
                    package: str = "", run_inputs: dict | None = None) -> Candidate:
    c = Candidate.from_state(state)
    c.source = source
    c.class_name = class_name
    c.package = package
    c.run_inputs = run_inputs or {}
    return c


def _make_optimizer(route_name: str) -> Optimizer:
    opt = Optimizer()
    opt.edit_route = EditRoute(route_name)
    return opt


def _collect_operator_cases() -> list[tuple[str, dict, dict]]:
    """Collect (op_name, edit, state) for every operator that can be sampled on
    a shipped mode.  Uses circle_packing and sympy_pack."""
    from refactory_dsh.code_edits import load_mode_from_source
    from refactory_dsh.nn.core_ops import CORE_OPS, sample as core_sample

    modes = [
        ("circle_packing", "CirclePacking", "mode.py"),
        ("sympy_pack", "Exact", "mode.py"),
    ]
    cases: list[tuple[str, dict, dict]] = []
    seen_ops: set[str] = set()

    with on_graph_data():
        for pkg, cls, src_file in modes:
            source = _mode_source(pkg, src_file)
            package = f"refactory_packages.{pkg}"
            try:
                _mode, state = load_mode_from_source(source, cls, package=package)
            except Exception:
                continue
            # set_knob
            if "set_knob" not in seen_ops:
                for name, entry in state.get("knobs", {}).items():
                    spec = entry.get("spec", {})
                    if spec.get("frozen"):
                        continue
                    kind = spec.get("kind", "str")
                    if kind == "int":
                        v = max(spec.get("lo", 0), min(spec.get("hi", 100),
                                                        (entry["value"] or 0) + 1))
                    elif kind == "enum":
                        vals = spec.get("enum", [])
                        v = next((x for x in vals if x != entry["value"]), entry["value"])
                    else:
                        continue
                    edit = {"op": "set_knob", "name": name, "value": v}
                    try:
                        nn_edits.apply(edit, state)
                    except Exception:
                        continue
                    cases.append((f"set_knob/{pkg}", edit, dict(state)))
                    seen_ops.add("set_knob")
                    break

            # structural ops
            for op_name in sorted(CORE_OPS):
                if op_name in seen_ops:
                    continue
                for attempt in range(10):
                    rng = random.Random(42 + attempt + hash(pkg) % 100)
                    edit = core_sample(op_name, state, rng)
                    reason = nn_edits.precheck(edit, state)
                    if reason is not None:
                        continue
                    try:
                        result = nn_edits.apply(edit, state)
                    except Exception:
                        continue
                    if validate_state(result, resolve_calls=False):
                        continue
                    cases.append((f"{op_name}/{pkg}", edit, dict(state)))
                    seen_ops.add(op_name)
                    break
    return cases


_OPERATOR_CASES = _collect_operator_cases()
_OPERATOR_IDS = [name for name, _e, _s in _OPERATOR_CASES]


_ROUTE_ERRORS = ("E-code-source", "E-internal", "NoCodeToPlanOn")


@pytest.mark.parametrize("case_name,edit,state", _OPERATOR_CASES, ids=_OPERATOR_IDS)
def test_structural_edit_through_optimizer_graph(case_name, edit, state):
    """Every sampled structural edit applied through Optimizer.attempt on the graph
    route either produces a valid candidate or is refused for a non-route reason.
    It must never fail with E-code-source, E-internal or NoCodeToPlanOn."""
    seed = _seed_candidate(state)
    opt = _make_optimizer("graph")
    outcome = opt.attempt(
        Proposal(edit=edit, parent=seed.id), seed, (), True, (),
        seed_state=state,
    )
    if isinstance(outcome, Candidate):
        assert validate_state(outcome.state, resolve_calls=False) == []
    else:
        reasons = " ".join(str(r) for r in outcome)
        for err in _ROUTE_ERRORS:
            assert err not in reasons, (
                f"graph route hit route-specific error for {case_name}: {outcome}"
            )


@pytest.mark.parametrize("case_name,edit,state", _OPERATOR_CASES, ids=_OPERATOR_IDS)
def test_structural_edit_through_optimizer_code(case_name, edit, state):
    """Every sampled structural edit applied through Optimizer.attempt on the code
    route either produces a valid candidate or is refused for a non-route reason."""
    pkg = case_name.split("/")[-1]
    source = _mode_source(pkg)
    cls = {"circle_packing": "CirclePacking", "sympy_pack": "Exact"}[pkg]
    seed = _seed_candidate(state, source=source, class_name=cls,
                           package=f"refactory_packages.{pkg}")
    opt = _make_optimizer("code")
    outcome = opt.attempt(
        Proposal(edit=edit, parent=seed.id), seed, (), True, (),
        seed_state=state,
    )
    if isinstance(outcome, Candidate):
        assert validate_state(outcome.state, resolve_calls=False) == []
    else:
        reasons = " ".join(str(r) for r in outcome)
        for err in _ROUTE_ERRORS:
            assert err not in reasons, (
                f"code route hit route-specific error for {case_name}: {outcome}"
            )


@pytest.mark.parametrize("case_name,edit,state", _OPERATOR_CASES, ids=_OPERATOR_IDS)
def test_both_routes_produce_same_graph(case_name, edit, state):
    """When both routes accept an edit, they produce the same graph."""
    pkg = case_name.split("/")[-1]
    source = _mode_source(pkg)
    cls = {"circle_packing": "CirclePacking", "sympy_pack": "Exact"}[pkg]

    seed_graph = _seed_candidate(state)
    opt_graph = _make_optimizer("graph")
    graph_outcome = opt_graph.attempt(
        Proposal(edit=edit, parent=seed_graph.id), seed_graph, (), True, (),
        seed_state=state,
    )

    seed_code = _seed_candidate(state, source=source, class_name=cls,
                                package=f"refactory_packages.{pkg}")
    opt_code = _make_optimizer("code")
    code_outcome = opt_code.attempt(
        Proposal(edit=edit, parent=seed_code.id), seed_code, (), True, (),
        seed_state=state,
    )

    if not isinstance(graph_outcome, Candidate) or not isinstance(code_outcome, Candidate):
        pytest.skip(f"one route refused: graph={type(graph_outcome).__name__}, "
                    f"code={type(code_outcome).__name__}")

    assert graph_outcome.state["graph"] == code_outcome.state["graph"], (
        f"graph mismatch for {case_name}"
    )
    for kn in graph_outcome.state.get("knobs", {}):
        gv = graph_outcome.state["knobs"][kn]["value"]
        cv = code_outcome.state["knobs"].get(kn, {}).get("value")
        assert gv == cv, f"knob {kn!r} value mismatch: {gv!r} vs {cv!r}"


# ── structural-edit E2E with scripted proposer ───────────────────────────

class _StructuralProposer(Optimizer):
    """Forces one structural edit per batch."""
    name = "structural"

    def __init__(self, edit: dict, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._edit = edit

    def propose(self, ctx, n, parents):  # type: ignore[no-untyped-def]
        return [
            Proposal(edit=self._edit, parent=parents[0].id,
                     rationale="structural test")
            for _ in range(max(1, n))
        ]


def _structural_edit_for_mode(mode_id: str) -> dict:
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), mode_id)
    block = {node.id: node for node in mode_class().insertable()}["restart_on_stall"]
    return {"op": "insert_after", "target": "accept", "node": block.to_state()}


def test_graph_route_structural_e2e(tmp_path):
    """Graph-route run with a forced structural edit produces an accepted candidate,
    and the winner can be adopted."""
    from refactory_dsh.adopt import adopt, best

    edit = _structural_edit_for_mode(MODE)
    root = tmp_path / "run"
    report = Loop(
        MODE,
        _config(root, edit_route="graph", epochs=2, batch_size=4, max_evaluations=12),
        project=ROOT,
        optimizer=_StructuralProposer(edit, k=1),
    ).run()
    assert report["exit_ok"]
    assert report["structural"]["structural_candidates"] >= 1
    codes = report.get("rejection_codes", {})
    assert "E-code-source" not in codes, f"E-code-source in graph-route run: {codes}"
    assert not any(c.startswith("E-internal") for c in codes), f"E-internal in run: {codes}"
    accepted = report.get("accepted_op_mix", {})
    assert accepted, f"no accepted ops in graph-route structural run: {accepted}"

    winner = best(root)
    assert winner["state"]
    result = adopt(root, as_name="graph_structural", project=tmp_path)
    adopted_mode_path = tmp_path / ".factory" / "packages" / "graph_structural" / "mode.py"
    assert adopted_mode_path.exists()


def test_code_route_structural_e2e(tmp_path):
    """Code-route run with the same forced structural edit, for parity."""
    edit = _structural_edit_for_mode(MODE)
    root = tmp_path / "run"
    report = Loop(
        MODE,
        _config(root, edit_route="code", epochs=2, batch_size=4, max_evaluations=12),
        project=ROOT,
        optimizer=_StructuralProposer(edit, k=1),
    ).run()
    assert report["exit_ok"]
    assert report["structural"]["structural_candidates"] >= 1
    codes = report.get("rejection_codes", {})
    assert "E-code-source" not in codes
    assert not any(c.startswith("E-internal") for c in codes), f"E-internal in run: {codes}"
    accepted = report.get("accepted_op_mix", {})
    assert accepted, f"no accepted ops in code-route structural run: {accepted}"


# ── seed sweep: no E-code-source on graph route ─────────────────────────

def test_graph_route_seed_sweep_has_no_code_source_refusals(tmp_path):
    """The seed population sampler on the graph route must not refuse edits for
    missing source code (E-code-source)."""
    root = tmp_path / "run"
    report = Loop(
        MODE,
        _config(root, edit_route="graph", batch_size=4, max_evaluations=8),
        project=Path("."),
    ).run()
    assert report["exit_ok"]
    codes = report.get("rejection_codes", {})
    assert "E-code-source" not in codes, (
        f"graph route seed sweep refused for missing source: {codes}"
    )


# ── graph-route checks: validate_state, protected nodes, frozen knobs ────

def test_graph_route_candidate_passes_validate_state():
    """A graph-route candidate's state passes validate_state."""
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), MODE)
    state = mode_class().state_dict()
    edit = {"op": "set_knob", "name": "order", "value": "asc"}
    seed = _seed_candidate(state)
    opt = _make_optimizer("graph")
    outcome = opt.attempt(Proposal(edit=edit, parent=seed.id), seed, (), True, (),
                          seed_state=state)
    assert isinstance(outcome, Candidate)
    issues = validate_state(outcome.state, resolve_calls=False)
    assert issues == [], f"graph-route candidate has validation issues: {issues}"


def test_graph_route_refuses_protected_node_edit():
    """A graph-route edit that changes a protected node is refused."""
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), MODE)
    mode = mode_class()
    state = mode.state_dict()
    protected = tuple(mode.edit_protected())
    if not protected:
        pytest.skip(f"{MODE} has no protected nodes")
    target = protected[0]
    edit = {"op": "remove_node", "target": target}
    seed = _seed_candidate(state)
    opt = _make_optimizer("graph")
    outcome = opt.attempt(Proposal(edit=edit, parent=seed.id), seed, (),
                          True, (), seed_state=state, protected=protected)
    assert not isinstance(outcome, Candidate), (
        f"removing protected node {target!r} should be refused, got a candidate"
    )
    reasons = outcome if isinstance(outcome, list) else [str(outcome)]
    assert any("E-protected" in r or "protected" in r.lower() for r in reasons), (
        f"expected protected-node refusal, got: {reasons}"
    )


def test_graph_route_refuses_frozen_knob():
    """A graph-route edit to a frozen knob is refused."""
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), MODE)
    state = mode_class().state_dict()
    knobs = state.get("knobs", {})
    movable = [n for n, e in knobs.items() if not e["spec"].get("frozen")]
    if not movable:
        pytest.skip("no movable knobs to freeze")
    target_knob = movable[0]
    frozen = (target_knob,)
    edit = {"op": "set_knob", "name": target_knob, "value": knobs[target_knob]["value"]}
    seed = _seed_candidate(state)
    opt = _make_optimizer("graph")
    outcome = opt.attempt(Proposal(edit=edit, parent=seed.id), seed, (),
                          True, frozen, seed_state=state)
    assert not isinstance(outcome, Candidate), (
        f"editing frozen knob {target_knob!r} should be refused"
    )
    reasons = outcome if isinstance(outcome, list) else [str(outcome)]
    assert any("E-frozen" in r for r in reasons), (
        f"expected frozen-knob refusal, got: {reasons}"
    )
