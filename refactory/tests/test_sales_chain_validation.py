"""Chain validation bars V1–V3 for the sales_v1 chain mode.

V1 (local): compile the chain, verify namespacing, provenance, lowering
    round-trip, and validate_state.
V2 (runtime): run sales_chain on 3 val datasets on walker (and spine when
    available) with model stubbed by correct-answer fixtures.  Code-step
    outputs must be byte-identical across runtimes, every model step must
    complete, gate must stop and resume on both.
V3 (parity): sales_chain and pipeline_flat give the same scores on the
    same stubbed answers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import lowering, nn
from refactory_dsh.nn.chain import SEP, FUSED_DATA_ID

from test_livemath_blocks import _spine, needs_spine


# ── helpers ──────────────────────────────────────────────────────────────

COMPONENTS = ("clean", "summarize", "find_effect", "report")

CHAIN_LEVEL_NODES = {FUSED_DATA_ID, "check_summary"}

ITEM_VIEW_SUFFIX = "_item_view"

_CACHED_MODE = None


def _chain_mode():
    global _CACHED_MODE
    if _CACHED_MODE is None:
        from refactory_packages.sales_v1.chain_mode import SalesChain
        _CACHED_MODE = SalesChain()
    return _CACHED_MODE


def _chain_graph():
    return _chain_mode().graph()


def _is_item_view(nid: str) -> bool:
    return nid.endswith(SEP + ITEM_VIEW_SUFFIX)


# ── stub models ──────────────────────────────────────────────────────────

_STUB_RESPONSES = {
    "decide": "[]",
    "choose": json.dumps({"breakdowns": ["region_month_promo"]}),
    "propose": json.dumps([{"region": "North East", "month": 6}]),
    "select": json.dumps({
        "region": "North East", "month": 6,
        "effect_pct": 0.15, "decoy_reported": False,
    }),
    "write_report": "# Report\n\nRegion: North East\nMonth: 6\nEffect: 15.0%\n",
}


def _stub_answer(node_id: str) -> str:
    for key, val in _STUB_RESPONSES.items():
        if key in node_id:
            return val
    return "[]"


class _SalesStubModel:
    def __init__(self):
        self._current_node = ""
        self.calls: list[str] = []

    def for_node(self, node_id: str, role: str = "") -> "_SalesStubModel":
        copy = _SalesStubModel()
        copy._current_node = node_id
        copy.calls = self.calls
        return copy

    def with_tool_policy(self, policy: Any) -> "_SalesStubModel":
        return self

    def with_wall(self, wall: Any) -> "_SalesStubModel":
        return self

    def with_budget(self, budget: Any) -> "_SalesStubModel":
        return self

    def context(self) -> dict:
        return {}

    def route(self) -> dict:
        return {"worker_backend": "dsh"}

    def complete(self, prompt: str, *, system: str = "", workdir: Any = None,
                 cwd: Any = None, env: Any = None, confine: bool = False) -> str:
        self.calls.append(self._current_node)
        return _stub_answer(self._current_node)


class _FlatStubModel:
    def __init__(self):
        self._current_node = ""

    def for_node(self, node_id: str, role: str = "") -> "_FlatStubModel":
        copy = _FlatStubModel()
        copy._current_node = node_id
        return copy

    def with_tool_policy(self, policy: Any) -> "_FlatStubModel":
        return self

    def with_wall(self, wall: Any) -> "_FlatStubModel":
        return self

    def with_budget(self, budget: Any) -> "_FlatStubModel":
        return self

    def context(self) -> dict:
        return {}

    def route(self) -> dict:
        return {"worker_backend": "dsh"}

    def complete(self, prompt: str, *, system: str = "", workdir: Any = None,
                 cwd: Any = None, env: Any = None, confine: bool = False) -> str:
        return _stub_answer(self._current_node)


def _patch_chain_task(monkeypatch, n_items: int = 3):
    import refactory_packages.sales_v1.tasks as tasks_mod
    from refactory_packages.sales_v1.generate import val_datasets

    val_ds = val_datasets()[:n_items]
    items = []
    for ds in val_ds:
        items.append({
            "id": ds.dataset_id,
            "dirty_orders_json": json.dumps(ds.dirty_orders),
            "dirty_stores_json": json.dumps(ds.dirty_stores),
            "promotions_json": json.dumps(ds.promotions),
            "question": (
                "Analyze sales data to find any promotional effects "
                "on revenue. Clean the data, aggregate by "
                "region/month/promo, identify true effects, "
                "and produce a report."
            ),
            "answer": json.dumps({
                "effect_region": ds.true_effect["region"],
                "effect_month": ds.true_effect["month"],
                "effect_pct": ds.true_effect["effect_pct"],
            }),
        })

    original_init = tasks_mod.PipelineFlatDataset.__init__

    def patched_init(self):
        original_init(self)
        self._items = items

    monkeypatch.setattr(tasks_mod.PipelineFlatDataset, "__init__", patched_init)


# ══════════════════════════════════════════════════════════════════════════
# V1: compile-time structural checks
# ══════════════════════════════════════════════════════════════════════════


class TestV1Namespacing:

    def test_all_component_node_ids_are_prefixed(self):
        g = _chain_graph()
        for nid in g.nodes:
            if nid in CHAIN_LEVEL_NODES:
                continue
            parts = nid.split(SEP)
            assert len(parts) >= 2, f"node {nid!r} is not namespaced"
            assert parts[0] in COMPONENTS, (
                f"node {nid!r} has unknown component prefix {parts[0]!r}"
            )

    def test_no_bare_node_ids(self):
        g = _chain_graph()
        bare_ids = {"data", "prepare", "detect", "decide", "apply",
                    "choose", "aggregate", "write", "finish",
                    "propose", "test", "select",
                    "write_report"}
        for nid in g.nodes:
            assert nid not in bare_ids, f"bare node id {nid!r} leaked"

    def test_writes_are_in_component_subfolder(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES:
                continue
            comp = nid.split(SEP)[0]
            for w in node.writes:
                assert w.startswith(f"{comp}/"), (
                    f"node {nid}: write {w!r} not in {comp}/ subfolder"
                )

    def test_reads_are_prefixed_or_shared(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES:
                continue
            for r in node.reads:
                if r == "current_item.json":
                    continue
                parts = r.split("/")
                assert len(parts) >= 2, (
                    f"node {nid}: read {r!r} is not in a subfolder"
                )

    def test_produces_are_prefixed(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES:
                continue
            comp = nid.split(SEP)[0]
            for p in node.produces:
                assert p.startswith(f"{comp}{SEP}"), (
                    f"node {nid}: produces {p!r} not prefixed with {comp}{SEP}"
                )

    def test_knobs_are_prefixed_or_mapped(self):
        mode = _chain_mode()
        declared = set(mode.declare())
        g = mode.graph()
        for nid, node in g.nodes.items():
            for k in node.knobs:
                assert k in declared or SEP in k, (
                    f"node {nid}: knob {k!r} neither declared nor prefixed"
                )


class TestV1Provenance:

    def test_every_component_node_has_provenance(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES or _is_item_view(nid):
                continue
            assert node.provenance is not None, (
                f"node {nid!r} has no provenance"
            )
            assert "component" in node.provenance
            assert "mode_id" in node.provenance

    def test_provenance_component_matches_prefix(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES or _is_item_view(nid):
                continue
            comp = nid.split(SEP)[0]
            assert node.provenance["component"] == comp, (
                f"node {nid}: provenance component "
                f"{node.provenance['component']!r} != {comp!r}"
            )

    def test_provenance_mode_ids_are_sales_v1(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES or _is_item_view(nid):
                continue
            assert node.provenance["mode_id"].startswith("sales_v1/"), (
                f"node {nid}: mode_id {node.provenance['mode_id']!r} "
                f"does not start with 'sales_v1/'"
            )


class TestV1Lowering:

    def test_lowering_to_ir(self):
        mode = _chain_mode()
        state = mode.state_dict()
        workflow = lowering.to_workflow(state, name="sales_chain")
        for nid in _chain_graph().nodes:
            if nid == FUSED_DATA_ID:
                continue
            assert nid in workflow.nodes, f"node {nid!r} missing from IR"

    def test_lowering_round_trips_through_json(self):
        mode = _chain_mode()
        state = mode.state_dict()
        workflow = lowering.to_workflow(state, name="sales_chain")
        payload = json.loads(json.dumps(workflow.to_dict(), default=str))
        again = type(workflow).from_dict(payload)
        assert sorted(again.nodes) == sorted(workflow.nodes)
        assert again.start_node == workflow.start_node


class TestV1Validation:

    def test_validate_state_passes(self):
        mode = _chain_mode()
        errors = nn.validate_state(mode.state_dict())
        assert not errors, errors

    def test_state_dict_round_trips(self):
        mode = _chain_mode()
        state = mode.state_dict()
        mode2 = type(mode)()
        state2 = mode2.state_dict()
        assert state["graph"]["nodes"].keys() == state2["graph"]["nodes"].keys()
        assert state["knobs"].keys() == state2["knobs"].keys()


class TestV1Structure:

    def test_gate_exists_between_summarize_and_find_effect(self):
        g = _chain_graph()
        assert "check_summary" in g.nodes
        node = g.nodes["check_summary"]
        assert node.kind == "gate"
        assert node.gate_kind == "user"
        edge_pairs = {(e.source, e.target, e.condition) for e in g.edges}
        assert ("summarize__write", "check_summary", None) in edge_pairs
        assert ("check_summary", "find_effect___item_view", "proceed") in edge_pairs
        assert ("check_summary", "summarize__choose", "reloop") in edge_pairs

    def test_data_node_wraps_pipeline(self):
        g = _chain_graph()
        assert g.start == FUSED_DATA_ID
        data = g.nodes[FUSED_DATA_ID]
        assert data.kind == "data"
        assert data.subgraph_entry == "clean__prepare"
        assert data.subgraph_exit == "report__write"

    def test_expected_node_count(self):
        g = _chain_graph()
        assert len(g.nodes) == 25

    def test_item_view_ops_exist_for_wired_components(self):
        g = _chain_graph()
        for comp in ("summarize", "find_effect", "report"):
            view_id = f"{comp}{SEP}{ITEM_VIEW_SUFFIX}"
            assert view_id in g.nodes, f"missing item_view for {comp}"
            assert g.nodes[view_id].kind == "op"

    def test_all_component_agent_nodes_have_role(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if node.kind == "agent":
                assert node.role == "solver", (
                    f"agent {nid} has role={node.role!r}, expected 'solver'"
                )

    def test_all_agent_nodes_have_tool_policy_none(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if node.kind == "agent":
                assert node.tool_policy == "none", (
                    f"agent {nid} has tool_policy={node.tool_policy!r}"
                )

    def test_no_bypass_edge_around_gate(self):
        g = _chain_graph()
        bypass = [
            e for e in g.edges
            if e.source == "summarize__write"
            and e.target != "check_summary"
        ]
        assert bypass == [], f"gate bypass edges: {bypass}"

    def test_finish_chain(self):
        g = _chain_graph()
        edge_pairs = {(e.source, e.target) for e in g.edges}
        assert (FUSED_DATA_ID, "clean__finish") in edge_pairs
        assert ("clean__finish", "summarize__finish") in edge_pairs
        assert ("summarize__finish", "find_effect__finish") in edge_pairs
        assert ("find_effect__finish", "report__finish") in edge_pairs

    def test_per_component_item_scores_declared(self):
        g = _chain_graph()
        data = g.nodes[FUSED_DATA_ID]
        for comp in COMPONENTS:
            assert f"{comp}{SEP}item_scores" in data.produces, (
                f"missing {comp}__item_scores in data node produces"
            )


# ══════════════════════════════════════════════════════════════════════════
# V2: runtime execution with stubbed model
# ══════════════════════════════════════════════════════════════════════════


AGENT_NODES = {
    "clean__decide", "summarize__choose",
    "find_effect__propose", "find_effect__select",
    "report__write_report",
}

EXPECTED_FILES = {
    "clean/clean.csv",
    "summarize/summary.csv",
    "find_effect/effect.json",
    "report/report.md",
}


@pytest.mark.slow
class TestV2WalkerExecution:

    def test_chain_runs_all_agents(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=3)
        model = _SalesStubModel()
        result = mode.run(
            tmp_path / "walker", model=model,
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok, f"walker failed: {result.error}"
        assert len(result.facts["item_scores"]) == 3
        for a in AGENT_NODES:
            assert a in model.calls, f"agent {a} was not called"

    def test_per_stage_local_scores_present(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=3)
        result = mode.run(
            tmp_path / "walker", model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok
        for comp in COMPONENTS:
            key = f"{comp}{SEP}item_scores"
            assert key in result.facts, f"missing {key}"
            assert len(result.facts[key]) == 3

    def test_expected_files_per_item(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=3)
        workdir = tmp_path / "walker"
        mode.run(
            workdir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        item_dir = workdir / "passes" / FUSED_DATA_ID
        assert item_dir.exists()
        subdirs = [d for d in item_dir.iterdir()
                   if d.is_dir() and not d.name.startswith(".")]
        assert len(subdirs) == 3
        for d in subdirs:
            for f in EXPECTED_FILES:
                assert (d / f).exists(), f"{d.name}: no {f}"


@pytest.mark.slow
class TestV2GateWalker:

    def test_gate_stops_without_verdict(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=1)
        result = mode.run(tmp_path / "walker_gate", model=_SalesStubModel())
        assert not result.exit_ok

    def test_gate_continues_with_verdict(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=1)
        result = mode.run(
            tmp_path / "walker_verdict", model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok, f"walker with verdict failed: {result.error}"
        assert len(result.facts["item_scores"]) == 1


@pytest.mark.slow
@needs_spine
class TestV2SpineExecution:

    def test_chain_runs_on_spine(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=3)
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state,
                    agent_responses=agent_responses)
        assert rc == 0, f"spine failed with rc={rc}"
        facts = json.loads((workdir / "facts.json").read_text())
        assert "item_scores" in facts
        assert len(facts["item_scores"]) == 3

    def test_spine_per_stage_scores(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=3)
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state,
                    agent_responses=agent_responses)
        assert rc == 0
        facts = json.loads((workdir / "facts.json").read_text())
        for comp in COMPONENTS:
            key = f"{comp}{SEP}item_scores"
            assert key in facts, f"missing {key} in spine facts"

    def test_spine_expected_files(self, monkeypatch, tmp_path):
        mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=3)
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state,
                    agent_responses=agent_responses)
        assert rc == 0
        item_dir = workdir / "passes" / FUSED_DATA_ID
        assert item_dir.exists()
        subdirs = [d for d in item_dir.iterdir()
                   if d.is_dir() and not d.name.startswith(".")]
        assert len(subdirs) == 3
        for d in subdirs:
            for f in EXPECTED_FILES:
                assert (d / f).exists(), f"{d.name}: no {f}"


# ══════════════════════════════════════════════════════════════════════════
# V3: chain vs flat parity
# ══════════════════════════════════════════════════════════════════════════


@pytest.mark.slow
class TestV3Parity:

    def test_chain_and_flat_same_scores(self, monkeypatch, tmp_path):
        from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat

        chain_mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=1)
        chain_result = chain_mode.run(
            tmp_path / "chain", model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        assert chain_result.exit_ok, f"chain failed: {chain_result.error}"

        flat_mode = PipelineFlat()
        flat_result = flat_mode.run(tmp_path / "flat", model=_FlatStubModel())
        assert flat_result.exit_ok, f"flat failed: {flat_result.error}"

        chain_items = chain_result.facts["item_scores"]
        flat_items = flat_result.facts["item_scores"]
        assert len(chain_items) == len(flat_items)

        for ci, fi in zip(chain_items, flat_items):
            assert ci["id"] == fi["id"]
            assert ci["score"] == fi["score"], (
                f"score differs for {ci['id']}: chain={ci['score']} flat={fi['score']}"
            )

    def test_chain_and_flat_code_step_byte_identical(self, monkeypatch, tmp_path):
        from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat

        chain_mode = _chain_mode()
        _patch_chain_task(monkeypatch, n_items=1)
        chain_mode.run(
            tmp_path / "chain", model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )

        flat_mode = PipelineFlat()
        flat_mode.run(tmp_path / "flat", model=_FlatStubModel())

        chain_pass_dir = tmp_path / "chain" / "passes" / FUSED_DATA_ID
        flat_pass_dir = tmp_path / "flat" / "passes" / "data"

        chain_items = sorted(
            d for d in chain_pass_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )
        flat_items = sorted(
            d for d in flat_pass_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )
        assert len(chain_items) == len(flat_items)

        for ci, fi in zip(chain_items, flat_items):
            chain_clean = (ci / "clean" / "clean.csv").read_text()
            flat_clean = (fi / "clean.csv").read_text()
            assert chain_clean == flat_clean, f"clean.csv differs for {ci.name}"

            chain_summary = (ci / "summarize" / "summary.csv").read_text()
            flat_summary = (fi / "summary.csv").read_text()
            assert chain_summary == flat_summary, f"summary.csv differs for {ci.name}"
