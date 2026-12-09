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
from refactory_dsh.nn.chain import SEP


# ── helpers ──────────────────────────────────────────────────────────────

COMPONENTS = ("clean", "summarize", "find_effect", "report")

CHAIN_LEVEL_NODES = {"data", "finish", "check_summary"}


def _chain_mode():
    from refactory_packages.sales_v1.chain_mode import SalesChain
    return SalesChain()


def _chain_graph():
    return _chain_mode().graph()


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
        bare_ids = {"prepare", "detect", "decide", "apply",
                    "choose", "aggregate", "write",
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

    def test_reads_are_prefixed(self):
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
            if nid in CHAIN_LEVEL_NODES:
                assert node.provenance is None, (
                    f"chain-level node {nid!r} should not have provenance"
                )
                continue
            assert node.provenance is not None, (
                f"node {nid!r} has no provenance"
            )
            assert "component" in node.provenance
            assert "mode_id" in node.provenance

    def test_provenance_component_matches_prefix(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES:
                continue
            comp = nid.split(SEP)[0]
            assert node.provenance["component"] == comp, (
                f"node {nid}: provenance component "
                f"{node.provenance['component']!r} != {comp!r}"
            )

    def test_provenance_mode_ids_are_sales_v1(self):
        g = _chain_graph()
        for nid, node in g.nodes.items():
            if nid in CHAIN_LEVEL_NODES:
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
            if nid == "data":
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
        mode2.load_state_dict(state)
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
        assert ("check_summary", "find_effect__propose", "proceed") in edge_pairs
        assert ("check_summary", "summarize__choose", "reloop") in edge_pairs

    def test_data_node_wraps_pipeline(self):
        g = _chain_graph()
        assert g.start == "data"
        data = g.nodes["data"]
        assert data.kind == "data"
        assert data.subgraph_entry == "clean__prepare"
        assert data.subgraph_exit == "report__write"

    def test_expected_node_count(self):
        g = _chain_graph()
        assert len(g.nodes) == 16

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


# ══════════════════════════════════════════════════════════════════════════
# V2: runtime execution with stubbed model
# ══════════════════════════════════════════════════════════════════════════


class _SalesStubModel:
    """A model that returns correct answers for sales_chain agent nodes.

    Uses generic "good-enough" answers that work for any dataset: the stub
    returns empty fix decisions (all ops handle that gracefully) and a
    plausible find_effect selection, so every node runs and produces output.
    """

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
        if "decide" in self._current_node:
            return "[]"
        if "choose" in self._current_node:
            return json.dumps({"breakdowns": ["region_month_promo"]})
        if "propose" in self._current_node:
            return json.dumps([{"region": "North East", "month": 6}])
        if "select" in self._current_node:
            return json.dumps({
                "region": "North East", "month": 6,
                "effect_pct": 0.15, "decoy_reported": False,
            })
        if "write_report" in self._current_node:
            return "# Report\n\nRegion: North East\nMonth: 6\nEffect: 15.0%\n"
        return "[]"


def _patch_chain_task(monkeypatch, n_items: int = 3):
    """Patch PipelineFlatDataset to return only the first n val items."""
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


@pytest.mark.slow
class TestV2WalkerExecution:

    def test_chain_runs_on_walker(self, monkeypatch, tmp_path):
        _patch_chain_task(monkeypatch, n_items=3)
        model = _SalesStubModel()
        mode = _chain_mode()
        workdir = tmp_path / "walker"
        result = mode.run(
            workdir, model=model,
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok, f"walker failed: {result.error}"
        assert "item_scores" in result.facts
        assert len(result.facts["item_scores"]) == 3

        agent_nodes = {"clean__decide", "summarize__choose",
                       "find_effect__propose", "find_effect__select",
                       "report__write_report"}
        for a in agent_nodes:
            assert a in model.calls, f"agent {a} was not called"

        item_dir = workdir / "passes" / "data"
        assert item_dir.exists()
        subdirs = [d for d in item_dir.iterdir() if d.is_dir()]
        for d in subdirs:
            if d.name.startswith("."):
                continue
            assert (d / "clean" / "clean.csv").exists(), f"{d.name}: no clean/clean.csv"
            assert (d / "summarize" / "summary.csv").exists(), f"{d.name}: no summarize/summary.csv"
            assert (d / "find_effect" / "effect.json").exists(), f"{d.name}: no find_effect/effect.json"
            assert (d / "report" / "report.md").exists(), f"{d.name}: no report/report.md"


@pytest.mark.slow
class TestV2GateStopResume:

    def test_gate_stops_without_verdict(self, monkeypatch, tmp_path):
        """Without verdicts the gate should halt the run."""
        _patch_chain_task(monkeypatch, n_items=1)
        model = _SalesStubModel()
        mode = _chain_mode()
        workdir = tmp_path / "walker_gate"
        result = mode.run(workdir, model=model)
        assert not result.exit_ok

    def test_gate_continues_with_verdict(self, monkeypatch, tmp_path):
        _patch_chain_task(monkeypatch, n_items=1)
        model = _SalesStubModel()
        mode = _chain_mode()
        workdir = tmp_path / "walker_verdict"
        result = mode.run(
            workdir, model=model,
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok, f"walker with verdict failed: {result.error}"
        assert len(result.facts["item_scores"]) == 1


# ══════════════════════════════════════════════════════════════════════════
# V3: chain vs flat parity
# ══════════════════════════════════════════════════════════════════════════


class _FlatStubModel:
    """A model that returns the same generic answers for pipeline_flat nodes."""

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
        if "decide" in self._current_node:
            return "[]"
        if "choose" in self._current_node:
            return json.dumps({"breakdowns": ["region_month_promo"]})
        if "propose" in self._current_node:
            return json.dumps([{"region": "North East", "month": 6}])
        if "select" in self._current_node:
            return json.dumps({
                "region": "North East", "month": 6,
                "effect_pct": 0.15, "decoy_reported": False,
            })
        if "report" in self._current_node:
            return "# Report\n\nRegion: North East\nMonth: 6\nEffect: 15.0%\n"
        return "[]"


@pytest.mark.slow
class TestV3Parity:

    def test_chain_and_flat_same_scores(self, monkeypatch, tmp_path):
        """On the same stubbed model answers, sales_chain and pipeline_flat
        produce the same end-to-end score on each item."""
        from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat

        _patch_chain_task(monkeypatch, n_items=1)

        chain_mode = _chain_mode()
        chain_model = _SalesStubModel()
        chain_workdir = tmp_path / "chain"
        chain_result = chain_mode.run(
            chain_workdir, model=chain_model,
            verdicts={"check_summary": "proceed"},
        )
        assert chain_result.exit_ok, f"chain failed: {chain_result.error}"

        flat_mode = PipelineFlat()
        flat_model = _FlatStubModel()
        flat_workdir = tmp_path / "flat"
        flat_result = flat_mode.run(flat_workdir, model=flat_model)
        assert flat_result.exit_ok, f"flat failed: {flat_result.error}"

        chain_items = chain_result.facts["item_scores"]
        flat_items = flat_result.facts["item_scores"]
        assert len(chain_items) == len(flat_items), (
            f"item count differs: chain={len(chain_items)} flat={len(flat_items)}"
        )

        for ci, fi in zip(chain_items, flat_items):
            assert ci["id"] == fi["id"], f"item id mismatch: {ci['id']} vs {fi['id']}"
            assert ci["score"] == fi["score"], (
                f"score differs for {ci['id']}: chain={ci['score']} flat={fi['score']}"
            )

    def test_chain_and_flat_code_step_byte_identical(self, monkeypatch, tmp_path):
        """Code-step outputs are byte-identical between chain and flat."""
        from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat

        _patch_chain_task(monkeypatch, n_items=1)

        chain_mode = _chain_mode()
        chain_workdir = tmp_path / "chain"
        chain_mode.run(
            chain_workdir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )

        flat_mode = PipelineFlat()
        flat_workdir = tmp_path / "flat"
        flat_mode.run(flat_workdir, model=_FlatStubModel())

        chain_pass_dir = tmp_path / "chain" / "passes" / "data"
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
