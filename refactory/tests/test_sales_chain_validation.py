"""Chain validation bars V1–V3 for the sales_v1 chain mode.

V1 (local): compile the chain, verify namespacing, provenance, lowering
    round-trip, and validate_state.
V2 (runtime): run sales_chain on val datasets with model stubbed by
    correct-answer fixtures.  Code-step outputs must be byte-identical
    across runtimes, every model step must complete, gate must stop and
    resume on both walker and spine.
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

from test_livemath_blocks import needs_spine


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
    "decide": json.dumps([{"order_ids": [0], "action": "keep"}]),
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


def _seed_ledger(workdir: Path, gate: str = "check_summary",
                 verdict: str = "proceed"):
    """Pre-seed the intent ledger with an upfront approval verdict.

    The spine's gateCommand bridge (python -m refactory_dsh.steering) reads
    this ledger and returns the pre-seeded verdict, so the user gate is
    answered without a person attached — the same mechanism headless create
    runs use.
    """
    from refactory_dsh.steering import Ledger
    ledger = Ledger.seed(workdir, "test: analyze sales data")
    if verdict:
        ledger.verdict(gate, verdict, approval=True)


def _write_smoke_sample(workdir: Path, item_ids: list[str],
                        node_id: str = "_data"):
    refactory_dir = workdir / ".refactory"
    refactory_dir.mkdir(parents=True, exist_ok=True)
    (refactory_dir / "smoke-sample.json").write_text(
        json.dumps({node_id: item_ids}))


CHAIN_DRAIN_AGENT = (
    Path(__file__).resolve().parent.parent.parent
    / "packages" / "workflow" / "workflow-spine"
    / "tests" / "fixtures" / "chain-drain-agent.mts"
)


def _chain_spine(graph, workdir, tmp_path, *, agent_responses=None,
                 mode_state=None, n_items=0):
    """Run the chain on the spine with user-gate support via the ledger bridge."""
    import os
    import subprocess
    import sys
    from test_livemath_blocks import NODE, REPO_ROOT, PYTHON_BIN
    from refactory_dsh import lowering

    workdir.mkdir(parents=True, exist_ok=True)
    state = mode_state or {"graph": graph.to_state()}
    if n_items:
        for nd in state.get("graph", {}).get("nodes", {}).values():
            if nd.get("kind") == "data":
                nd["limit"] = n_items
    if not (workdir / ".refactory" / "declarations.json").exists():
        lowering.write_declarations(state, workdir)
    graph_path, _ = lowering.write_mode_graph(
        state, tmp_path / f"graphs-{workdir.name}", name="chain-spine")
    run_env = {
        **os.environ,
        "REFACTORY_WORKDIR": str(workdir),
        "PYTHONPATH": str(Path(__file__).resolve().parent),
    }
    run_env["PATH"] = f"{PYTHON_BIN}:{run_env.get('PATH', '')}"
    argv = [str(NODE), "--import", "tsx/esm", str(CHAIN_DRAIN_AGENT),
            str(graph_path), str(workdir), f"{PYTHON_BIN}/python", "120000"]
    if agent_responses is not None:
        responses = tmp_path / f"responses-{workdir.name}.json"
        responses.write_text(json.dumps(agent_responses))
        argv.append(str(responses))
    done = subprocess.run(argv, capture_output=True, text=True,
                          cwd=str(REPO_ROOT), timeout=600, env=run_env)
    if done.returncode != 0:
        sys.stderr.write(
            f"spine drain: rc={done.returncode}\n"
            f"stdout: {done.stdout[-2000:]}\n"
            f"stderr: {done.stderr[-3000:]}\n"
        )
    return done.returncode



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
        # V15 on renamed-knob templates and V7 on unused component
        # data_parallelism knobs are expected with the auto-rename layer
        real = [e for e in errors
                if not (e.code == "V15" and hasattr(e, "node")
                        and e.node and "__" in e.node)
                and not (e.code == "V7" and hasattr(e, "knob")
                         and e.knob and "data_parallelism" in e.knob)]
        assert not real, real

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
        assert ("check_summary", "find_effect__prepare", "proceed") in edge_pairs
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
        assert len(g.nodes) == 22

    def test_file_wire_renames_aggregate_reads(self):
        g = _chain_graph()
        agg = g.nodes["summarize__aggregate"]
        assert "clean/clean_orders.json" in agg.reads
        assert "clean/clean_stores.json" in agg.reads
        assert "summarize/promotions.json" in agg.reads
        renames = dict(agg.renames or {})
        read_renames = renames.get("reads", {})
        assert read_renames["clean_orders.json"] == "clean/clean_orders.json"
        assert read_renames["clean_stores.json"] == "clean/clean_stores.json"
        assert read_renames["promotions.json"] == "summarize/promotions.json"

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

    def test_downstream_prepares_read_upstream_files(self):
        g = _chain_graph()
        fe = g.nodes["find_effect__prepare"]
        assert "summarize/summary.json" in fe.reads, (
            f"find_effect__prepare should read summarize/summary.json, "
            f"got reads={fe.reads}"
        )
        rp = g.nodes["report__prepare"]
        assert "find_effect/effect.json" in rp.reads, (
            f"report__prepare should read find_effect/effect.json, "
            f"got reads={rp.reads}"
        )


def _bomb(name: str):
    """Return a callable that raises if any code path calls it."""
    def _raise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(
            f"{name} was called — ops must not compute ground truth"
        )
    return _raise


class TestV1NoAnswerLeak:
    """Ops never compute ground truth — behavioral test via monkeypatch."""

    @pytest.mark.slow
    def test_chain_walker_no_ground_truth(self, tmp_path, monkeypatch):
        from refactory_packages.sales_v1 import generate
        monkeypatch.setattr(generate, "compute_true_summary",
                            _bomb("compute_true_summary"))
        monkeypatch.setattr(generate, "compute_true_effect",
                            _bomb("compute_true_effect"))
        mode = _chain_mode()
        workdir = tmp_path / "walker_no_leak"
        _write_smoke_sample(workdir, ["val_000", "val_001", "val_002"])
        result = mode.run(workdir, model=_SalesStubModel(),
                          verdicts={"check_summary": "proceed"})
        assert result.exit_ok, f"walker failed: {result.error}"
        assert len(result.facts["item_scores"]) == 3

    @pytest.mark.slow
    @needs_spine
    def test_chain_spine_no_ground_truth(self, tmp_path, monkeypatch):
        from refactory_packages.sales_v1 import generate
        monkeypatch.setattr(generate, "compute_true_summary",
                            _bomb("compute_true_summary"))
        monkeypatch.setattr(generate, "compute_true_effect",
                            _bomb("compute_true_effect"))
        mode = _chain_mode()
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        workdir = tmp_path / "spine_no_leak"
        _seed_ledger(workdir, "check_summary", "proceed")
        rc = _chain_spine(graph, workdir, tmp_path, mode_state=state,
                          agent_responses=agent_responses, n_items=3)
        assert rc == 0, f"spine failed with rc={rc}"
        facts = json.loads((workdir / "facts.json").read_text())
        assert len(facts["item_scores"]) >= 3

    @pytest.mark.slow
    def test_missing_upstream_fails_visibly(self, tmp_path):
        """When summarize writes nothing, find_effect must fail visibly."""
        from refactory_dsh.nn.executor.walker import execute
        mode = _chain_mode()
        graph = mode.graph()
        graph.nodes["summarize__aggregate"].call = (
            "_sales_test_helpers:noop_aggregate"
        )
        workdir = tmp_path / "walker_forced"
        _write_smoke_sample(workdir, ["val_000"])
        result = execute(graph, workdir, knobs=mode.values(),
                         model=_SalesStubModel(),
                         verdicts={"check_summary": "proceed"})
        assert not result.exit_ok, (
            "chain should fail when summarize writes nothing"
        )
        item_errors = " ".join(
            s.get("error_text", "") for s in result.facts.get("item_scores", [])
        )
        assert "summary.json" in item_errors, (
            f"error should mention summary.json, got: {result.error}"
        )


class TestV1PromptConsistency:

    def test_chain_clean_prompt_matches_clean_mode(self):
        """The chain's clean__decide prompt must equal clean_mode's own default."""
        from refactory_packages.sales_v1.clean_mode import Clean
        chain_mode = _chain_mode()
        clean_mode = Clean()
        chain_val = chain_mode.values()["clean__fix_instruction"]
        clean_val = clean_mode.values()["fix_instruction"]
        assert chain_val == clean_val, (
            f"chain clean prompt diverged from clean_mode:\n"
            f"  chain: {chain_val[:80]!r}...\n"
            f"  clean: {clean_val[:80]!r}..."
        )

    def test_pipeline_flat_clean_prompt_matches_clean_mode(self):
        """pipeline_flat's fix_instruction must equal clean_mode's own default."""
        from refactory_packages.sales_v1.clean_mode import Clean
        from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat
        flat_mode = PipelineFlat()
        clean_mode = Clean()
        flat_val = flat_mode.values()["fix_instruction"]
        clean_val = clean_mode.values()["fix_instruction"]
        assert flat_val == clean_val, (
            f"pipeline_flat clean prompt diverged from clean_mode:\n"
            f"  flat:  {flat_val[:80]!r}...\n"
            f"  clean: {clean_val[:80]!r}..."
        )


class TestV1CleanApplyContract:

    def test_zero_actions_with_issues_fails(self):
        """clean_apply must fail visibly when no decisions match the schema."""
        from types import SimpleNamespace
        from refactory_packages.sales_v1.ops import clean_apply

        ctx = SimpleNamespace(
            facts={"fix_decisions": json.dumps([
                {"issue_type": "exact_duplicates", "action": "remove_duplicates",
                 "order_ids_to_remove": [1, 2, 3]}
            ])},
        )
        ctx.read_json = lambda name, default: (
            [{"order_id": 1}, {"order_id": 2}, {"order_id": 3}]
            if "orders" in name
            else [{"type": "potential_duplicate", "order_id": 2}]
            if "issues" in name
            else default
        )
        with pytest.raises(RuntimeError, match="zero applicable actions"):
            clean_apply(ctx)

    def test_grouped_remove_applies(self):
        """clean_apply accepts {"order_ids": [...], "action": "remove"}."""
        from types import SimpleNamespace
        from refactory_packages.sales_v1.ops import clean_apply

        written: dict[str, Any] = {}

        ctx = SimpleNamespace(
            facts={"fix_decisions": json.dumps([
                {"order_ids": [2, 3], "action": "remove"},
            ])},
        )
        ctx.read_json = lambda name, default: (
            [{"order_id": 1, "price": 10, "quantity": 1, "category": "A",
              "store_id": 1, "month": 1},
             {"order_id": 2, "price": 20, "quantity": 1, "category": "B",
              "store_id": 1, "month": 1},
             {"order_id": 3, "price": 30, "quantity": 1, "category": "C",
              "store_id": 1, "month": 1}]
            if "orders" in name
            else [{"store_id": 1, "region": "West"}]
            if "stores" in name
            else [{"type": "potential_duplicate"}]
            if "issues" in name
            else default
        )
        ctx.write_text = lambda name, text: written.update({name: text})
        ctx.write_json = lambda name, data: written.update({name: data})
        result = clean_apply(ctx)
        assert result["clean_rows"] == 1

    def test_real_response_regression(self):
        """Real val_000 clean__decide response: partially applies.

        The old-prompt response used non-matching field names for some actions
        (order_ids_to_remove, remove_duplicates, keep_as_is, new_region).
        With the fixed contract: divide_by_100 entries apply (they use
        order_ids + action matching the schema), but duplicate removals
        and region fixes don't. n_applied > 0 so no RuntimeError — the
        response partially applies rather than failing.
        """
        evidence = Path(
            "/home/churwitz/work/agent-logs/chainv23-evidence/r2/"
            "v2_spine_r1/passes/_data/val_000_0/.item_record.json"
        )
        if not evidence.exists():
            pytest.skip("evidence file not available")
        rec = json.loads(evidence.read_text())
        response = None
        for ex in rec.get("exchanges", []):
            if ex.get("node") == "clean__decide":
                response = ex.get("output", ex.get("response", ""))
                break
        assert response is not None, "no clean__decide in evidence"

        from types import SimpleNamespace
        from refactory_packages.sales_v1 import generate
        ds = generate.generate_one(2000, "val_000")

        from refactory_packages.sales_v1.ops import (
            clean_detect, clean_apply, _extract_json_array,
        )

        detect_ctx = SimpleNamespace(
            facts={},
            read_json=lambda name, default: (
                ds.dirty_orders if "orders" in name
                else ds.dirty_stores if "stores" in name
                else default
            ),
        )
        detect_written: dict[str, Any] = {}
        detect_ctx.write_json = lambda n, d: detect_written.update({n: d})
        clean_detect(detect_ctx)
        issues = detect_written.get("issues.json", [])

        apply_ctx = SimpleNamespace(
            facts={"fix_decisions": response},
        )
        apply_ctx.read_json = lambda name, default: (
            ds.dirty_orders if "orders" in name
            else ds.dirty_stores if "stores" in name
            else issues if "issues" in name
            else default
        )
        apply_written: dict[str, Any] = {}
        apply_ctx.write_text = lambda n, t: apply_written.update({n: t})
        apply_ctx.write_json = lambda n, d: apply_written.update({n: d})

        result = clean_apply(apply_ctx)
        decisions = _extract_json_array(response)
        matched_divides = [
            d for d in decisions
            if d.get("action") == "divide_by_100" and d.get("order_ids")
        ]
        assert len(matched_divides) > 0, "expected divide_by_100 entries"
        price_fixed_ids = set()
        for d in matched_divides:
            price_fixed_ids.update(int(x) for x in d["order_ids"])
        clean_orders = apply_written.get("clean_orders.json", [])
        for oid in list(price_fixed_ids)[:5]:
            orig = next((o for o in ds.dirty_orders if o["order_id"] == oid), None)
            fixed = next((o for o in clean_orders if o["order_id"] == oid), None)
            if orig and fixed:
                assert abs(fixed["price"] - orig["price"] / 100) < 0.01, (
                    f"order {oid}: price {fixed['price']} != {orig['price']}/100"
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

    def test_chain_runs_all_agents(self, tmp_path):
        mode = _chain_mode()
        val_ids = ["val_000", "val_001", "val_002"]
        model = _SalesStubModel()
        workdir = tmp_path / "walker"
        _write_smoke_sample(workdir, val_ids)
        result = mode.run(
            workdir, model=model,
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok, f"walker failed: {result.error}"
        assert len(result.facts["item_scores"]) == 3
        for a in AGENT_NODES:
            assert a in model.calls, f"agent {a} was not called"

    def test_per_stage_local_scores_present(self, tmp_path):
        mode = _chain_mode()
        val_ids = ["val_000", "val_001", "val_002"]
        workdir = tmp_path / "walker"
        _write_smoke_sample(workdir, val_ids)
        result = mode.run(
            workdir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok
        for comp in COMPONENTS:
            key = f"{comp}{SEP}item_scores"
            assert key in result.facts, f"missing {key}"
            assert len(result.facts[key]) == 3

    def test_expected_files_per_item(self, tmp_path):
        mode = _chain_mode()
        val_ids = ["val_000", "val_001", "val_002"]
        workdir = tmp_path / "walker"
        _write_smoke_sample(workdir, val_ids)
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

    def test_gate_stops_without_verdict(self, tmp_path):
        mode = _chain_mode()
        workdir = tmp_path / "walker_gate"
        _write_smoke_sample(workdir, ["val_000"])
        result = mode.run(workdir, model=_SalesStubModel())
        assert not result.exit_ok

    def test_gate_continues_with_verdict(self, tmp_path):
        mode = _chain_mode()
        workdir = tmp_path / "walker_verdict"
        _write_smoke_sample(workdir, ["val_000"])
        result = mode.run(
            workdir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        assert result.exit_ok, f"walker with verdict failed: {result.error}"
        assert len(result.facts["item_scores"]) == 1


@pytest.mark.slow
@needs_spine
class TestV2SpineExecution:

    def test_chain_runs_on_spine(self, tmp_path):
        mode = _chain_mode()
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        workdir = tmp_path / "spine"
        _seed_ledger(workdir, "check_summary", "proceed")
        rc = _chain_spine(graph, workdir, tmp_path, mode_state=state,
                          agent_responses=agent_responses, n_items=5)
        assert rc == 0, f"spine failed with rc={rc}"
        facts = json.loads((workdir / "facts.json").read_text())
        assert "item_scores" in facts
        assert len(facts["item_scores"]) >= 3
        for comp in COMPONENTS:
            key = f"{comp}{SEP}item_scores"
            assert key in facts, f"missing {key} in spine facts"
        item_dir = workdir / "passes" / FUSED_DATA_ID
        assert item_dir.exists()
        subdirs = [d for d in item_dir.iterdir()
                   if d.is_dir() and not d.name.startswith(".")]
        assert len(subdirs) >= 3
        for d in subdirs:
            for f in EXPECTED_FILES:
                assert (d / f).exists(), f"{d.name}: no {f}"


@pytest.mark.slow
@needs_spine
class TestV2GateSpine:

    def test_gate_stops_without_verdict(self, tmp_path):
        mode = _chain_mode()
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        workdir = tmp_path / "spine_no_verdict"
        _seed_ledger(workdir, "check_summary", verdict="")
        rc = _chain_spine(graph, workdir, tmp_path, mode_state=state,
                          agent_responses=agent_responses, n_items=3)
        assert rc != 0, "spine should halt without a verdict"

    def test_gate_continues_with_verdict(self, tmp_path):
        mode = _chain_mode()
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        workdir = tmp_path / "spine_verdict"
        _seed_ledger(workdir, "check_summary", "proceed")
        rc = _chain_spine(graph, workdir, tmp_path, mode_state=state,
                          agent_responses=agent_responses, n_items=5)
        assert rc == 0, f"spine with verdict failed: rc={rc}"
        facts = json.loads((workdir / "facts.json").read_text())
        assert "item_scores" in facts
        assert len(facts["item_scores"]) >= 1


@pytest.mark.slow
@needs_spine
class TestV2CrossRuntime:

    def test_code_step_outputs_byte_identical(self, tmp_path):
        mode = _chain_mode()
        val_ids = ["val_000", "val_001", "val_002"]
        walker_dir = tmp_path / "walker_xrt"
        _write_smoke_sample(walker_dir, val_ids)
        mode.run(
            walker_dir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        spine_dir = tmp_path / "spine_xrt"
        _seed_ledger(spine_dir, "check_summary", "proceed")
        _write_smoke_sample(spine_dir, val_ids)
        rc = _chain_spine(graph, spine_dir, tmp_path, mode_state=state,
                          agent_responses=agent_responses)
        assert rc == 0, f"spine failed: rc={rc}"

        walker_pass = walker_dir / "passes" / FUSED_DATA_ID
        spine_pass = spine_dir / "passes" / FUSED_DATA_ID
        walker_items = {d.name: d for d in walker_pass.iterdir()
                        if d.is_dir() and not d.name.startswith(".")}
        spine_items = {d.name: d for d in spine_pass.iterdir()
                       if d.is_dir() and not d.name.startswith(".")}
        common = sorted(walker_items.keys() & spine_items.keys())
        assert len(common) >= 3, (
            f"expected >=3 common items, got {len(common)}: "
            f"walker={sorted(walker_items)}, spine={sorted(spine_items)}"
        )
        for item_id in common[:3]:
            wd = walker_items[item_id]
            sd = spine_items[item_id]
            for rel in ("clean/clean.csv", "summarize/summary.csv",
                        "find_effect/effect.json"):
                w_text = (wd / rel).read_text()
                s_text = (sd / rel).read_text()
                assert w_text == s_text, (
                    f"{rel} differs for item {item_id}"
                )

    def test_per_stage_scores_equal(self, tmp_path):
        mode = _chain_mode()
        val_ids = ["val_000", "val_001", "val_002"]
        walker_dir = tmp_path / "walker_scores"
        _write_smoke_sample(walker_dir, val_ids)
        walker_result = mode.run(
            walker_dir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        assert walker_result.exit_ok
        state = mode.state_dict()
        graph = mode.graph()
        agent_responses = {
            nid: _stub_answer(nid)
            for nid, n in graph.nodes.items() if n.kind == "agent"
        }
        spine_dir = tmp_path / "spine_scores"
        _seed_ledger(spine_dir, "check_summary", "proceed")
        _write_smoke_sample(spine_dir, val_ids)
        rc = _chain_spine(graph, spine_dir, tmp_path, mode_state=state,
                          agent_responses=agent_responses)
        assert rc == 0, f"spine failed: rc={rc}"
        spine_facts = json.loads((spine_dir / "facts.json").read_text())
        walker_ids = {s["id"] for s in walker_result.facts["item_scores"]}
        for comp in COMPONENTS:
            w_key = f"{comp}{SEP}item_scores"
            w_scores = {s["id"]: s["score"]
                        for s in walker_result.facts[w_key]}
            s_scores = {s["id"]: s["score"]
                        for s in spine_facts[w_key]
                        if s["id"] in walker_ids}
            for item_id in sorted(walker_ids):
                assert w_scores[item_id] == s_scores[item_id], (
                    f"{comp} score differs for {item_id}: "
                    f"walker={w_scores[item_id]} spine={s_scores[item_id]}"
                )


# ══════════════════════════════════════════════════════════════════════════
# V3: chain vs flat parity
# ══════════════════════════════════════════════════════════════════════════


@pytest.mark.slow
class TestV3Parity:

    def test_chain_and_flat_same_scores(self, tmp_path):
        from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat

        chain_mode = _chain_mode()
        chain_dir = tmp_path / "chain"
        _write_smoke_sample(chain_dir, ["val_000"])
        chain_result = chain_mode.run(
            chain_dir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )
        assert chain_result.exit_ok, f"chain failed: {chain_result.error}"

        flat_dir = tmp_path / "flat"
        _write_smoke_sample(flat_dir, ["val_000"], node_id="data")
        flat_mode = PipelineFlat()
        flat_result = flat_mode.run(flat_dir, model=_FlatStubModel())
        assert flat_result.exit_ok, f"flat failed: {flat_result.error}"

        chain_items = chain_result.facts["item_scores"]
        flat_items = flat_result.facts["item_scores"]
        assert len(chain_items) == len(flat_items)

        for ci, fi in zip(chain_items, flat_items):
            assert ci["id"] == fi["id"]
            assert ci["score"] == fi["score"], (
                f"score differs for {ci['id']}: chain={ci['score']} flat={fi['score']}"
            )

    def test_chain_and_flat_code_step_byte_identical(self, tmp_path):
        from refactory_packages.sales_v1.pipeline_flat_mode import PipelineFlat

        chain_mode = _chain_mode()
        chain_dir = tmp_path / "chain"
        _write_smoke_sample(chain_dir, ["val_000"])
        chain_mode.run(
            chain_dir, model=_SalesStubModel(),
            verdicts={"check_summary": "proceed"},
        )

        flat_dir = tmp_path / "flat"
        _write_smoke_sample(flat_dir, ["val_000"], node_id="data")
        flat_mode = PipelineFlat()
        flat_mode.run(flat_dir, model=_FlatStubModel())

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
