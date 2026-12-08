"""Chain compilation: namespacing, provenance, validation, lowering round-trip,
runtime name mapping, wire overrides, nested chains, protected/grader/invariant
aggregation.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import lowering, nn
from refactory_dsh.nn.chain import Chain, ChainError, Component, SEP, _prefixed_id, _prefix_file
from test_livemath_blocks import _spine, needs_spine


class _StubOwner(nn.Mode):
    """A minimal mode that can own a chain (its build() is never called)."""
    name = "stub_owner"
    def build(self):
        g = nn.Graph()
        g.add(nn.Node("noop", "op", call="json:dumps", writes=("noop.json",)))
        return g


def _owner():
    return _StubOwner()


# ── two minimal op-only modes for testing ─────────────────────────────────

class StepA(nn.Mode):
    name = "step_a"

    @classmethod
    def declare(cls):
        return {"threshold": nn.Knob(0.5, "float", lo=0.0, hi=1.0)}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("run", "op", call="json:dumps",
                          writes=("output.json",), produces=("accuracy",),
                          knobs=("threshold",)))
        return graph

    def score(self, run):
        return float(run.facts.get("accuracy", 0.0))


class StepB(nn.Mode):
    name = "step_b"

    @classmethod
    def declare(cls):
        return {"rounds": nn.Knob(3, "int", lo=1, hi=8)}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("process", "op", call="json:dumps",
                          reads=("input.json",), writes=("result.json",),
                          produces=("score",), knobs=("rounds",),
                          inputs=("accuracy",)))
        return graph

    def score(self, run):
        return float(run.facts.get("score", 0.0))


class ChainMode(nn.Mode):
    name = "chain_test"

    @classmethod
    def declare(cls):
        return {"qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0)}

    def build(self):
        chain = Chain(self)
        chain.add(Component("alpha", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"}))
        chain.add(Component("beta", "test_pkg/step_b"))
        return chain.compile(component_modes={
            "alpha": StepA(),
            "beta": StepB(),
        })

    def score(self, run):
        return run.facts.get("beta__score", 0.0)


def _chain_graph():
    return ChainMode().graph()


# ── 1. Prefixing of every field ──────────────────────────────────────────

class TestNamespacing:

    def test_node_ids_are_prefixed(self):
        g = _chain_graph()
        assert "alpha__run" in g.nodes
        assert "beta__process" in g.nodes
        assert "run" not in g.nodes
        assert "process" not in g.nodes

    def test_start_node_is_prefixed(self):
        g = _chain_graph()
        assert g.start == "alpha__run"

    def test_knobs_are_prefixed_or_mapped(self):
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        assert "qc_threshold" in alpha.knobs
        beta = g.nodes["beta__process"]
        assert "beta__rounds" in beta.knobs

    def test_writes_are_prefixed_with_subfolder(self):
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        assert alpha.writes == ("alpha/output.json",)
        beta = g.nodes["beta__process"]
        assert beta.writes == ("beta/result.json",)

    def test_reads_are_prefixed_with_subfolder(self):
        g = _chain_graph()
        beta = g.nodes["beta__process"]
        assert beta.reads == ("beta/input.json",)

    def test_produces_are_prefixed(self):
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        assert alpha.produces == ("alpha__accuracy",)
        beta = g.nodes["beta__process"]
        assert beta.produces == ("beta__score",)

    def test_edge_endpoints_are_prefixed(self):
        g = _chain_graph()
        edges = [(e.source, e.target) for e in g.edges]
        assert ("alpha__run", "beta__process") in edges

    def test_provenance_is_set(self):
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        assert alpha.provenance == {"component": "alpha", "mode_id": "test_pkg/step_a"}
        beta = g.nodes["beta__process"]
        assert beta.provenance == {"component": "beta", "mode_id": "test_pkg/step_b"}

    def test_targets_are_prefixed(self):
        """Fork targets reference node ids that must be namespaced."""
        class ForkMode(nn.Mode):
            name = "fork_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("splitter", "fork", targets=("a", "b")))
                g.add(nn.Node("a", "op", call="json:dumps", writes=("a.json",)))
                g.add(nn.Node("b", "op", call="json:dumps", writes=("b.json",)))
                g.add(nn.Node("joiner", "join", sources=("a", "b")))
                g.connect("splitter", "joiner")
                g.connect("a", "joiner")
                g.connect("b", "joiner")
                return g

        chain = Chain(_owner())
        chain.add(Component("f", "pkg/fork_mode"))
        g = chain.compile(component_modes={"f": ForkMode()})
        node = g.nodes["f__splitter"]
        assert node.targets == ("f__a", "f__b")
        joiner = g.nodes["f__joiner"]
        assert joiner.sources == ("f__a", "f__b")

    def test_subgraph_entry_exit_are_prefixed(self):
        class DataMode(nn.Mode):
            name = "data_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("loop", "data",
                              subgraph_entry="inner", subgraph_exit="inner",
                              task_ref="json:dumps"))
                g.add(nn.Node("inner", "op", call="json:dumps",
                              writes=("out.json",)))
                g.connect("loop", "inner")
                return g

        chain = Chain(_owner())
        chain.add(Component("d", "pkg/data_mode"))
        g = chain.compile(component_modes={"d": DataMode()})
        data_node = g.nodes["d__loop"]
        assert data_node.subgraph_entry == "d__inner"
        assert data_node.subgraph_exit == "d__inner"

    def test_field_bindings_knob_is_prefixed(self):
        class BindMode(nn.Mode):
            name = "bind_mode"
            @classmethod
            def declare(cls):
                return {"par": nn.Knob(2, "int", lo=1, hi=8)}
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("step", "op", call="json:dumps",
                              writes=("out.json",),
                              knobs=("par",),
                              field_bindings=(("parallelism", "par"),)))
                return g

        chain = Chain(_owner())
        chain.add(Component("b", "pkg/bind_mode"))
        g = chain.compile(component_modes={"b": BindMode()})
        node = g.nodes["b__step"]
        assert ("parallelism", "b__par") in node.field_bindings

    def test_parallelism_knob_is_prefixed(self):
        class ParMode(nn.Mode):
            name = "par_mode"
            @classmethod
            def declare(cls):
                return {"par": nn.Knob(2, "int", lo=1, hi=8)}
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("step", "data", call="json:dumps",
                              subgraph_entry="inner", subgraph_exit="inner",
                              task_ref="json:dumps",
                              knobs=("par",), parallelism_knob="par"))
                g.add(nn.Node("inner", "op", call="json:dumps",
                              writes=("out.json",)))
                g.connect("step", "inner")
                return g

        chain = Chain(_owner())
        chain.add(Component("p", "pkg/par_mode"))
        g = chain.compile(component_modes={"p": ParMode()})
        node = g.nodes["p__step"]
        assert node.parallelism_knob == "p__par"

    def test_feedback_keys_are_prefixed(self):
        class FBMode(nn.Mode):
            name = "fb_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("step", "agent",
                              prompt_template="hi",
                              writes=("answer.txt",),
                              feedback_keys=("prev_score",)))
                return g

        chain = Chain(_owner())
        chain.add(Component("fb", "pkg/fb_mode"))
        g = chain.compile(component_modes={"fb": FBMode()})
        node = g.nodes["fb__step"]
        assert node.feedback_keys == ("fb__prev_score",)

    def test_inputs_are_prefixed(self):
        class InputMode(nn.Mode):
            name = "input_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("producer", "op", call="json:dumps",
                              writes=("out.json",), produces=("val",)))
                g.add(nn.Node("consumer", "op", call="json:dumps",
                              writes=("out2.json",), inputs=("val",)))
                g.connect("producer", "consumer")
                return g

        chain = Chain(_owner())
        chain.add(Component("inp", "pkg/input_mode"))
        g = chain.compile(component_modes={"inp": InputMode()})
        node = g.nodes["inp__consumer"]
        assert node.inputs == ("inp__val",)


# ── 2. __ ambiguity is refused ────────────────────────────────────────────

class TestDoubleUnderscoreRefused:

    def test_component_name_with_double_underscore_is_refused(self):
        chain = Chain(_owner())
        with pytest.raises(ChainError, match="must not contain '__'"):
            chain.add(Component("bad__name", "pkg/mode"))

    def test_chain_level_node_with_double_underscore_is_refused(self):
        chain = Chain(_owner())
        with pytest.raises(ChainError, match="must not contain '__'"):
            chain.add(nn.Node("bad__node", "op", call="json:dumps"))


# ── 3. Duplicate writers are refused ──────────────────────────────────────

class TestDuplicateWriters:

    def test_two_components_writing_same_file_after_prefixing_is_ok(self):
        """Different components with same local file name get different prefixes."""
        g = _chain_graph()
        all_writes = set()
        for node in g.nodes.values():
            for w in node.writes:
                assert w not in all_writes, f"duplicate write: {w}"
                all_writes.add(w)

    def test_same_bare_fact_across_components_gets_distinct_namespaced_names(self):
        """Two components producing the same bare fact get distinct namespaced names."""
        class DupMode(nn.Mode):
            name = "dup_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps",
                              writes=("out.json",), produces=("val",)))
                return g

        chain = Chain(_owner())
        chain.add(Component("x", "pkg/dup_mode"))
        chain.add(Component("x2", "pkg/dup_mode"))
        g = chain.compile(component_modes={
            "x": DupMode(), "x2": DupMode(),
        })
        x_produces = g.nodes["x__run"].produces
        x2_produces = g.nodes["x2__run"].produces
        assert x_produces == ("x__val",)
        assert x2_produces == ("x2__val",)
        assert x_produces != x2_produces


# ── 4. Lowering round-trip ────────────────────────────────────────────────

class TestLoweringRoundTrip:

    def test_compiled_chain_lowers_to_ir(self):
        from refactory_dsh import lowering

        mode = ChainMode()
        state = mode.state_dict()
        workflow = lowering.to_workflow(state, name="chain_test")
        assert "alpha__run" in workflow.nodes
        assert "beta__process" in workflow.nodes

    def test_lowered_chain_round_trips_through_json(self):
        from refactory_dsh import lowering

        mode = ChainMode()
        state = mode.state_dict()
        workflow = lowering.to_workflow(state, name="chain_test")
        payload = json.loads(json.dumps(workflow.to_dict(), default=str))
        again = type(workflow).from_dict(payload)
        assert sorted(again.nodes) == sorted(workflow.nodes)
        assert again.start_node == workflow.start_node


# ── 5. Provenance ─────────────────────────────────────────────────────────

class TestProvenance:

    def test_provenance_serializes_only_when_set(self):
        """Node.to_state() omits provenance when it is None (the default),
        so existing modes' state dicts are byte-identical."""
        node = nn.Node("x", "op", call="json:dumps")
        state = node.to_state()
        assert "provenance" not in state

    def test_provenance_serializes_when_set(self):
        node = nn.Node("x", "op", call="json:dumps",
                       provenance={"component": "alpha", "mode_id": "pkg/m"})
        state = node.to_state()
        assert state["provenance"] == {"component": "alpha", "mode_id": "pkg/m"}

    def test_provenance_round_trips(self):
        prov = {"component": "alpha", "mode_id": "pkg/m"}
        node = nn.Node("x", "op", call="json:dumps", provenance=prov)
        state = node.to_state()
        restored = nn.Node.from_state(state)
        assert restored.provenance == prov

    def test_existing_modes_state_dicts_unchanged(self):
        """The provenance field, when unset, must not change any existing mode's
        state dict. We check the fixture mode's state dict is byte-identical
        to what it was before the provenance field was added."""
        from test_nn import Fixture
        mode = Fixture()
        state = mode.state_dict()
        graph = state["graph"]
        for node_state in graph["nodes"].values():
            assert "provenance" not in node_state, (
                f"provenance should not appear in existing mode's state: "
                f"node {node_state['id']}"
            )


# ── 6. Chain-level nodes ─────────────────────────────────────────────────

class TestChainLevelNodes:

    def test_chain_level_node_has_no_provenance(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "test_pkg/step_a"))
        chain.add(nn.Node("gate", "gate", evaluator="json:dumps",
                          max_iterations=2))
        chain.add(Component("beta", "test_pkg/step_b"))
        chain.connect("alpha", "gate")
        chain.connect("gate", "beta", condition="proceed")
        chain.connect("gate", "alpha", condition="reloop")
        g = chain.compile(component_modes={
            "alpha": StepA(), "beta": StepB(),
        })
        assert g.nodes["gate"].provenance is None

    def test_component_name_collision_with_chain_node_refused(self):
        chain = Chain(_owner())
        chain.add(nn.Node("alpha", "op", call="json:dumps"))
        with pytest.raises(ChainError, match="collides with"):
            chain.add(Component("alpha", "pkg/mode"))


# ── 7. Validation ─────────────────────────────────────────────────────────

class TestValidation:

    def test_empty_chain_refused(self):
        chain = Chain(_owner())
        with pytest.raises(ChainError, match="at least one component"):
            chain.compile()

    def test_duplicate_component_name_refused(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "pkg/mode"))
        with pytest.raises(ChainError, match="duplicate component name"):
            chain.add(Component("alpha", "pkg/mode"))

    def test_invalid_component_name_refused(self):
        with pytest.raises(ChainError, match="must match"):
            Component("Bad-Name", "pkg/mode")

    def test_invalid_mode_id_refused(self):
        with pytest.raises(Exception):
            Component("good", "not_a_mode_id")


# ── 8. Sequential wiring ─────────────────────────────────────────────────

class TestSequentialWiring:

    def test_components_are_wired_sequentially(self):
        g = _chain_graph()
        edge_pairs = {(e.source, e.target) for e in g.edges}
        assert ("alpha__run", "beta__process") in edge_pairs

    def test_explicit_connect_works(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "test_pkg/step_a"))
        chain.add(Component("beta", "test_pkg/step_b"))
        chain.add(nn.Node("check", "gate", evaluator="json:dumps",
                          max_iterations=2))
        chain.connect("alpha", "check")
        chain.connect("check", "beta", condition="proceed")
        chain.connect("check", "alpha", condition="reloop")
        g = chain.compile(component_modes={
            "alpha": StepA(), "beta": StepB(),
        })
        edge_pairs = {(e.source, e.target, e.condition) for e in g.edges}
        assert ("alpha__run", "check", None) in edge_pairs
        assert ("check", "beta__process", "proceed") in edge_pairs
        assert ("check", "alpha__run", "reloop") in edge_pairs


# ── 9. Node.renames populated at compile ─────────────────────────────────

class TestRenames:

    def test_file_renames_map_original_to_namespaced(self):
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        renames = alpha.renames or {}
        assert renames.get("files", {}).get("output.json") == "alpha/output.json"

    def test_read_renames_map_original_to_namespaced(self):
        g = _chain_graph()
        beta = g.nodes["beta__process"]
        renames = beta.renames or {}
        assert renames.get("reads", {}).get("input.json") == "beta/input.json"

    def test_fact_renames_map_original_to_namespaced(self):
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        renames = alpha.renames or {}
        assert renames.get("facts", {}).get("accuracy") == "alpha__accuracy"

    def test_renames_in_declarations(self):
        from refactory_dsh.lowering import node_declarations
        mode = ChainMode()
        state = mode.state_dict()
        decls = node_declarations(state)
        alpha_decl = decls["alpha__run"]
        assert alpha_decl.get("write_renames", {}).get("output.json") == "alpha/output.json"
        assert alpha_decl.get("fact_renames", {}).get("accuracy") == "alpha__accuracy"

    def test_context_write_renames_accepted(self, tmp_path):
        """An op writing the original name is accepted when write_renames maps
        it to the declared (namespaced) name."""
        from refactory_dsh.nn.executor.context import RunContext
        ctx = RunContext(tmp_path, enforce_writes=True)
        ctx._declared = ("comp/output.json",)
        ctx.write_renames = {"output.json": "comp/output.json"}
        ctx.write_text("output.json", '{"ok": true}')
        assert (tmp_path / "comp" / "output.json").exists()

    def test_context_fact_renames_stores_only_namespaced(self, tmp_path):
        """set_fact with fact_renames stores only under the namespaced name;
        bare-name lookups resolve through renames for the current node."""
        from refactory_dsh.nn.executor.context import RunContext
        ctx = RunContext(tmp_path, enforce_writes=True)
        ctx._declared_facts = ("comp__accuracy",)
        ctx.fact_renames = {"accuracy": "comp__accuracy"}
        ctx.set_fact("accuracy", 0.95)
        assert ctx.facts["comp__accuracy"] == 0.95
        assert list(ctx.facts.keys()) == ["comp__accuracy"]
        assert ctx.facts["accuracy"] == 0.95
        assert ctx.facts.get("accuracy") == 0.95
        ctx._check_produces()

    def test_context_read_renames_resolves_path(self, tmp_path):
        """path() uses read_renames to resolve the original name to the
        namespaced path."""
        from refactory_dsh.nn.executor.context import RunContext
        ctx = RunContext(tmp_path, enforce_writes=False)
        ctx.read_renames = {"input.json": "comp/input.json"}
        (tmp_path / "comp").mkdir()
        (tmp_path / "comp" / "input.json").write_text("data")
        assert ctx.read_text("input.json") == "data"


# ── 10. wire= overrides ─────────────────────────────────────────────────

class TestWireOverrides:

    def test_wire_replaces_input_reference(self):
        """wire={input: "comp.port"} replaces the namespaced input with the
        source component's namespaced port."""
        class Producer(nn.Mode):
            name = "producer"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("gen", "op", call="json:dumps",
                              writes=("data.json",), produces=("result",)))
                return g

        class Consumer(nn.Mode):
            name = "consumer"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("use", "op", call="json:dumps",
                              writes=("out.json",), inputs=("result",),
                              reads=("data.json",)))
                return g

        chain = Chain(_owner())
        chain.add(Component("prod", "pkg/producer"))
        chain.add(Component("cons", "pkg/consumer",
                            wire={"result": "prod.result",
                                  "data.json": "prod.data.json"}))
        g = chain.compile(component_modes={
            "prod": Producer(), "cons": Consumer(),
        })
        cons_node = g.nodes["cons__use"]
        assert "prod__result" in cons_node.inputs
        assert "cons__result" not in cons_node.inputs
        assert "prod/data.json" in cons_node.reads
        assert "cons/data.json" not in cons_node.reads

    def test_wire_bad_component_refused(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "test_pkg/step_a"))
        chain.add(Component("beta", "test_pkg/step_b",
                            wire={"accuracy": "nonexistent.accuracy"}))
        with pytest.raises(ChainError, match="does not exist"):
            chain.compile(component_modes={
                "alpha": StepA(), "beta": StepB(),
            })

    def test_wire_bad_port_refused(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "test_pkg/step_a"))
        chain.add(Component("beta", "test_pkg/step_b",
                            wire={"accuracy": "alpha.nonexistent"}))
        with pytest.raises(ChainError, match="not a declared output"):
            chain.compile(component_modes={
                "alpha": StepA(), "beta": StepB(),
            })

    def test_wire_bad_input_refused(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "test_pkg/step_a"))
        chain.add(Component("beta", "test_pkg/step_b",
                            wire={"nonexistent": "alpha.accuracy"}))
        with pytest.raises(ChainError, match="not a declared input"):
            chain.compile(component_modes={
                "alpha": StepA(), "beta": StepB(),
            })

    def test_wire_bad_format_refused(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "test_pkg/step_a"))
        chain.add(Component("beta", "test_pkg/step_b",
                            wire={"accuracy": "no_dot"}))
        with pytest.raises(ChainError, match="component.port"):
            chain.compile(component_modes={
                "alpha": StepA(), "beta": StepB(),
            })

    def test_wire_updates_read_renames(self):
        """A wired read's renames point the original name at the source
        component's namespaced file."""
        class Producer(nn.Mode):
            name = "producer"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("gen", "op", call="json:dumps",
                              writes=("data.json",)))
                return g

        class Consumer(nn.Mode):
            name = "consumer"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("use", "op", call="json:dumps",
                              writes=("out.json",), reads=("data.json",)))
                return g

        chain = Chain(_owner())
        chain.add(Component("prod", "pkg/producer"))
        chain.add(Component("cons", "pkg/consumer",
                            wire={"data.json": "prod.data.json"}))
        g = chain.compile(component_modes={
            "prod": Producer(), "cons": Consumer(),
        })
        cons_node = g.nodes["cons__use"]
        renames = cons_node.renames or {}
        assert renames.get("reads", {}).get("data.json") == "prod/data.json"


# ── 11. Protected nodes, grader nodes, invariants, memory ────────────────

class TestAggregation:

    def test_protected_nodes_prefixed(self):
        class ProtectedMode(nn.Mode):
            name = "prot_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps", writes=("out.json",)))
                return g
            def protected_nodes(self):
                return ("run",)

        chain = Chain(_owner())
        chain.add(Component("p", "pkg/prot_mode"))
        chain.compile(component_modes={"p": ProtectedMode()})
        assert chain.protected_nodes() == ("p__run",)

    def test_grader_nodes_prefixed(self):
        class GraderMode(nn.Mode):
            name = "grade_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("judge", "op", call="json:dumps", writes=("out.json",)))
                return g
            def grader_nodes(self):
                return ("judge",)

        chain = Chain(_owner())
        chain.add(Component("g", "pkg/grade_mode"))
        chain.compile(component_modes={"g": GraderMode()})
        assert chain.grader_nodes() == ("g__judge",)

    def test_invariants_prefixed(self):
        from refactory_dsh.nn.validate import Invariant

        def _check(graph, values):
            return None

        class InvMode(nn.Mode):
            name = "inv_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps", writes=("out.json",)))
                return g
            def invariants(self):
                return (Invariant(name="metric", description="test", check=_check),)

        chain = Chain(_owner())
        chain.add(Component("i", "pkg/inv_mode"))
        chain.compile(component_modes={"i": InvMode()})
        invs = chain.invariants()
        assert len(invs) == 1
        assert invs[0].name == "i__metric"
        assert invs[0].description.startswith("[i]")

    def test_memory_declarations_prefixed(self):
        from refactory_dsh.nn.declarations import Memory

        class MemMode(nn.Mode):
            name = "mem_mode"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps", writes=("out.json",)))
                return g
            def memory_declarations(self):
                return (Memory(namespace="log", kind="log", retention="run",
                               description="run log"),)

        chain = Chain(_owner())
        chain.add(Component("m", "pkg/mem_mode"))
        chain.compile(component_modes={"m": MemMode()})
        mems = chain.memory_declarations()
        assert len(mems) == 1
        assert mems[0]["namespace"] == "m__log"


# ── 12. Nested chains ───────────────────────────────────────────────────

class TestNestedChains:

    def test_nested_chain_compiles_flat(self):
        """A chain used as a component of another chain flattens correctly."""
        inner_chain = Chain(_owner())
        inner_chain.add(Component("step", "pkg/step"))
        inner_graph = inner_chain.compile(component_modes={"step": StepA()})

        class InnerMode(nn.Mode):
            name = "inner"
            def build(self):
                return inner_graph

        outer_chain = Chain(_owner())
        outer_chain.add(Component("first", "pkg/inner"))
        outer_chain.add(Component("second", "test_pkg/step_b"))
        g = outer_chain.compile(component_modes={
            "first": InnerMode(), "second": StepB(),
        })
        assert "first__step__run" in g.nodes
        assert "second__process" in g.nodes

    def test_nested_provenance_records_full_path(self):
        """Provenance on nested chain nodes records the full component path."""
        inner_chain = Chain(_owner())
        inner_chain.add(Component("step", "pkg/step"))
        inner_graph = inner_chain.compile(component_modes={"step": StepA()})

        class InnerMode(nn.Mode):
            name = "inner"
            def build(self):
                return inner_graph

        outer_chain = Chain(_owner())
        outer_chain.add(Component("first", "pkg/inner"))
        g = outer_chain.compile(component_modes={"first": InnerMode()})
        node = g.nodes["first__step__run"]
        assert node.provenance["component"] == "first.step"
        assert node.provenance["mode_id"] == "pkg/step"

    def test_nested_namespacing_is_correct(self):
        """All fields in nested chain nodes are correctly double-prefixed."""
        inner_chain = Chain(_owner())
        inner_chain.add(Component("step", "pkg/step"))
        inner_graph = inner_chain.compile(component_modes={"step": StepA()})

        class InnerMode(nn.Mode):
            name = "inner"
            def build(self):
                return inner_graph

        outer_chain = Chain(_owner())
        outer_chain.add(Component("first", "pkg/inner"))
        g = outer_chain.compile(component_modes={"first": InnerMode()})
        node = g.nodes["first__step__run"]
        assert node.writes == ("first/step/output.json",)
        assert node.produces == ("first__step__accuracy",)


# ── 13. Execution helpers ────────────────────────────────────────────────

def _write_op(ctx):
    """An op that writes a file and produces a fact."""
    ctx.write_text("output.json", json.dumps({"value": 42}))
    ctx.set_fact("accuracy", 0.95)
    return "done"


def _read_op(ctx):
    """An op that reads another component's output (via wire) and produces a fact."""
    data = ctx.read_json("input.json", default={})
    ctx.write_text("result.json", json.dumps({"read": data, "processed": True}))
    ctx.set_fact("score", data.get("value", 0) / 100.0)
    return "done"


class _WriterMode(nn.Mode):
    name = "writer"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("run", "op",
                       call="test_chain:_write_op",
                       writes=("output.json",), produces=("accuracy",)))
        return g


class _ReaderMode(nn.Mode):
    name = "reader"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("process", "op",
                       call="test_chain:_read_op",
                       reads=("input.json",), writes=("result.json",),
                       produces=("score",), inputs=("accuracy",)))
        return g


class _ChainRunMode(nn.Mode):
    name = "chain_run_test"

    def build(self):
        chain = Chain(self)
        chain.add(Component("writer", "test_pkg/writer"))
        chain.add(Component("reader", "test_pkg/reader",
                            wire={"input.json": "writer.output.json",
                                  "accuracy": "writer.accuracy"}))
        return chain.compile(component_modes={
            "writer": _WriterMode(),
            "reader": _ReaderMode(),
        })

    def score(self, run):
        return run.facts.get("reader__score", 0.0)


def _counter_op(ctx):
    """An op that increments a counter file and stores its own count as a fact."""
    counter_file = ctx.path("counter.txt")
    if counter_file.exists():
        count = int(counter_file.read_text()) + 1
    else:
        count = 1
    ctx.write_text("counter.txt", str(count))
    ctx.set_fact("count", count)
    return "done"


def _read_own_fact_op(ctx):
    """An op that reads its own component's 'count' fact and stores it."""
    own_count = ctx.facts.get("count", -1)
    ctx.write_text("result.json", json.dumps({"own_count": own_count}))
    ctx.set_fact("verified", own_count)
    return "done"


class _CounterMode(nn.Mode):
    name = "counter"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("run", "op",
                       call="test_chain:_counter_op",
                       writes=("counter.txt",), produces=("count",)))
        return g


class _VerifyMode(nn.Mode):
    name = "verify"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("check", "op",
                       call="test_chain:_read_own_fact_op",
                       writes=("result.json",), produces=("verified",),
                       inputs=("count",)))
        return g


class _SameComponentTwiceMode(nn.Mode):
    """Uses the same component mode twice sequentially. Each instance must
    see its own namespaced facts, not the other's."""
    name = "same_twice"

    def build(self):
        chain = Chain(self)
        chain.add(Component("first", "pkg/counter"))
        chain.add(Component("second", "pkg/counter"))
        chain.add(Component("check_first", "pkg/verify",
                            wire={"count": "first.count"}))
        chain.add(Component("check_second", "pkg/verify",
                            wire={"count": "second.count"}))
        return chain.compile(component_modes={
            "first": _CounterMode(),
            "second": _CounterMode(),
            "check_first": _VerifyMode(),
            "check_second": _VerifyMode(),
        })


class _SameComponentTwiceForkMode(nn.Mode):
    """Uses the same component mode twice in a fork (parallel branches).
    Each branch must see its own namespaced facts, not the other's."""
    name = "same_twice_fork"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("splitter", "fork",
                       targets=("first__run", "second__run")))
        g.add(nn.Node("first__run", "op",
                       call="test_chain:_counter_op",
                       writes=("first__counter.txt",),
                       produces=("first__count",),
                       renames={"files": {"counter.txt": "first__counter.txt"},
                                "facts": {"count": "first__count"}}))
        g.add(nn.Node("second__run", "op",
                       call="test_chain:_counter_op",
                       writes=("second__counter.txt",),
                       produces=("second__count",),
                       renames={"files": {"counter.txt": "second__counter.txt"},
                                "facts": {"count": "second__count"}}))
        g.add(nn.Node("joiner", "join",
                       sources=("first__run", "second__run")))
        g.connect("splitter", "joiner")
        g.connect("first__run", "joiner")
        g.connect("second__run", "joiner")
        g.add(nn.Node("check_first__check", "op",
                       call="test_chain:_read_own_fact_op",
                       writes=("check_first__result.json",),
                       produces=("check_first__verified",),
                       inputs=("first__count",),
                       renames={"files": {"result.json": "check_first__result.json"},
                                "facts": {"verified": "check_first__verified"},
                                "fact_reads": {"count": "first__count"}}))
        g.connect("joiner", "check_first__check")
        g.add(nn.Node("check_second__check", "op",
                       call="test_chain:_read_own_fact_op",
                       writes=("check_second__result.json",),
                       produces=("check_second__verified",),
                       inputs=("second__count",),
                       renames={"files": {"result.json": "check_second__result.json"},
                                "facts": {"verified": "check_second__verified"},
                                "fact_reads": {"count": "second__count"}}))
        g.connect("check_first__check", "check_second__check")
        return g


RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]


class TestDualRuntimeExecution:

    def test_two_component_chain_runs_on_walker(self, tmp_path):
        """A chain with two components runs on the walker. Component B reads
        component A's output through a wire. Facts and files are at namespaced
        paths."""
        mode = _ChainRunMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok
        assert result.facts["writer__accuracy"] == 0.95
        assert result.facts["reader__score"] == 0.42
        assert (tmp_path / "walker" / "writer" / "output.json").exists()
        assert (tmp_path / "walker" / "reader" / "result.json").exists()
        read_data = json.loads(
            (tmp_path / "walker" / "reader" / "result.json").read_text()
        )
        assert read_data["read"] == {"value": 42}
        assert read_data["processed"] is True

    @needs_spine
    def test_two_component_chain_runs_on_spine(self, tmp_path):
        """The same chain runs on the TS spine. Same facts, same namespaced
        file paths, same wire behaviour."""
        mode = _ChainRunMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine drain exited non-zero"
        facts = json.loads((workdir / "facts.json").read_text())
        assert facts["writer__accuracy"] == 0.95
        assert facts["reader__score"] == 0.42
        assert (workdir / "writer" / "output.json").exists()
        assert (workdir / "reader" / "result.json").exists()
        read_data = json.loads(
            (workdir / "reader" / "result.json").read_text()
        )
        assert read_data["read"] == {"value": 42}
        assert read_data["processed"] is True


# ── 14. Fact isolation (same component used twice) ───────────────────────

class TestFactIsolation:

    def test_same_component_twice_sequential_walker(self, tmp_path):
        """Two instances of the same component, run sequentially on the walker,
        each read their own namespaced fact, not the other's."""
        mode = _SameComponentTwiceMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok
        assert result.facts["first__count"] == 1
        assert result.facts["second__count"] == 1
        assert result.facts["check_first__verified"] == 1
        assert result.facts["check_second__verified"] == 1
        assert "count" not in result.facts

    @needs_spine
    def test_same_component_twice_sequential_spine(self, tmp_path):
        """Same test on the TS spine."""
        mode = _SameComponentTwiceMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0
        facts = json.loads((workdir / "facts.json").read_text())
        assert facts["first__count"] == 1
        assert facts["second__count"] == 1
        assert facts["check_first__verified"] == 1
        assert facts["check_second__verified"] == 1
        assert "count" not in facts

    def test_same_component_twice_fork_walker(self, tmp_path):
        """Two instances of the same component in a fork (parallel branches)
        on the walker, each read their own namespaced fact."""
        mode = _SameComponentTwiceForkMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok
        assert result.facts["first__count"] == 1
        assert result.facts["second__count"] == 1
        assert result.facts["check_first__verified"] == 1
        assert result.facts["check_second__verified"] == 1
        assert "count" not in result.facts

    @needs_spine
    def test_same_component_twice_fork_spine(self, tmp_path):
        """Same fork test on the TS spine."""
        mode = _SameComponentTwiceForkMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0
        facts = json.loads((workdir / "facts.json").read_text())
        assert facts["first__count"] == 1
        assert facts["second__count"] == 1
        assert facts["check_first__verified"] == 1
        assert facts["check_second__verified"] == 1
        assert "count" not in facts

    def test_agent_template_resolves_own_component_fact(self, tmp_path):
        """An agent template {{count}} resolves to its own component's
        namespaced fact when another component produces the same bare name."""
        from refactory_dsh.nn.executor.context import RunContext, render
        ctx = RunContext(tmp_path, enforce_writes=False,
                         facts={"a__count": 10, "b__count": 20})
        ctx.fact_renames = {"count": "a__count"}
        result = render("count is {{count}}", ctx)
        assert result == "count is 10"
        ctx.fact_renames = {"count": "b__count"}
        result = render("count is {{count}}", ctx)
        assert result == "count is 20"

    def test_gate_reads_renamed_fact(self, tmp_path):
        """A gate evaluator reading a fact through the renamed facts dict
        resolves the bare name through the current node's renames."""
        from refactory_dsh.nn.executor.context import RunContext
        ctx = RunContext(tmp_path, enforce_writes=False,
                         facts={"comp__metric": 0.9})
        ctx.fact_renames = {"metric": "comp__metric"}
        assert ctx.facts["metric"] == 0.9
        assert ctx.facts["comp__metric"] == 0.9
        assert list(ctx.facts.keys()) == ["comp__metric"]


# ── 15. Graph state round-trip ────────────────────────────────────────────

class TestStateRoundTrip:

    def test_graph_state_round_trips_with_provenance(self):
        g = _chain_graph()
        state = g.to_state()
        restored = nn.Graph.from_state(state)
        assert restored.to_state() == state

    def test_chain_mode_state_dict_round_trips(self):
        mode = ChainMode()
        state = mode.state_dict()
        state_json = json.dumps(state, default=str)
        reloaded = json.loads(state_json)
        graph = nn.Graph.from_state(reloaded["graph"])
        assert "alpha__run" in graph.nodes
        assert graph.nodes["alpha__run"].provenance is not None


# ── 16. Component scores ───────────────────────────────────────────────


class TestComponentScores:

    def test_component_scores_calls_each_mode_score(self):
        """Chain.component_scores returns each component's local score."""
        mode = ChainMode()
        mode.build()  # triggers compile
        chain = mode._chain
        facts = {"alpha__accuracy": 0.85, "beta__score": 0.42}
        scores = chain.component_scores(facts)
        assert scores["alpha"] == 0.85
        assert scores["beta"] == 0.42

    def test_component_scores_empty_when_no_override(self):
        """Components whose mode has no score() override are omitted."""
        class NoScore(nn.Mode):
            name = "noscore"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps", writes=("out.json",)))
                return g

        chain = Chain(_owner())
        chain.add(Component("plain", "pkg/noscore"))
        chain.compile(component_modes={"plain": NoScore()})
        scores = chain.component_scores({"plain__anything": 1.0})
        assert scores == {}

    def test_component_scores_in_candidate_describe(self):
        """component_scores appear in Candidate.describe() when set."""
        from refactory_dsh.optim.types import Candidate
        state = ChainMode().state_dict()
        c = Candidate.from_state(state)
        c.component_scores = {"alpha": 0.9, "beta": 0.4}
        d = c.describe()
        assert d["component_scores"] == {"alpha": 0.9, "beta": 0.4}

    def test_component_scores_absent_when_empty(self):
        """component_scores absent from describe() when empty (RF parity)."""
        from refactory_dsh.optim.types import Candidate
        state = ChainMode().state_dict()
        c = Candidate.from_state(state)
        d = c.describe()
        assert "component_scores" not in d


# ── 17. Frozen components ──────────────────────────────────────────────


class _FrozenChainMode(nn.Mode):
    """A chain with one frozen and one non-frozen component."""
    name = "frozen_chain"

    @classmethod
    def declare(cls):
        return {
            "qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0),
            "analyze__rounds": nn.Knob(3, "int", lo=1, hi=8),
        }

    def build(self):
        chain = Chain(self)
        chain.add(Component("report", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"},
                            frozen=True))
        chain.add(Component("analyze", "test_pkg/step_b",
                            knobs={"rounds": "analyze__rounds"}))
        return chain.compile(component_modes={
            "report": StepA(),
            "analyze": StepB(),
        })

    def score(self, run):
        return run.facts.get("analyze__score", 0.0)


class _TwoNodeMode(nn.Mode):
    """A component with two internal nodes and an internal edge."""
    name = "two_node"

    @classmethod
    def declare(cls):
        return {"rounds": nn.Knob(3, "int", lo=1, hi=8)}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("prep", "op", call="json:dumps",
                       writes=("prep.json",), produces=("ready",)))
        g.add(nn.Node("run", "op", call="json:dumps",
                       reads=("prep.json",), writes=("result.json",),
                       produces=("score",), knobs=("rounds",),
                       inputs=("ready",)))
        g.connect("prep", "run")
        return g

    def score(self, run):
        return float(run.facts.get("score", 0.0))


class _ChainWithExtraNode(nn.Mode):
    """A chain with a multi-node component and a chain-level node."""
    name = "chain_extra"

    @classmethod
    def declare(cls):
        return {"qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0)}

    def build(self):
        chain = Chain(self)
        chain.add(Component("alpha", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"}))
        chain.add(Component("beta", "pkg/two_node"))
        chain.add(nn.Node("extra", "op", call="json:dumps",
                          writes=("extra.json",)))
        chain.connect("beta", "extra")
        return chain.compile(component_modes={
            "alpha": StepA(), "beta": _TwoNodeMode(),
        })


class TestFrozenComponents:

    def test_frozen_component_all_nodes_protected(self):
        mode = _FrozenChainMode()
        mode.build()
        chain = mode._chain
        protected = chain.protected_nodes()
        assert "report__run" in protected
        # Non-frozen component's nodes are not protected (it has no protected_nodes)
        assert "analyze__process" not in protected

    def test_frozen_component_knobs_reported(self):
        mode = _FrozenChainMode()
        mode.build()
        chain = mode._chain
        frozen = chain.frozen_knobs()
        # "threshold" is mapped to "qc_threshold" in the chain
        assert "qc_threshold" in frozen

    def test_frozen_component_names(self):
        mode = _FrozenChainMode()
        mode.build()
        chain = mode._chain
        assert chain.frozen_component_names() == ("report",)

    def test_chain_metadata_records_frozen_flag(self):
        mode = _FrozenChainMode()
        mode.build()
        chain = mode._chain
        meta = chain.chain_metadata()
        assert meta["report"]["frozen"] is True
        assert meta["analyze"]["frozen"] is False

    def test_frozen_component_hidden_from_proposer(self):
        """_hide_frozen_internals removes frozen component nodes and knobs."""
        from refactory_dsh.loop.context import _ContextMixin
        described = {
            "nodes": [
                {"id": "report__run", "kind": "op"},
                {"id": "analyze__process", "kind": "op"},
            ],
            "node_states": [
                {"id": "report__run", "kind": "op"},
                {"id": "analyze__process", "kind": "op"},
            ],
            "edges": [
                {"source": "report__run", "target": "analyze__process"},
            ],
            "knobs": {
                "qc_threshold": {"value": 0.8, "kind": "float"},
                "analyze__rounds": {"value": 3, "kind": "int"},
            },
        }
        mode = _FrozenChainMode()
        mode.build()
        meta = mode._chain.chain_metadata()
        filtered = _ContextMixin._hide_frozen_internals(described, meta)
        node_ids = [n["id"] for n in filtered["nodes"]]
        assert "report__run" not in node_ids
        assert "analyze__process" in node_ids
        assert "qc_threshold" not in filtered["knobs"]
        assert "analyze__rounds" in filtered["knobs"]
        # Edge from frozen node is removed
        assert filtered["edges"] == []


# ── 18. Stage-1 refusal ────────────────────────────────────────────────


class TestStage1Refusal:

    def _setup(self):
        mode = _FrozenChainMode()
        state = mode.state_dict()
        meta = mode._chain.chain_metadata()
        return state, meta

    def _apply(self, edit, state):
        from refactory_dsh.nn import edits as nn_edits
        return nn_edits.apply(edit, state)

    def test_set_knob_on_frozen_component_refused(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "set_knob", "name": "qc_threshold", "value": 0.5}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is not None
        assert "E-chain-component-internal" in reason
        assert "frozen" in reason

    def test_set_knob_on_non_frozen_component_allowed(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "set_knob", "name": "analyze__rounds", "value": 5}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is None

    def test_set_knob_on_chain_level_knob_allowed(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        # No chain-level knobs in this mode; identical state → no refusal.
        reason = stage1_refusal(state, state, meta)
        assert reason is None

    def test_node_removed_from_frozen_component_refused(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "remove_node", "id": "report__run"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is not None
        assert "E-chain-component-internal" in reason
        assert "frozen" in reason

    def test_node_removed_from_non_frozen_component_refused(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "remove_node", "id": "analyze__process"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is not None
        assert "E-chain-component-internal" in reason
        assert "stage-1" in reason

    def test_chain_level_add_node_allowed(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "add_node",
                "node": {"id": "new_gate", "kind": "op",
                         "call": "json:dumps", "writes": ["gate_out.json"]},
                "position": {"terminal": True}}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is None

    def test_remove_knob_on_component_refused(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "remove_knob", "name": "analyze__rounds"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is not None
        assert "E-chain-component-internal" in reason

    def test_remove_knob_on_frozen_component_refused(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "remove_knob", "name": "qc_threshold"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is not None
        assert "E-chain-component-internal" in reason
        assert "frozen" in reason

    def test_remove_knob_on_chain_level_allowed(self):
        from refactory_dsh.nn.chain import stage1_refusal
        # Identical state: no knob removed → no refusal.
        state, meta = self._setup()
        reason = stage1_refusal(state, state, meta)
        assert reason is None

    def test_no_refusal_without_chain_meta(self):
        from refactory_dsh.nn.chain import stage1_refusal
        state, _meta = self._setup()
        edit = {"op": "remove_node", "id": "analyze__process"}
        after = self._apply(edit, state)
        assert stage1_refusal(state, after, {}) is None
        assert stage1_refusal(state, after, None) is None

    def test_edge_between_different_components_allowed(self):
        """Cross-component edges are chain-level wiring, not internal."""
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "add_edge", "source": "analyze__process",
                "target": "report__run"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is None

    def test_every_structural_catalogue_op_on_component_node_refused(self):
        """Every structural catalogue operator that successfully applies to a
        component node is caught by stage1_refusal."""
        from refactory_dsh.nn.chain import stage1_refusal
        from refactory_dsh.nn import edits as nn_edits

        mode = _ChainWithExtraNode()
        state = mode.state_dict()
        meta = mode._chain.chain_metadata()

        structural_ops = {
            "remove_node": {"op": "remove_node", "id": "beta__run"},
            "remove_edge": {"op": "remove_edge", "source": "beta__prep",
                            "target": "beta__run"},
            "add_edge": {"op": "add_edge", "source": "beta__run",
                         "target": "beta__prep"},
            "insert_before": {"op": "insert_before", "target": "beta__run",
                              "node": {"id": "pre", "kind": "op",
                                       "call": "json:dumps",
                                       "writes": ["pre.json"]}},
            "insert_after": {"op": "insert_after", "target": "beta__run",
                             "node": {"id": "post", "kind": "op",
                                      "call": "json:dumps",
                                      "writes": ["post.json"]}},
        }

        refused_count = 0
        allowed_ops = set()
        for op_name, edit in structural_ops.items():
            try:
                after = nn_edits.apply(edit, state)
            except nn_edits.EditError:
                continue
            reason = stage1_refusal(state, after, meta)
            if reason is None:
                allowed_ops.add(op_name)
                continue
            assert "E-chain-component-internal" in reason, (
                f"operator {op_name!r}: {reason}"
            )
            refused_count += 1
        assert refused_count >= 3, (
            f"expected at least 3 structural ops to apply and be refused, "
            f"got {refused_count}; allowed: {allowed_ops}"
        )


# ── 18b. Cross-component edge boundary checks ───────────────────────


class TestCrossComponentEdgeBoundary:
    """An edge crossing a component boundary must enter at the entry node
    and leave from an exit node.  Any other crossing is refused."""

    def _setup(self):
        mode = _ChainWithExtraNode()
        state = mode.state_dict()
        meta = mode._chain.chain_metadata()
        return state, meta

    def _apply(self, edit, state):
        from refactory_dsh.nn import edits as nn_edits
        return nn_edits.apply(edit, state)

    def test_edge_into_non_entry_node_refused(self):
        """add_edge extra -> beta__run bypasses beta's entry (beta__prep)."""
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "add_edge", "source": "extra",
                "target": "beta__run"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is not None
        assert "E-chain-component-internal" in reason
        assert "entry" in reason

    def test_edge_from_non_exit_node_refused(self):
        """add_edge beta__prep -> alpha__run bypasses beta's exit (beta__run)."""
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "add_edge", "source": "beta__prep",
                "target": "alpha__run"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is not None
        assert "E-chain-component-internal" in reason
        assert "exit" in reason

    def test_edge_into_entry_node_allowed(self):
        """add_edge extra -> beta__prep targets the entry — allowed."""
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "add_edge", "source": "extra",
                "target": "beta__prep"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is None

    def test_edge_from_exit_node_allowed(self):
        """add_edge beta__run -> extra leaves from the exit — allowed."""
        from refactory_dsh.nn.chain import stage1_refusal
        state, meta = self._setup()
        edit = {"op": "add_edge", "source": "beta__run",
                "target": "extra"}
        after = self._apply(edit, state)
        reason = stage1_refusal(state, after, meta)
        assert reason is None

    def test_metadata_has_entry_exit(self):
        """chain_metadata includes entry_id and exit_ids."""
        mode = _ChainWithExtraNode()
        mode.state_dict()
        meta = mode._chain.chain_metadata()
        assert meta["beta"]["entry_id"] == "beta__prep"
        assert meta["beta"]["exit_ids"] == ["beta__run"]
        assert meta["alpha"]["entry_id"] == "alpha__run"
        assert meta["alpha"]["exit_ids"] == ["alpha__run"]


# ── 18c. Integration test: stage-1 refusal through attempt() ────────


class TestStage1RefusalIntegration:
    """Component-internal edits are refused end-to-end through
    Optimizer.attempt on the graph route."""

    def _build(self):
        mode = _ChainWithExtraNode()
        state = mode.state_dict()
        meta = mode._chain.chain_metadata()
        protected = mode._chain.protected_nodes()
        return mode, state, meta, protected

    def test_graph_route_component_node_refused(self):
        from refactory_dsh.loop.edit_route import EditRoute
        from refactory_dsh.optim.base import Optimizer
        from refactory_dsh.optim.types import Candidate, Proposal

        _mode, state, meta, protected = self._build()
        parent = Candidate.from_state(state)
        proposal = Proposal(edit={"op": "remove_node", "id": "beta__run"})
        opt = Optimizer()
        opt.edit_route = EditRoute("graph")
        result = opt.attempt(
            proposal, parent, (), True,
            protected=protected,
            chain_meta=meta,
        )
        assert isinstance(result, list), "expected refusal list"
        assert any("E-chain-component-internal" in r for r in result)

    def test_graph_route_boundary_bypass_refused(self):
        from refactory_dsh.loop.edit_route import EditRoute
        from refactory_dsh.optim.base import Optimizer
        from refactory_dsh.optim.types import Candidate, Proposal

        _mode, state, meta, protected = self._build()
        parent = Candidate.from_state(state)
        proposal = Proposal(
            edit={"op": "add_edge", "source": "extra", "target": "beta__run"},
        )
        opt = Optimizer()
        opt.edit_route = EditRoute("graph")
        result = opt.attempt(
            proposal, parent, (), True,
            protected=protected,
            chain_meta=meta,
        )
        assert isinstance(result, list), "expected refusal list"
        assert any("E-chain-component-internal" in r for r in result)


# ── 19. Plain mode byte-identical (RF parity) ─────────────────────────


class TestPlainModeUnchanged:

    def test_plain_mode_no_component_scores(self):
        """A non-chain mode's candidate has no component_scores."""
        from refactory_dsh.optim.types import Candidate
        from test_nn import Fixture
        mode = Fixture()
        state = mode.state_dict()
        c = Candidate.from_state(state)
        assert c.component_scores == {}
        d = c.describe()
        assert "component_scores" not in d

    def test_plain_mode_no_chain_attribute(self):
        """A non-chain mode has no _chain attribute."""
        from test_nn import Fixture
        mode = Fixture()
        assert not hasattr(mode, "_chain")


# ── 20. Issue fixes ──────────────────────────────────────────────────────


class TestScoreOverrideDetection:
    """Fix 3: compare with Mode.score directly, not __mro__[1]."""

    def test_two_level_subclass_detected(self):
        """A mode that inherits score() through two levels of subclassing
        is correctly detected as having an override."""
        class Base(nn.Mode):
            name = "base_scored"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps",
                              writes=("out.json",), produces=("val",)))
                return g
            def score(self, run):
                return float(run.facts.get("val", 0.0))

        class Mid(Base):
            name = "mid"

        class Leaf(Mid):
            name = "leaf"

        chain = Chain(_owner())
        chain.add(Component("deep", "pkg/leaf"))
        chain.compile(component_modes={"deep": Leaf()})
        scores = chain.component_scores({"deep__val": 0.75})
        assert scores == {"deep": 0.75}

    def test_unoverridden_score_still_skipped(self):
        class Plain(nn.Mode):
            name = "plain"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps",
                              writes=("out.json",)))
                return g

        chain = Chain(_owner())
        chain.add(Component("p", "pkg/plain"))
        chain.compile(component_modes={"p": Plain()})
        assert chain.component_scores({"p__anything": 1.0}) == {}


class TestFrozenAvailable:
    """Fix 4: frozen node ids must not appear in the 'available' dict."""

    def test_available_filtered(self):
        from refactory_dsh.loop.context import _ContextMixin
        described = {
            "nodes": [
                {"id": "report__run", "kind": "op"},
                {"id": "analyze__process", "kind": "op"},
            ],
            "node_states": [],
            "edges": [],
            "knobs": {},
            "available": {
                "report__run": {"facts": ["report__accuracy"]},
                "analyze__process": {"facts": ["analyze__score"]},
            },
        }
        mode = _FrozenChainMode()
        mode.build()
        meta = mode._chain.chain_metadata()
        filtered = _ContextMixin._hide_frozen_internals(described, meta)
        assert "report__run" not in filtered["available"]
        assert "analyze__process" in filtered["available"]


class TestComponentScoresInRequest:
    """Fix 2: component_scores rendered in the proposer request."""

    def _context_with_scores(self, comp_scores):
        from refactory_dsh.optim.request.context import ProposalContext
        from refactory_dsh.optim.request.objective import fmt_score
        leaderboard = [
            {"id": "c0", "parent": None, "score": 0.7,
             "structural": False, "component_scores": comp_scores},
        ]
        mode = _FrozenChainMode()
        mode.build()
        meta = mode._chain.chain_metadata()
        return ProposalContext(
            leaderboard=leaderboard,
            chain_meta=meta,
            history=[{"id": "c0"}],
        )

    def test_leaderboard_shows_component_columns(self):
        ctx = self._context_with_scores({"report": 0.9, "analyze": 0.4})
        lines = ctx._leaderboard_lines()
        text = "\n".join(lines)
        assert "report" in text
        assert "analyze" in text
        assert "0.9" in text
        assert "0.4" in text

    def test_weakest_component_named(self):
        ctx = self._context_with_scores({"report": 0.9, "analyze": 0.4})
        lines = ctx._leaderboard_lines()
        text = "\n".join(lines)
        assert "Weakest component" in text
        assert "analyze" in text

    def test_plain_mode_leaderboard_unchanged(self):
        """When chain_meta is empty, leaderboard has no component columns."""
        from refactory_dsh.optim.request.context import ProposalContext
        leaderboard = [
            {"id": "c0", "parent": None, "score": 0.7, "structural": False},
        ]
        ctx = ProposalContext(
            leaderboard=leaderboard,
            chain_meta={},
            history=[{"id": "c0"}],
        )
        lines = ctx._leaderboard_lines()
        text = "\n".join(lines)
        assert "Weakest" not in text
        assert "component" not in text.lower().replace("component_scores", "")
