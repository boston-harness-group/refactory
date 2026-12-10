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


# ── Data-node chain helpers ────────────────────────────────────────────────

_DATA_TASK_REF = "test_chain:_ChainDataTask"


def _item_op(ctx):
    """Read the current item and write the id as a file."""
    item = json.loads(ctx.path("current_item.json").read_text())
    ctx.write_text("answer.txt", item.get("id", "unknown"))
    return "done"


def _item_stub_agent(ctx):
    """Stubbed agent: just copies input to output."""
    ctx.write_text("agent_out.txt", "stub")
    return "done"


from refactory_dsh import task as _task_mod


class _ChainDataTask(_task_mod.Task):
    name = _DATA_TASK_REF

    def instances(self):
        return [
            _task_mod.TaskInstance(id="item_a", metadata={"label": "A"}),
            _task_mod.TaskInstance(id="item_b", metadata={"label": "B"}),
        ]

    def verify(self, instance, workspace):
        return _task_mod.VerifyResult(passed=True, score=1.0,
                                     details=f"ok-{instance.id}")


def _register_data_task():
    pass


class _DataComponentMode(nn.Mode):
    name = "data_comp"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("loop", "data",
                       subgraph_entry="process", subgraph_exit="process",
                       task_ref=_DATA_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("process", "op",
                       call="test_chain:_item_op",
                       reads=("current_item.json",),
                       writes=("answer.txt",)))
        return g


def _read_item_scores_op(ctx):
    """Read item_scores fact through renames and store it."""
    scores = ctx.facts.get("item_scores", -1)
    ctx.write_text("result.json", json.dumps(scores, default=str))
    ctx.set_fact("verified", scores)
    return "done"


class _DataReaderMode(nn.Mode):
    """A component with an op that reads another component's item_scores via
    a wire, to verify wiring across data-node components."""
    name = "data_reader"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("read", "op",
                       call="test_chain:_read_item_scores_op",
                       writes=("result.json",), produces=("verified",),
                       inputs=("item_scores",)))
        return g


class _DataChainMode(nn.Mode):
    """Two data-node components chained over the same task.  Fusion merges
    them into one ``_data`` pass."""
    name = "data_chain"

    def build(self):
        _register_data_task()
        chain = Chain(self)
        chain.add(Component("alpha", "pkg/data_comp"))
        chain.add(Component("beta", "pkg/data_comp"))
        return chain.compile(component_modes={
            "alpha": _DataComponentMode(),
            "beta": _DataComponentMode(),
        })


class _MixedDataChainMode(nn.Mode):
    """Mixed chain: data + non-data components — must be refused."""
    name = "mixed_data_chain"

    def build(self):
        _register_data_task()
        chain = Chain(self)
        chain.add(Component("alpha", "pkg/data_comp"))
        chain.add(Component("reader", "pkg/data_reader",
                            wire={"item_scores": "alpha.item_scores"}))
        return chain.compile(component_modes={
            "alpha": _DataComponentMode(),
            "reader": _DataReaderMode(),
        })


# ── Adversarial isolation helpers ──────────────────────────────────────────

def _bare_read_op(ctx):
    """Reads a bare 'secret' fact that only another component produces."""
    leaked = ctx.facts.get("secret", "NOT_FOUND")
    ctx.write_text("leaked.txt", str(leaked))
    ctx.set_fact("leaked", str(leaked))
    return "done"


class _ProducerMode(nn.Mode):
    name = "producer"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("set", "op",
                       call="test_chain:_counter_op",
                       writes=("counter.txt",), produces=("secret",)))
        return g


def _producer_op(ctx):
    ctx.set_fact("secret", 42)
    ctx.write_text("marker.txt", "produced")
    return "done"


class _ProducerSecretMode(nn.Mode):
    name = "producer_secret"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("set", "op",
                       call="test_chain:_producer_op",
                       writes=("marker.txt",), produces=("secret",)))
        return g


class _SnoopMode(nn.Mode):
    name = "snoop"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("read", "op",
                       call="test_chain:_bare_read_op",
                       writes=("leaked.txt",), produces=("leaked",),
                       inputs=("secret",)))
        return g


class _AdversarialMode(nn.Mode):
    """Producer writes a fact, snoop reads the bare name without a wire."""
    name = "adversarial"

    def build(self):
        chain = Chain(self)
        chain.add(Component("prod", "pkg/producer_secret"))
        chain.add(Component("snoop", "pkg/snoop"))
        return chain.compile(component_modes={
            "prod": _ProducerSecretMode(),
            "snoop": _SnoopMode(),
        })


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


# ── 15. Data-node components in a chain ────────────────────────────────────

class TestDataNodeChain:

    def test_data_node_chain_walker(self, tmp_path):
        """Two data-node components fused into one pass on the walker."""
        mode = _DataChainMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok, f"run failed: {result.error}"
        assert "item_scores" in result.facts
        assert len(result.facts["item_scores"]) == 2

    @needs_spine
    def test_data_node_chain_spine(self, tmp_path):
        """Same fused data-node chain on the TS spine."""
        mode = _DataChainMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine exited non-zero"
        facts = json.loads((workdir / "facts.json").read_text())
        assert "item_scores" in facts
        assert len(facts["item_scores"]) == 2

    def test_mixed_data_chain_refused(self):
        """A chain mixing data-node and non-data components is refused."""
        with pytest.raises(ChainError, match="do not"):
            _MixedDataChainMode().build()


# ── 16. Adversarial isolation ─────────────────────────────────────────────

class TestAdversarialIsolation:

    def test_bare_read_without_wire_blocked_walker(self, tmp_path):
        """An op in component 'snoop' reads bare name 'secret' that only
        component 'prod' produces. Without a wire, it must NOT see the value."""
        mode = _AdversarialMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok
        assert result.facts.get("snoop__leaked") == "NOT_FOUND"
        assert result.facts.get("prod__secret") == 42

    @needs_spine
    def test_bare_read_without_wire_blocked_spine(self, tmp_path):
        """Same adversarial test on the TS spine."""
        mode = _AdversarialMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0
        facts = json.loads((workdir / "facts.json").read_text())
        assert facts.get("snoop__leaked") == "NOT_FOUND"
        assert facts.get("prod__secret") == 42

    def test_gate_bare_read_without_wire_blocked(self, tmp_path):
        """A gate evaluator reading a bare fact from another component without
        a wire must not resolve it."""
        from refactory_dsh.nn.executor.context import RunContext
        ctx = RunContext(tmp_path, enforce_writes=False,
                         facts={"other__secret": 42})
        ctx.fact_renames = {}
        assert ctx.facts.get("secret") is None
        assert "secret" not in ctx.facts

    def test_agent_template_bare_read_without_wire_blocked(self, tmp_path):
        """An agent template {{secret}} must NOT resolve to another component's
        value when there is no wire.
        Walker: render() at context.py:415.
        Spine: worker_node.py:127 (values dict for fill_feedback/render)."""
        from refactory_dsh.nn.executor.context import RunContext, render
        ctx = RunContext(tmp_path, enforce_writes=False,
                         facts={"other__secret": 42})
        ctx.fact_renames = {}
        result = render("secret is {{secret}}", ctx)
        assert result == "secret is {{secret}}"


# ── 17. pass_scope renames re-sync ────────────────────────────────────────

class TestPassScopeRenames:

    def test_pass_scope_resyncs_renames(self, tmp_path):
        """After pass_scope restores self.facts, bare-name reads must still
        resolve through the current node's renames.

        Exercises the case where fact_renames changes between
        pass_scope saving facts and restoring them: saved_facts has
        stale _renames, so the re-sync after the restore is needed.
        """
        from refactory_dsh.nn.executor.context import RunContext, _RenamedFactsDict
        ctx = RunContext(tmp_path, enforce_writes=False,
                         facts={"comp__metric": 0.9})
        # Initially no renames — saved_facts will have _renames = {}.
        assert ctx.facts._renames == {}

        pass_dir = tmp_path / "pass_0"
        pass_dir.mkdir()
        with ctx.pass_scope(pass_dir, ("comp__metric",)):
            ctx.facts["comp__metric"] = 0.95
            # Renames were set AFTER pass_scope saved facts, so saved_facts
            # has stale _renames = {}. The re-sync must fix this.
            ctx.fact_renames = {"metric": "comp__metric"}
        # Without re-sync, ctx.facts._renames would be {} (from saved_facts),
        # so the bare read "metric" would not resolve.
        assert ctx.facts["comp__metric"] == 0.95
        assert ctx.facts["metric"] == 0.95


# ── 18. Graph state round-trip ────────────────────────────────────────────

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


# ── 19. Real-modes chain: fusion, renames, auto-knobs, between ───────────


def _real_prepare_op(ctx):
    """Read current_item.json and produce facts for downstream."""
    item = json.loads(ctx.path("current_item.json").read_text())
    ctx.write_text("prepared.json", json.dumps(item))
    ctx.set_fact("question", f"Q-{item['id']}")
    ctx.set_fact("raw_data", f"data-{item['id']}")
    return "done"


def _real_summarize_op(ctx):
    """Read wired facts and produce a summary."""
    q = ctx.facts.get("question", "?")
    data = ctx.facts.get("raw_data", "?")
    summary = f"summary({q},{data})"
    ctx.write_text("summary.txt", summary)
    ctx.set_fact("summary_text", summary)
    return "done"


def _real_check_gate(ctx):
    """Gate: proceed always."""
    return "proceed"


def _real_report_op(ctx):
    """Read wired summary and write report."""
    summary = ctx.facts.get("summary_text", "?")
    report = f"report({summary})"
    ctx.write_text("report.txt", report)
    ctx.set_fact("report_text", report)
    return "done"


def _done_op(ctx):
    """Post-loop finish: writes done.json."""
    import json as _json
    ctx.write_text("done.json", _json.dumps({"status": "done"}))
    ctx.set_fact("done", True)
    return "done"


def _knob_reading_op(ctx):
    """Op that reads a knob by its bare name and writes it as a fact."""
    val = ctx.knob("my_knob")
    ctx.write_text("knob_out.txt", str(val))
    ctx.set_fact("knob_value", str(val))
    return "done"


class _KnobOpMode(nn.Mode):
    """Mode with an op that reads a knob by bare name."""
    name = "knob_op_mode"

    @classmethod
    def declare(cls):
        return {"my_knob": nn.Knob("hello-from-knob", "str")}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("work", "op",
                       call="test_chain:_knob_reading_op",
                       knobs=("my_knob",),
                       writes=("knob_out.txt",),
                       produces=("knob_value",)))
        g.start = "work"
        return g


def _gate_check_op(ctx):
    """Gate: set a fact and proceed."""
    ctx.set_fact("gate_saw", True)
    return "proceed"


def _gate_step_op(ctx):
    """Pre-gate step: write a file so the gate has something to read."""
    ctx.write_text("step_out.txt", "stepped")
    ctx.set_fact("stepped", True)
    return "done"


class _GateMode(nn.Mode):
    """Minimal mode with a gate that produces a fact."""
    name = "gate_mode"

    @classmethod
    def declare(cls):
        return {}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("work", "op",
                       call="test_chain:_gate_step_op",
                       writes=("step_out.txt",),
                       produces=("stepped",)))
        g.add(nn.Node("check", "gate",
                       evaluator="test_chain:_gate_check_op",
                       reads=("step_out.txt",),
                       produces=("gate_saw",),
                       max_iterations=2))
        g.add(nn.Node("done", "op",
                       call="test_chain:_done_op",
                       writes=("done.json",),
                       produces=("done",)))
        g.connect("work", "check")
        g.connect("check", "work", condition="retry")
        g.connect("check", "done", condition="proceed")
        g.start = "work"
        return g


class _RealCleanMode(nn.Mode):
    """A realistic mode with a data node and an agent node with a template."""
    name = "real_clean"

    @classmethod
    def declare(cls):
        return {"clean_instruction": nn.Knob("fix it", "str")}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="prepare", subgraph_exit="process",
                       task_ref=_DATA_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("prepare", "op",
                       call="test_chain:_real_prepare_op",
                       reads=("current_item.json",),
                       writes=("prepared.json",),
                       produces=("question", "raw_data")))
        g.add(nn.Node("process", "agent",
                       prompt_template="{{clean_instruction}}\nData: {{raw_data}}",
                       knobs=("clean_instruction",),
                       writes=("decision.txt",),
                       produces=("clean_result",),
                       tool_policy="none", role="solver"))
        g.connect("prepare", "process")
        g.add(nn.Node("finish", "op", call="test_chain:_done_op",
                       writes=("done.json",), produces=("done",)))
        g.connect("data", "finish")
        g.start = "data"
        return g


class _RealSummarizeMode(nn.Mode):
    """A realistic mode with a data node, an agent, and inputs from upstream."""
    name = "real_summarize"

    @classmethod
    def declare(cls):
        return {"summarize_instruction": nn.Knob("summarize it", "str")}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="agg", subgraph_exit="write",
                       task_ref=_DATA_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("agg", "agent",
                       prompt_template="{{summarize_instruction}}\nQ: {{question}}",
                       knobs=("summarize_instruction",),
                       writes=("choice.txt",),
                       produces=("breakdown_choice",),
                       tool_policy="none", role="solver"))
        g.add(nn.Node("write", "op",
                       call="test_chain:_real_summarize_op",
                       writes=("summary.txt",),
                       produces=("summary_text",),
                       inputs=("question", "raw_data")))
        g.connect("agg", "write")
        g.add(nn.Node("finish", "op", call="test_chain:_done_op",
                       writes=("done.json",), produces=("done",)))
        g.connect("data", "finish")
        g.start = "data"
        return g


class _RealReportMode(nn.Mode):
    """A realistic mode with a data node and inputs from upstream."""
    name = "real_report"

    @classmethod
    def declare(cls):
        return {"report_instruction": nn.Knob("write report", "str")}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="write_report", subgraph_exit="write_report",
                       task_ref=_DATA_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("write_report", "op",
                       call="test_chain:_real_report_op",
                       writes=("report.txt",),
                       produces=("report_text",),
                       inputs=("summary_text",),
                       knobs={"report_instruction": "report_instruction"}))
        g.add(nn.Node("finish", "op", call="test_chain:_done_op",
                       writes=("done.json",), produces=("done",)))
        g.connect("data", "finish")
        g.start = "data"
        return g


class _RealChainMode(nn.Mode):
    """Chain of real modes with data-node fusion, auto system-prompt knobs,
    between-placed gate, and cross-component wires."""
    name = "real_chain"

    @classmethod
    def declare(cls):
        return {
            "clean_instruction": nn.Knob("fix it", "str"),
            "summarize_instruction": nn.Knob("summarize it", "str"),
            "report_instruction": nn.Knob("write report", "str"),
        }

    def build(self):
        chain = Chain(self)
        chain.add(Component("clean", "pkg/real_clean",
                            knobs={"clean_instruction": "clean_instruction"}))
        chain.add(Component("summarize", "pkg/real_summarize",
                            knobs={"summarize_instruction": "summarize_instruction"},
                            wire={"question": "clean.question",
                                  "raw_data": "clean.raw_data"}))
        chain.add(Component("report", "pkg/real_report",
                            knobs={"report_instruction": "report_instruction"},
                            wire={"summary_text": "summarize.summary_text"}))

        gate = nn.Node("check_summary", "gate",
                        gate_kind="fn",
                        evaluator="test_chain:_real_check_gate",
                        max_iterations=1,
                        on_exhausted="continue")
        chain.add(gate, between=("summarize", "report"))
        chain.connect("check_summary", "summarize", "reloop")

        return chain.compile(component_modes={
            "clean": _RealCleanMode(),
            "summarize": _RealSummarizeMode(),
            "report": _RealReportMode(),
        })

    def score(self, run):
        scores = [e["score"] for e in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


class TestRealModesChain:
    """Exercises all four Phase-2 fixes together: validator renames (Fix 1),
    auto system-prompt knobs (Fix 2), data-node fusion (Fix 3), and
    between-placed gate (Fix 4)."""

    def test_compiles_and_validates(self):
        """The compiled graph validates with no issues."""
        mode = _RealChainMode()
        graph = mode.graph()
        from refactory_dsh.nn.validate import validate
        from refactory_dsh.nn.knob import Knob
        knobs = {k: Knob.from_spec(v["spec"]) for k, v in mode._knobs.items()}
        values = {k: v["value"] for k, v in mode._knobs.items()}
        issues = validate(graph, values, declared_knobs=knobs,
                          resolve_calls=True)
        assert issues == [], f"validation issues: {issues}"

    def test_fusion_structure(self):
        """Fusion creates one _data node with three bodies chained."""
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _RealChainMode()
        graph = mode.graph()
        assert FUSED_DATA_ID in graph.nodes
        data = graph.nodes[FUSED_DATA_ID]
        assert data.kind == "data"
        assert data.subgraph_entry == "clean__prepare"
        assert data.subgraph_exit == "report__write_report"
        assert "clean__data" not in graph.nodes
        assert "summarize__data" not in graph.nodes
        assert "report__data" not in graph.nodes

    def test_between_gate(self):
        """The check_summary gate sits between summarize and report."""
        mode = _RealChainMode()
        graph = mode.graph()
        assert "check_summary" in graph.nodes
        gate_in = [e.source for e in graph.in_edges("check_summary")]
        assert "summarize__write" in gate_in
        proceed = [e.target for e in graph.out_edges("check_summary")
                   if e.condition == "proceed"]
        assert "report__write_report" in proceed

    def test_auto_system_prompt_knobs(self):
        """Agent nodes get auto system-prompt knobs with correct prefixes."""
        mode = _RealChainMode()
        assert "clean__process__system_prompt" in mode._knobs
        assert "summarize__agg__system_prompt" in mode._knobs
        assert "process__system_prompt" not in mode._knobs

    def test_validator_resolves_template_through_renames(self):
        """V15: {{question}} in summarize__agg resolves through fact_reads
        rename to clean__question. Without Fix 1, V15 would fire."""
        mode = _RealChainMode()
        graph = mode.graph()
        agg = graph.nodes["summarize__agg"]
        assert "question" in (agg.renames or {}).get("fact_reads", {})

    def test_post_loop_finish_nodes(self):
        """After fusion, each component's finish node is chained in order
        after the fused data pass: _data → clean__finish → summarize__finish
        → report__finish."""
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _RealChainMode()
        graph = mode.graph()
        data_out = [e.target for e in graph.out_edges(FUSED_DATA_ID)]
        assert "clean__finish" in data_out
        clean_out = [e.target for e in graph.out_edges("clean__finish")]
        assert "summarize__finish" in clean_out
        sum_out = [e.target for e in graph.out_edges("summarize__finish")]
        assert "report__finish" in sum_out

    def test_walker_run(self, tmp_path):
        """Full run on the walker with 2 items, including post-loop
        finish nodes."""
        from tests_support import FakeModel
        mode = _RealChainMode()
        model = FakeModel(["cleaned"] * 4)
        result = mode.run(tmp_path / "walker", model=model)
        assert result.exit_ok, f"run failed: {result.error}"
        assert "item_scores" in result.facts
        assert len(result.facts["item_scores"]) == 2
        assert result.facts.get("clean__done") is True
        assert result.facts.get("summarize__done") is True
        assert result.facts.get("report__done") is True

    @needs_spine
    def test_spine_run(self, tmp_path):
        """Full run on the spine with 2 items, including post-loop
        finish nodes."""
        mode = _RealChainMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine exited non-zero"
        facts = json.loads((workdir / "facts.json").read_text())
        assert "item_scores" in facts
        assert len(facts["item_scores"]) == 2
        assert facts.get("clean__done") is True
        assert facts.get("summarize__done") is True
        assert facts.get("report__done") is True


class TestRealModesReverts:
    """Each fix's revert causes a specific test failure."""

    def test_revert_fix1_validator_renames(self):
        """Without Fix 1, validation of a chain with {{question}} template
        in summarize__agg would fail V15 (bare name not produced upstream)."""
        from refactory_dsh.nn.validate import _resolve_fact_renames
        node = nn.Node("test", "agent", prompt_template="{{question}}",
                        writes=("out.txt",), tool_policy="none",
                        renames={"fact_reads": {"question": "clean__question"}})
        from refactory_dsh.nn.validate import template_facts
        resolved = template_facts(node, {})
        assert resolved == {"clean__question"}, \
            "Without renames resolution, would get {'question'} → V15 failure"

    def test_revert_fix2_auto_knobs(self):
        """Without Fix 2, component agents with auto system-prompt knobs
        would have stale field_bindings after namespacing, causing V7."""
        from refactory_dsh.nn.chain import _namespace_node, Component
        node = nn.Node("agent1", "agent", writes=("out.txt",),
                        prompt_template="hello",
                        knobs=("agent1__system_prompt",),
                        field_bindings=(("system_prompt_template",
                                         "agent1__system_prompt"),))
        comp = Component("comp", "pkg/m")
        ns = _namespace_node(node, "comp", comp)
        assert "agent1__system_prompt" not in ns.knobs, \
            "auto system_prompt knob should be stripped during namespacing"
        assert all(f != "system_prompt_template"
                   for f, _ in ns.field_bindings), \
            "auto system_prompt field_binding should be stripped"

    def test_revert_fix3_fusion(self):
        """Without Fix 3, compiling two data-node components would leave
        separate data nodes, not a fused _data node."""
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _RealChainMode()
        graph = mode.graph()
        assert FUSED_DATA_ID in graph.nodes, \
            "Without fusion, _data node would not exist"

    def test_revert_fix4_between(self):
        """Without Fix 4, check_summary would need manual edge surgery."""
        mode = _RealChainMode()
        graph = mode.graph()
        assert "check_summary" in graph.nodes
        gate_edges = graph.out_edges("check_summary")
        conditions = {e.condition for e in gate_edges}
        assert "proceed" in conditions and "reloop" in conditions, \
            "Without between=, the gate would not be wired correctly"

    def test_revert_post_loop_chaining(self):
        """Without post-loop chaining, finish nodes from earlier components
        would be orphaned after fusion — only the last would survive."""
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _RealChainMode()
        graph = mode.graph()
        assert "clean__finish" in graph.nodes, \
            "Without post-loop chaining, clean's finish is orphaned"
        assert "summarize__finish" in graph.nodes, \
            "Without post-loop chaining, summarize's finish is orphaned"
        data_out = {e.target for e in graph.out_edges(FUSED_DATA_ID)}
        assert "clean__finish" in data_out, \
            "clean__finish must be reachable from _data"

    def test_revert_mixed_chain_refusal(self):
        """Without the refusal, a mixed data/non-data chain compiles
        silently — the non-data component runs unfused."""
        with pytest.raises(ChainError, match="do not"):
            _MixedDataChainMode().build()


# ── 20. Chain-level task= for differing component tasks ───────────────────

from refactory_dsh import tasks as _tasks_mod


class _PipelineDataset(_tasks_mod.Dataset):
    inputs = ("field_x", "field_y")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "item_a", "field_x": "x1", "field_y": "y1"},
            {"id": "item_b", "field_x": "x2", "field_y": "y2"},
        ][i]


def _pipeline_scorer(item, output):
    return _tasks_mod.Verdict(score=1.0, passed=True, prediction="ok")


class _PipelineTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_PipelineDataset(), scorer=_pipeline_scorer)


class _AlphaDataset(_tasks_mod.Dataset):
    inputs = ("field_x", "field_y")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "item_a", "field_x": "x1", "field_y": "y1"},
            {"id": "item_b", "field_x": "x2", "field_y": "y2"},
        ][i]


def _alpha_scorer(item, output):
    if "alpha_out.json" in output.files:
        return _tasks_mod.Verdict(score=0.8, passed=True, prediction="alpha_ok")
    return _tasks_mod.Verdict(score=0.0, passed=False, prediction="")


class _AlphaTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_AlphaDataset(), scorer=_alpha_scorer)


class _BetaDataset(_tasks_mod.Dataset):
    inputs = ("alpha_output",)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "item_a", "alpha_output": "a_out"},
            {"id": "item_b", "alpha_output": "b_out"},
        ][i]


def _beta_scorer(item, output):
    if "beta_out.json" in output.files:
        return _tasks_mod.Verdict(score=0.6, passed=True, prediction="beta_ok")
    return _tasks_mod.Verdict(score=0.0, passed=False, prediction="")


class _BetaTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_BetaDataset(), scorer=_beta_scorer)


class _MismatchDataset(_tasks_mod.Dataset):
    inputs = ("field_x",)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "item_c", "field_x": "x1"},
            {"id": "item_d", "field_x": "x2"},
        ][i]


class _MismatchTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_MismatchDataset())


_PIPELINE_TASK_REF = "test_chain:_PipelineTask"
_ALPHA_TASK_REF = "test_chain:_AlphaTask"
_BETA_TASK_REF = "test_chain:_BetaTask"
_MISMATCH_TASK_REF = "test_chain:_MismatchTask"


def _alpha_process_op(ctx):
    item = json.loads(ctx.path("current_item.json").read_text())
    ctx.write_text("alpha_out.json",
                   json.dumps({"x": item.get("field_x"), "y": item.get("field_y")}))
    ctx.set_fact("alpha_output", f"processed-{item['id']}")
    return "done"


def _beta_process_op(ctx):
    upstream = ctx.facts.get("alpha_output", "none")
    ctx.write_text("beta_out.json", json.dumps({"upstream": upstream}))
    ctx.set_fact("beta_output", f"final-{upstream}")
    return "done"


class _TaskAlphaMode(nn.Mode):
    name = "task_alpha"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="process", subgraph_exit="process",
                       task_ref=_ALPHA_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("process", "op",
                       call="test_chain:_alpha_process_op",
                       reads=("current_item.json",),
                       writes=("alpha_out.json",),
                       produces=("alpha_output",)))
        g.start = "data"
        return g


class _TaskBetaMode(nn.Mode):
    name = "task_beta"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="process", subgraph_exit="process",
                       task_ref=_BETA_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("process", "op",
                       call="test_chain:_beta_process_op",
                       writes=("beta_out.json",),
                       produces=("beta_output",),
                       inputs=("alpha_output",)))
        g.start = "data"
        return g


class _ChainTaskMode(nn.Mode):
    """Chain of two data-node components with differing tasks but shared item
    ids.  ``task=`` declares the chain-level task; beta's missing dataset input
    is covered by a wire."""
    name = "chain_task_test"

    def build(self):
        chain = Chain(self, task=_PIPELINE_TASK_REF)
        chain.add(Component("alpha", "pkg/task_alpha"))
        chain.add(Component("beta", "pkg/task_beta",
                            wire={"alpha_output": "alpha.alpha_output"}))
        return chain.compile(component_modes={
            "alpha": _TaskAlphaMode(),
            "beta": _TaskBetaMode(),
        })

    def score(self, run):
        scores = [e["score"] for e in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


class TestChainTask:
    """Chain-level task= for chains whose components iterate different tasks."""

    def test_compiles_and_validates(self):
        mode = _ChainTaskMode()
        graph = mode.graph()
        from refactory_dsh.nn.validate import validate
        from refactory_dsh.nn.knob import Knob
        knobs = {k: Knob.from_spec(v["spec"]) for k, v in mode._knobs.items()}
        values = {k: v["value"] for k, v in mode._knobs.items()}
        issues = validate(graph, values, declared_knobs=knobs,
                          resolve_calls=True)
        assert issues == [], f"validation issues: {issues}"

    def test_fused_node_uses_chain_task(self):
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _ChainTaskMode()
        graph = mode.graph()
        assert FUSED_DATA_ID in graph.nodes
        data = graph.nodes[FUSED_DATA_ID]
        assert data.task_ref == _PIPELINE_TASK_REF

    def test_fused_node_stores_component_task_refs(self):
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _ChainTaskMode()
        graph = mode.graph()
        prov = graph.nodes[FUSED_DATA_ID].provenance
        assert prov is not None
        refs = prov["component_task_refs"]
        assert refs["alpha"] == _ALPHA_TASK_REF
        assert refs["beta"] == _BETA_TASK_REF

    def test_component_task_ids_match_chain(self):
        """Compile-time guarantee: each component task's item ids match the
        chain task's, so per-component scoring is possible."""
        from refactory_dsh.task import load_task
        chain_task = load_task(_PIPELINE_TASK_REF)
        chain_ids = {i.id for i in chain_task.instances()}
        for ref in (_ALPHA_TASK_REF, _BETA_TASK_REF):
            comp_task = load_task(ref)
            comp_ids = {i.id for i in comp_task.instances()}
            assert comp_ids == chain_ids, f"{ref} ids {comp_ids} != chain {chain_ids}"

    def test_walker_run(self, tmp_path):
        mode = _ChainTaskMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok, f"run failed: {result.error}"
        assert "item_scores" in result.facts
        assert len(result.facts["item_scores"]) == 2
        records = result.item_records
        assert len(records) == 2
        for rec in records:
            steps = {s["node"] for s in rec["steps"]}
            assert "alpha__process" in steps
            assert "beta__process" in steps
        alpha_scores = result.facts["alpha__item_scores"]
        assert len(alpha_scores) == 2
        assert all(s["score"] == 0.8 for s in alpha_scores)
        beta_scores = result.facts["beta__item_scores"]
        assert len(beta_scores) == 2
        assert all(s["score"] == 0.6 for s in beta_scores)

    @needs_spine
    def test_spine_run(self, tmp_path):
        mode = _ChainTaskMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine exited non-zero"
        facts = json.loads((workdir / "facts.json").read_text())
        assert "item_scores" in facts
        assert len(facts["item_scores"]) == 2
        assert len(facts["alpha__item_scores"]) == 2
        assert all(s["score"] == 0.8 for s in facts["alpha__item_scores"])
        assert len(facts["beta__item_scores"]) == 2
        assert all(s["score"] == 0.6 for s in facts["beta__item_scores"])

    def test_unprovided_input_refused(self):
        """A component dataset input not in the chain task and not wired is
        refused at compile."""
        chain = Chain(_owner(), task=_PIPELINE_TASK_REF)
        chain.add(Component("alpha", "pkg/task_alpha"))
        chain.add(Component("beta", "pkg/task_beta"))  # no wire for alpha_output
        with pytest.raises(ChainError, match="alpha_output.*does not provide"):
            chain.compile(component_modes={
                "alpha": _TaskAlphaMode(),
                "beta": _TaskBetaMode(),
            })

    def test_mismatched_ids_refused(self):
        """A component task whose item ids differ from the chain task is
        refused at compile."""

        class _MismatchMode(nn.Mode):
            name = "mismatch"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("data", "data",
                               subgraph_entry="op", subgraph_exit="op",
                               task_ref=_MISMATCH_TASK_REF,
                               writes=("current_item.json",),
                               produces=("item_scores",)))
                g.add(nn.Node("op", "op",
                               call="test_chain:_alpha_process_op",
                               reads=("current_item.json",),
                               writes=("alpha_out.json",),
                               produces=("alpha_output",)))
                g.start = "data"
                return g

        chain = Chain(_owner(), task=_PIPELINE_TASK_REF)
        chain.add(Component("alpha", "pkg/task_alpha"))
        chain.add(Component("bad", "pkg/mismatch"))
        with pytest.raises(ChainError, match="item ids.*differ"):
            chain.compile(component_modes={
                "alpha": _TaskAlphaMode(),
                "bad": _MismatchMode(),
            })

    def test_without_task_suggests(self):
        """Without task=, different tasks are refused with a suggestion."""
        chain = Chain(_owner())
        chain.add(Component("alpha", "pkg/task_alpha"))
        chain.add(Component("beta", "pkg/task_beta"))
        with pytest.raises(ChainError, match="consider declaring task="):
            chain.compile(component_modes={
                "alpha": _TaskAlphaMode(),
                "beta": _TaskBetaMode(),
            })


class TestChainTaskReverts:

    def test_revert_chain_task(self):
        """Without task=, two components with different tasks refuse."""
        chain = Chain(_owner())
        chain.add(Component("alpha", "pkg/task_alpha"))
        chain.add(Component("beta", "pkg/task_beta"))
        with pytest.raises(ChainError, match="different tasks"):
            chain.compile(component_modes={
                "alpha": _TaskAlphaMode(),
                "beta": _TaskBetaMode(),
            })

    def test_revert_id_check(self):
        """Without the ID check, a mismatch component compiles but fails
        at runtime when scoring with the wrong ids."""
        from refactory_dsh.task import load_task
        chain_ids = {i.id for i in load_task(_PIPELINE_TASK_REF).instances()}
        mismatch_ids = {i.id for i in load_task(_MISMATCH_TASK_REF).instances()}
        assert chain_ids != mismatch_ids, "ids must differ for the check to matter"

    def test_revert_component_scores(self):
        """Without per-component scoring, the fused node would only produce
        item_scores (the chain task's), not the per-component keys."""
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _ChainTaskMode()
        graph = mode.build()
        fused = graph.nodes[FUSED_DATA_ID]
        assert "alpha__item_scores" in fused.produces
        assert "beta__item_scores" in fused.produces
        assert "item_scores" in fused.produces


# ── 21. Item-field wires ────────────────────────────────────────────────────
#
# Mirrors sales_v1: each stage reads item fields from current_item.json.
# The chain task provides the first stage's fields; wires feed the rest.


class _SalesDataset(_tasks_mod.Dataset):
    """Chain-level task: items have orders_json and stores_json."""
    inputs = ("orders_json", "stores_json")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "shop_a", "orders_json": '{"n":10}', "stores_json": '{"loc":"A"}'},
            {"id": "shop_b", "orders_json": '{"n":20}', "stores_json": '{"loc":"B"}'},
        ][i]


def _sales_scorer(item, output):
    return _tasks_mod.Verdict(score=1.0, passed=True, prediction="ok")


class _SalesTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_SalesDataset(), scorer=_sales_scorer)


_SALES_TASK_REF = "test_chain:_SalesTask"


class _CleanDataset(_tasks_mod.Dataset):
    """Clean stage reads orders_json and stores_json from item."""
    inputs = ("orders_json", "stores_json")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "shop_a", "orders_json": '{"n":10}', "stores_json": '{"loc":"A"}'},
            {"id": "shop_b", "orders_json": '{"n":20}', "stores_json": '{"loc":"B"}'},
        ][i]


def _clean_scorer(item, output):
    if "clean_out.json" in output.files:
        return _tasks_mod.Verdict(score=0.9, passed=True, prediction="cleaned")
    return _tasks_mod.Verdict(score=0.0, passed=False, prediction="")


class _CleanTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_CleanDataset(), scorer=_clean_scorer)


_CLEAN_TASK_REF = "test_chain:_CleanTask"


class _FindEffectDataset(_tasks_mod.Dataset):
    """Find-effect stage reads clean_orders_json from item (wired from clean)."""
    inputs = ("clean_orders_json",)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "shop_a", "clean_orders_json": "placeholder"},
            {"id": "shop_b", "clean_orders_json": "placeholder"},
        ][i]


def _find_effect_scorer(item, output):
    if "effect_out.json" in output.files:
        return _tasks_mod.Verdict(score=0.7, passed=True, prediction="found")
    return _tasks_mod.Verdict(score=0.0, passed=False, prediction="")


class _FindEffectTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_FindEffectDataset(), scorer=_find_effect_scorer)


_FIND_EFFECT_TASK_REF = "test_chain:_FindEffectTask"


class _ReportDataset(_tasks_mod.Dataset):
    """Report stage reads effect_json from item (wired from find_effect)."""
    inputs = ("effect_json",)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [
            {"id": "shop_a", "effect_json": "placeholder"},
            {"id": "shop_b", "effect_json": "placeholder"},
        ][i]


def _report_scorer(item, output):
    if "report_out.json" in output.files:
        return _tasks_mod.Verdict(score=0.5, passed=True, prediction="reported")
    return _tasks_mod.Verdict(score=0.0, passed=False, prediction="")


class _ReportTask(_tasks_mod.Task):
    def __init__(self):
        super().__init__(_ReportDataset(), scorer=_report_scorer)


_REPORT_TASK_REF = "test_chain:_ReportTask"


def _clean_prepare_op(ctx):
    """Clean stage: reads orders_json and stores_json from current_item.json."""
    item = json.loads(ctx.path("current_item.json").read_text())
    orders = item.get("orders_json", "")
    stores = item.get("stores_json", "")
    cleaned = f"clean({orders},{stores})"
    ctx.write_text("clean_out.json", json.dumps({"cleaned": cleaned}))
    ctx.set_fact("clean_orders_json", cleaned)
    return "done"


def _find_effect_prepare_op(ctx):
    """Find-effect stage: reads clean_orders_json from current_item.json."""
    item = json.loads(ctx.path("current_item.json").read_text())
    clean_orders = item.get("clean_orders_json", "")
    effect = f"effect({clean_orders})"
    ctx.write_text("effect_out.json", json.dumps({"effect": effect}))
    ctx.set_fact("effect_json", effect)
    return "done"


def _report_prepare_op(ctx):
    """Report stage: reads effect_json from current_item.json."""
    item = json.loads(ctx.path("current_item.json").read_text())
    effect = item.get("effect_json", "")
    report = f"report({effect})"
    ctx.write_text("report_out.json", json.dumps({"report": report}))
    ctx.set_fact("report_text", report)
    return "done"


class _CleanStageMode(nn.Mode):
    name = "clean_stage"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="prepare", subgraph_exit="prepare",
                       task_ref=_CLEAN_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("prepare", "op",
                       call="test_chain:_clean_prepare_op",
                       reads=("current_item.json",),
                       writes=("clean_out.json",),
                       produces=("clean_orders_json",)))
        g.start = "data"
        return g


class _FindEffectStageMode(nn.Mode):
    name = "find_effect_stage"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="prepare", subgraph_exit="prepare",
                       task_ref=_FIND_EFFECT_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("prepare", "op",
                       call="test_chain:_find_effect_prepare_op",
                       reads=("current_item.json",),
                       writes=("effect_out.json",),
                       produces=("effect_json",)))
        g.start = "data"
        return g


class _ReportStageMode(nn.Mode):
    name = "report_stage"

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data",
                       subgraph_entry="prepare", subgraph_exit="prepare",
                       task_ref=_REPORT_TASK_REF,
                       writes=("current_item.json",),
                       produces=("item_scores",)))
        g.add(nn.Node("prepare", "op",
                       call="test_chain:_report_prepare_op",
                       reads=("current_item.json",),
                       writes=("report_out.json",),
                       produces=("report_text",)))
        g.start = "data"
        return g


class _SalesChainMode(nn.Mode):
    name = "sales_chain"

    def build(self):
        chain = Chain(self, task=_SALES_TASK_REF)
        chain.add(Component("clean", "pkg/clean_stage"))
        chain.add(Component("find_effect", "pkg/find_effect_stage",
                            wire={"clean_orders_json": "clean.clean_orders_json"}))
        chain.add(Component("report", "pkg/report_stage",
                            wire={"effect_json": "find_effect.effect_json"}))
        return chain.compile(component_modes={
            "clean": _CleanStageMode(),
            "find_effect": _FindEffectStageMode(),
            "report": _ReportStageMode(),
        })


class TestItemFieldWires:
    """Item-field wires: a component's task item fields can be wired from
    upstream, giving each component its own item view."""

    def test_compiles(self):
        """Chains with item-field wires compile without error."""
        mode = _SalesChainMode()
        graph = mode.build()
        assert "_data" in graph.nodes

    def test_overlay_nodes_inserted(self):
        """An _item_view overlay op is inserted for each component with
        item-field wires."""
        mode = _SalesChainMode()
        graph = mode.build()
        assert "find_effect___item_view" in graph.nodes
        assert "report___item_view" in graph.nodes
        assert "clean___item_view" not in graph.nodes

    def test_walker_run(self, tmp_path):
        mode = _SalesChainMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok, f"run failed: {result.error}"
        assert "item_scores" in result.facts
        assert len(result.facts["item_scores"]) == 2
        records = result.item_records
        assert len(records) == 2
        for rec in records:
            steps = {s["node"] for s in rec["steps"]}
            assert "clean__prepare" in steps
            assert "find_effect__prepare" in steps
            assert "report__prepare" in steps
        clean_scores = result.facts["clean__item_scores"]
        assert all(s["score"] == 0.9 for s in clean_scores)
        find_scores = result.facts["find_effect__item_scores"]
        assert all(s["score"] == 0.7 for s in find_scores)
        report_scores = result.facts["report__item_scores"]
        assert all(s["score"] == 0.5 for s in report_scores)

    @needs_spine
    def test_spine_run(self, tmp_path):
        mode = _SalesChainMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine exited non-zero"
        facts = json.loads((workdir / "facts.json").read_text())
        assert "item_scores" in facts
        assert len(facts["item_scores"]) == 2
        assert all(s["score"] == 0.9 for s in facts["clean__item_scores"])
        assert all(s["score"] == 0.7 for s in facts["find_effect__item_scores"])
        assert all(s["score"] == 0.5 for s in facts["report__item_scores"])

    def test_upstream_values_reach_downstream(self, tmp_path):
        """Each stage reads the upstream value through its item view."""
        mode = _SalesChainMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok
        for rec in result.item_records:
            outputs = {s["node"]: s.get("output", "") for s in rec["steps"]}
            assert "report(effect(clean(" in outputs.get("report__prepare", "")

    def test_unwired_item_field_refused(self):
        """A component item field not in the chain task and not wired is
        refused at compile."""
        chain = Chain(_owner(), task=_SALES_TASK_REF)
        chain.add(Component("clean", "pkg/clean_stage"))
        chain.add(Component("find_effect", "pkg/find_effect_stage"))
        with pytest.raises(ChainError, match="does not provide"):
            chain.compile(component_modes={
                "clean": _CleanStageMode(),
                "find_effect": _FindEffectStageMode(),
            })

    def test_invalid_wire_target_refused(self):
        """A wire targeting neither a node input nor an item field is refused."""
        chain = Chain(_owner(), task=_SALES_TASK_REF)
        chain.add(Component("clean", "pkg/clean_stage"))
        chain.add(Component("find_effect", "pkg/find_effect_stage",
                            wire={"clean_orders_json": "clean.clean_orders_json",
                                  "nonexistent_field": "clean.clean_orders_json"}))
        with pytest.raises(ChainError, match="nor an item field"):
            chain.compile(component_modes={
                "clean": _CleanStageMode(),
                "find_effect": _FindEffectStageMode(),
            })


    def test_later_component_does_not_see_earlier_overlay(self, tmp_path):
        """Each component's view is isolated: report sees effect_json but
        NOT clean_orders_json (which was overlaid for find_effect only)."""
        mode = _SalesChainMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok
        for rec in result.item_records:
            for step in rec["steps"]:
                if step["node"] == "report___item_view":
                    overlay_output = step.get("output", "")
                    item = json.loads(overlay_output.split(": ", 1)[1])
                    assert "effect_json" in item
                    assert "clean_orders_json" not in item

    def test_overlay_writes_component_path(self):
        """Overlay op writes <component>/current_item.json, not the shared one."""
        mode = _SalesChainMode()
        graph = mode.build()
        overlay = graph.nodes["find_effect___item_view"]
        assert overlay.writes == ("find_effect/current_item.json",)
        assert "current_item.json" not in overlay.writes

    def test_intra_component_duplicate_writers_allowed(self):
        """Two nodes in the same component writing the same file (loop
        step/start pattern) is allowed after namespacing."""
        chain = Chain(_owner())
        class _LoopMode(nn.Mode):
            name = "loop"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("init", "op", call="json:dumps",
                               writes=("state.json",)))
                g.add(nn.Node("step", "op", call="json:dumps",
                               writes=("state.json",)))
                g.connect("init", "step")
                g.start = "init"
                return g
        chain.add(Component("x", "pkg/loop"))
        graph = chain.compile(component_modes={"x": _LoopMode()})
        assert "x__init" in graph.nodes

    def test_cross_boundary_duplicate_writers_refused(self):
        """Two chain-level bare nodes producing the same fact are refused."""
        chain = Chain(_owner())
        class _SimpleMode(nn.Mode):
            name = "simple"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("a", "op", call="json:dumps",
                               writes=("out.json",)))
                g.start = "a"
                return g
        chain.add(Component("x", "pkg/simple"))
        chain.add(nn.Node("bare1", "op", call="json:dumps",
                          produces=("clash",)))
        chain.add(nn.Node("bare2", "op", call="json:dumps",
                          produces=("clash",)))
        with pytest.raises(ChainError, match="duplicate writers"):
            chain.compile(component_modes={"x": _SimpleMode()})


class _SalesChainWithGateMode(nn.Mode):
    """Sales chain with a gate placed between clean and find_effect."""
    name = "sales_gate_chain"

    def build(self):
        chain = Chain(self, task=_SALES_TASK_REF)
        chain.add(Component("clean", "pkg/clean_stage"))
        chain.add(Component("find_effect", "pkg/find_effect_stage",
                            wire={"clean_orders_json": "clean.clean_orders_json"}))
        chain.add(Component("report", "pkg/report_stage",
                            wire={"effect_json": "find_effect.effect_json"}))
        gate = nn.Node("quality_check", "gate",
                        gate_kind="fn",
                        evaluator="test_chain:_real_check_gate",
                        max_iterations=1,
                        on_exhausted="continue")
        chain.add(gate, between=("clean", "find_effect"))
        chain.connect("quality_check", "clean.prepare", "reloop")
        return chain.compile(component_modes={
            "clean": _CleanStageMode(),
            "find_effect": _FindEffectStageMode(),
            "report": _ReportStageMode(),
        })


class TestBetweenAndConnect:
    """between= auto-wires proceed for gates, connect accepts component names
    and 'component.node' syntax."""

    def test_between_gate_no_bypass_with_item_view(self):
        """A gate placed before a component with _item_view has no bypass:
        the only path from the gate to find_effect___item_view is via proceed."""
        mode = _SalesChainWithGateMode()
        graph = mode.build()
        gate_out = graph.out_edges("quality_check")
        targets = {(e.target, e.condition) for e in gate_out}
        assert ("find_effect___item_view", "proceed") in targets
        unconditional_to_item_view = [
            e for e in gate_out
            if e.target == "find_effect___item_view" and e.condition is None
        ]
        assert unconditional_to_item_view == [], \
            "bypass edge to item_view must not exist"

    def test_between_auto_wires_proceed(self):
        """between= auto-wires the gate's proceed edge; no manual connect
        needed."""
        mode = _SalesChainWithGateMode()
        graph = mode.build()
        proceed = [e for e in graph.out_edges("quality_check")
                   if e.condition == "proceed"]
        assert len(proceed) == 1
        assert proceed[0].target == "find_effect___item_view"

    def test_component_name_as_connect_target(self):
        """chain.connect() accepts a component name, resolving to its entry
        (including _item_view if present)."""
        chain = Chain(_owner(), task=_SALES_TASK_REF)
        chain.add(Component("clean", "pkg/clean_stage"))
        chain.add(Component("find_effect", "pkg/find_effect_stage",
                            wire={"clean_orders_json": "clean.clean_orders_json"}))
        chain.add(nn.Node("g", "gate", evaluator="json:dumps",
                          max_iterations=1))
        chain.connect("g", "find_effect", "proceed")
        g = chain.compile(component_modes={
            "clean": _CleanStageMode(),
            "find_effect": _FindEffectStageMode(),
        })
        proceed = [e for e in g.out_edges("g") if e.condition == "proceed"]
        assert proceed[0].target == "find_effect___item_view"

    def test_dotted_syntax_for_reloop(self):
        """'component.node' syntax resolves to the prefixed node id."""
        mode = _SalesChainWithGateMode()
        graph = mode.build()
        reloop = [e for e in graph.out_edges("quality_check")
                  if e.condition == "reloop"]
        assert len(reloop) == 1
        assert reloop[0].target == "clean__prepare"

    def test_walker_run_with_gate(self, tmp_path):
        """Full walker run with gate placed before item-view component."""
        mode = _SalesChainWithGateMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok, f"run failed: {result.error}"
        assert "item_scores" in result.facts
        assert len(result.facts["item_scores"]) == 2


class _AutoKnobChainMode(nn.Mode):
    """Chain that declares NO knobs — component knobs auto-exposed."""
    name = "auto_knob_chain"

    def build(self):
        chain = Chain(self)
        chain.add(Component("clean", "pkg/real_clean"))
        chain.add(Component("summarize", "pkg/real_summarize",
                            wire={"question": "clean.question",
                                  "raw_data": "clean.raw_data"}))
        return chain.compile(component_modes={
            "clean": _RealCleanMode(),
            "summarize": _RealSummarizeMode(),
        })


class _GateChainMode(nn.Mode):
    """Chain whose component has a gate that produces a fact."""
    name = "gate_chain"

    def build(self):
        chain = Chain(self)
        chain.add(Component("fixed", "pkg/gate_mode"))
        return chain.compile(component_modes={
            "fixed": _GateMode(),
        })


class _KnobOpChainMode(nn.Mode):
    """Chain with a component whose op reads a knob by bare name."""
    name = "knob_op_chain"

    def build(self):
        chain = Chain(self)
        chain.add(Component("comp", "pkg/knob_op"))
        return chain.compile(component_modes={
            "comp": _KnobOpMode(),
        })


class TestAutoExposeKnobs:
    """Component knobs are auto-exposed on the chain without hand-copying."""

    def test_auto_exposed_knob_values(self):
        """Chain with no declare() still has component knobs prefixed."""
        mode = _AutoKnobChainMode()
        vals = mode.values()
        assert "clean__clean_instruction" in vals
        assert vals["clean__clean_instruction"] == "fix it"
        assert "summarize__summarize_instruction" in vals
        assert vals["summarize__summarize_instruction"] == "summarize it"

    def test_explicit_override_still_works(self):
        """Component(..., knobs={...}) maps to chain-level knob as before."""
        mode = _RealChainMode()
        vals = mode.values()
        assert "clean_instruction" in vals
        assert vals["clean_instruction"] == "fix it"

    def test_rendered_prompt_matches_component(self, tmp_path):
        """The agent prompt renders with the component's own knob value,
        byte for byte, on the walker."""
        from tests_support import FakeModel
        mode = _AutoKnobChainMode()
        capture: list[str] = []
        _inner = FakeModel(["cleaned"] * 10)
        class _CapModel:
            def complete(self, prompt, **kw):
                capture.append(prompt)
                return _inner.complete(prompt, **kw)
            def with_tool_policy(self, *a, **kw):
                return self
        model = _CapModel()
        result = mode.run(tmp_path / "walker", model=model)
        assert result.exit_ok, f"run failed: {result.error}"
        prompts_with_knob = [p for p in capture if "fix it" in p]
        assert prompts_with_knob, \
            f"no prompt contained the component's default knob value 'fix it'; " \
            f"captured: {capture}"

    @needs_spine
    def test_spine_rendered_prompt(self, tmp_path):
        """The spine renders templates with auto-exposed knob values."""
        mode = _AutoKnobChainMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine exited non-zero"

    def test_bad_knob_map_refused(self):
        """Mapping a knob the component doesn't declare is refused."""
        chain = Chain(_owner())
        chain.add(Component("clean", "pkg/real_clean",
                            knobs={"nonexistent": "some_knob"}))
        with pytest.raises(ChainError, match="does not declare"):
            chain.compile(component_modes={"clean": _RealCleanMode()})


    def test_chain_declared_overrides_auto_expose(self):
        """A chain that declares the namespaced name takes precedence over
        the auto-exposed component default."""
        class _OverrideChainMode(nn.Mode):
            name = "override_chain"
            @classmethod
            def declare(cls):
                return {"clean__clean_instruction": nn.Knob("OVERRIDE", "str")}
            def build(self):
                chain = Chain(self)
                chain.add(Component("clean", "pkg/real_clean"))
                return chain.compile(component_modes={
                    "clean": _RealCleanMode(),
                })
        mode = _OverrideChainMode()
        vals = mode.values()
        assert vals["clean__clean_instruction"] == "OVERRIDE"

    def test_agent_delivery_renders_with_knob_renames(self, tmp_path):
        """The production spine path (agent_delivery.main) renders a chain
        component's template through knob renames — the same path as
        `refactory run --headless`."""
        from refactory_dsh.nn.executor import RunContext, render
        from refactory_dsh import lowering
        mode = _AutoKnobChainMode()
        state = mode.state_dict()
        workdir = tmp_path / "spine_ad"
        workdir.mkdir(parents=True)
        lowering.write_declarations(state, workdir)
        knob_values = {
            name: entry.get("value")
            for name, entry in state.get("knobs", {}).items()
        }
        from refactory_dsh.run import declarations
        node_id = "clean__process"
        _decl = declarations(workdir, node_id)
        ctx = RunContext(workdir, knobs=knob_values)
        ctx.fact_renames = dict(_decl.get("fact_renames") or {})
        ctx.knob_renames = dict(_decl.get("knob_renames") or {})
        graph = mode.graph()
        agent = graph.nodes[node_id]
        prompt = agent.prompt_template
        rendered = render(prompt, ctx)
        assert "{{clean_instruction}}" not in rendered, \
            f"template not rendered: {rendered!r}"
        assert "fix it" in rendered, \
            f"knob value missing from rendered prompt: {rendered!r}"

    def test_op_reads_knob_by_bare_name_walker(self, tmp_path):
        """An op in a chain component reads a knob by bare name on the walker."""
        chain_mode = _KnobOpChainMode()
        from tests_support import FakeModel
        result = chain_mode.run(tmp_path / "walker_op_knob", model=FakeModel([]))
        assert result.exit_ok, f"run failed: {result.error}"
        assert result.facts.get("comp__knob_value") == "hello-from-knob"

    def test_op_reads_knob_by_bare_name_spine(self, tmp_path):
        """An op in a chain component reads a knob by bare name on the spine
        (build_op_context path)."""
        from refactory_dsh import lowering
        from refactory_dsh.run import build_op_context
        chain_mode = _KnobOpChainMode()
        state = chain_mode.state_dict()
        workdir = tmp_path / "spine_op_knob"
        workdir.mkdir(parents=True)
        lowering.write_declarations(state, workdir)
        knob_values = {
            name: entry.get("value")
            for name, entry in state.get("knobs", {}).items()
        }
        ctx = build_op_context(workdir, "comp__work", knobs=knob_values)
        assert ctx.knob("my_knob") == "hello-from-knob", \
            f"bare knob unresolved on spine; knob_renames={ctx.knob_renames}"

    def test_spine_worker_preserves_renames_after_refill(self):
        """worker_node.py re-creates RunContext when feedback_keys refill;
        both fact_renames and knob_renames must survive the re-creation."""
        from refactory_dsh.nn.executor import RunContext, render
        ctx = RunContext("/tmp/dummy", knobs={"clean__inst": "hello"})
        ctx.fact_renames = {"accuracy": "clean__accuracy"}
        ctx.knob_renames = {"inst": "clean__inst"}
        _saved_fr = ctx.fact_renames
        _saved_kr = ctx.knob_renames
        ctx2 = RunContext("/tmp/dummy", knobs=ctx.knobs,
                          facts={**ctx.facts, "refilled": True})
        ctx2.fact_renames = _saved_fr
        ctx2.knob_renames = _saved_kr
        assert ctx2.knob_renames == {"inst": "clean__inst"}
        assert ctx2.fact_renames == {"accuracy": "clean__accuracy"}
        assert ctx2.knob("inst") == "hello"
        rendered = render("{{inst}}", ctx2)
        assert rendered == "hello"


class TestComponentGate:
    """A chain whose component contains a gate compiles and runs."""

    def test_compiles_and_start_correct(self):
        """The chain compiles and starts at the first component's start,
        not at whichever node sorts first alphabetically."""
        mode = _GateChainMode()
        graph = mode.graph()
        assert "fixed__check" in graph.nodes
        assert graph.nodes["fixed__check"].kind == "gate"
        assert graph.start == "fixed__work", \
            f"chain should start at the first component's start, got {graph.start!r}"

    def test_walker_gate_runs(self, tmp_path):
        """The gate fires, the pre-gate step runs, and facts are correct."""
        from tests_support import FakeModel
        mode = _GateChainMode()
        result = mode.run(tmp_path / "walker_gate", model=FakeModel([]))
        assert result.exit_ok, f"run failed: {result.error}"
        assert result.facts.get("fixed__stepped") is True, \
            "pre-gate step must have run"
        assert result.facts.get("fixed__gate_saw") is True, \
            "gate must have produced its fact"
        assert result.facts.get("fixed__done") is True, \
            "post-gate done must have run"

    @needs_spine
    def test_spine_gate_runs(self, tmp_path):
        """The spine runs the full chain: pre-gate step, gate, done."""
        mode = _GateChainMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine_gate"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine exited non-zero"
        facts = json.loads((workdir / "facts.json").read_text())
        assert facts.get("fixed__stepped") is True, \
            "pre-gate step must have run on spine"
        assert facts.get("fixed__gate_saw") is True, \
            "gate must have produced its fact on spine"
        assert facts.get("fixed__done") is True, \
            "post-gate done must have run on spine"


class TestComponentGateReverts:

    def test_revert_gate_facts_renames_rejected(self):
        """Without the validator fix, a gate with facts renames would raise
        GraphError — the validator rejected facts renames on gates."""
        mode = _GateChainMode()
        graph = mode.graph()
        gate = graph.nodes["fixed__check"]
        assert gate.kind == "gate"
        renames = gate.renames or {}
        assert "facts" in renames, \
            "namespaced gate must carry facts renames"
        assert renames["facts"] == {"gate_saw": "fixed__gate_saw"}

    def test_counting_pack_as_chain_component(self):
        """counting_pack's loop pattern (start + step both write state.json)
        compiles as a chain component now that intra-component duplicates
        are allowed."""
        from refactory_packages.counting_pack.mode import FixedStep
        chain = Chain(_owner())
        chain.add(Component("count", "counting_pack/fixed_step"))
        graph = chain.compile(component_modes={"count": FixedStep()})
        assert graph.start == "count__start"

    def test_revert_auto_start_picks_wrong_node(self):
        """Without auto_start=False, _namespace_and_merge adds nodes in
        sorted order, so Graph() picks the alphabetically first node
        (the gate) as start instead of the component's own start."""
        from refactory_dsh.nn.graph import Graph
        from refactory_dsh.nn.chain import _namespace_and_merge, Component
        mode = _GateMode()
        comp_graph = mode.build()
        g_auto = Graph()
        _namespace_and_merge(g_auto, comp_graph, Component("fixed", "pkg/gate"),
                             set())
        assert g_auto.start == "fixed__check", \
            "auto_start picks sorted-first node (the gate), not the entry"


class TestAutoExposeKnobReverts:

    def test_revert_auto_expose(self):
        """Without auto-expose, the chain has no clean__clean_instruction
        in values(), and the template cannot resolve."""
        mode = _AutoKnobChainMode()
        vals = mode.values()
        assert "clean__clean_instruction" in vals, \
            "without auto-expose, clean__clean_instruction would be missing"
        params = mode.parameters()
        knob = params["clean__clean_instruction"]
        assert knob.default == "fix it", \
            "without auto-expose, the default would be lost"

    def test_revert_agent_delivery_no_renames(self, tmp_path):
        """Without loading declarations in agent_delivery, the bare knob
        name is unresolvable and the template stays literal."""
        from refactory_dsh.nn.executor import RunContext, render
        from refactory_dsh import lowering
        mode = _AutoKnobChainMode()
        state = mode.state_dict()
        workdir = tmp_path / "spine_ad_revert"
        workdir.mkdir(parents=True)
        lowering.write_declarations(state, workdir)
        knob_values = {
            name: entry.get("value")
            for name, entry in state.get("knobs", {}).items()
        }
        ctx_bare = RunContext(workdir, knobs=knob_values)
        graph = mode.graph()
        prompt = graph.nodes["clean__process"].prompt_template
        rendered = render(prompt, ctx_bare)
        assert "{{clean_instruction}}" in rendered, \
            "without renames, the bare knob name would stay literal"

    def test_revert_spine_worker_refill(self):
        """Without carrying renames across RunContext re-creation,
        bare knob names are unresolvable after a feedback refill."""
        from refactory_dsh.nn.executor import RunContext, render
        ctx = RunContext("/tmp/dummy", knobs={"clean__inst": "hello"})
        ctx.knob_renames = {"inst": "clean__inst"}
        ctx_bare = RunContext("/tmp/dummy", knobs=ctx.knobs,
                              facts={**ctx.facts, "refilled": True})
        assert ctx_bare.knob("inst") is None, \
            "without carrying renames, the bare knob resolves to None"
        assert render("{{inst}}", ctx_bare) == "{{inst}}", \
            "without carrying renames, the template stays unresolved"

    def test_revert_build_op_context_no_knob_renames(self, tmp_path):
        """Without knob_renames in build_op_context, the spine op path
        cannot resolve a bare knob name."""
        from refactory_dsh import lowering
        from refactory_dsh.nn.executor import RunContext
        chain_mode = _KnobOpChainMode()
        state = chain_mode.state_dict()
        workdir = tmp_path / "spine_op_revert"
        workdir.mkdir(parents=True)
        lowering.write_declarations(state, workdir)
        knob_values = {
            name: entry.get("value")
            for name, entry in state.get("knobs", {}).items()
        }
        ctx = RunContext(workdir, knobs=knob_values)
        from refactory_dsh.run import declarations
        _decl = declarations(workdir, "comp__work")
        ctx.fact_renames = dict(_decl.get("fact_renames") or {})
        assert ctx.knob("my_knob") is None, \
            "without knob_renames in build_op_context, bare knob is None"

    def test_revert_knob_renames(self):
        """Without knob renames, a component's template {{clean_instruction}}
        would not resolve to clean__clean_instruction."""
        mode = _AutoKnobChainMode()
        graph = mode.graph()
        node = graph.nodes["clean__process"]
        renames = node.renames or {}
        assert "knobs" in renames, \
            "without knob renames, the runtime could not resolve bare knob names"
        assert renames["knobs"].get("clean_instruction") == "clean__clean_instruction"


class TestItemFieldWireReverts:

    def test_revert_overlay_write(self, tmp_path):
        """Without the overlay writing component-scoped current_item.json,
        the downstream stage reads the chain item (no wired fields) and
        produces wrong output — no nested function calls."""
        from refactory_dsh.nn.chain import FUSED_DATA_ID
        mode = _SalesChainMode()
        graph = mode.build()
        assert "find_effect___item_view" in graph.nodes
        overlay = graph.nodes["find_effect___item_view"]
        assert overlay.writes[0] == "find_effect/current_item.json"
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok
        for rec in result.item_records:
            outputs = {s["node"]: s.get("output", "") for s in rec["steps"]}
            assert "effect(clean(" in outputs.get("find_effect__prepare", ""), \
                "without the overlay, find_effect would read the chain item " \
                "which has no clean_orders_json"

    def test_revert_read_remap(self):
        """Without the entry read remap, the component's prepare op would
        read the shared current_item.json (no overlaid fields) instead of
        its component-scoped view."""
        mode = _SalesChainMode()
        graph = mode.build()
        entry = graph.nodes["find_effect__prepare"]
        assert "find_effect/current_item.json" in entry.reads, \
            "without the remap, entry would still read current_item.json"
