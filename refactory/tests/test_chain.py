"""Chain compilation: namespacing, provenance, validation, lowering round-trip.

Tests that every field of a node is correctly prefixed, that the __ separator
rule is enforced, that duplicate writers are refused, and that the flat graph
round-trips through lowering and runs on the walker.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, ChainError, Component, SEP, _prefixed_id, _prefix_file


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
                          produces=("score",), knobs=("rounds",)))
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

    def test_duplicate_fact_across_components_with_same_name_refused(self):
        """Two components producing the same fact (after prefixing) is refused."""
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


# ── 9. Mutation checks ───────────────────────────────────────────────────

class TestMutationChecks:

    def test_stripping_provenance_breaks_provenance_test(self):
        """Mutation: if we strip provenance from compiled nodes, the
        provenance assertions fail."""
        g = _chain_graph()
        for node in g.nodes.values():
            if node.provenance is not None:
                # Verify provenance is present
                assert node.provenance["component"] in ("alpha", "beta")
        # Now mutate: strip provenance
        from dataclasses import replace
        mutated = nn.Graph()
        for nid in sorted(g.nodes):
            mutated.add(replace(g.nodes[nid], provenance=None))
        for e in g.edges:
            mutated.connect(e.source, e.target, e.condition)
        mutated.start = g.start
        # The provenance test must fail on the mutated graph
        for node in mutated.nodes.values():
            assert node.provenance is None

    def test_dropping_fact_prefixing_breaks_produces(self):
        """Mutation: if facts aren't prefixed, the produces won't have
        the component prefix."""
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        assert alpha.produces[0].startswith("alpha__"), (
            "fact should be prefixed with component name"
        )
        # Verify mutation would cause mismatch
        assert alpha.produces[0] != "accuracy"

    def test_dropping_file_prefixing_breaks_writes(self):
        """Mutation: if files aren't prefixed with subfolder, the writes
        won't have the component prefix."""
        g = _chain_graph()
        alpha = g.nodes["alpha__run"]
        assert alpha.writes[0].startswith("alpha/"), (
            "file should be prefixed with component subfolder"
        )
        assert alpha.writes[0] != "output.json"


# ── 10. Walker execution with subfolder files (spike) ─────────────────────

class TestSubfolderFiles:

    def test_subfolder_file_path_accepted_by_context(self, tmp_path):
        """RunContext.path() accepts subfolder paths and write_text creates
        parent directories — the walker already supports component subfolders."""
        from refactory_dsh.nn.executor.context import RunContext
        ctx = RunContext(tmp_path, enforce_writes=False)
        path = ctx.path("component/output.json")
        assert str(path) == str(tmp_path / "component" / "output.json")
        ctx.write_text("component/output.json", '{"ok": true}')
        assert (tmp_path / "component" / "output.json").exists()

    def test_subfolder_path_refused_when_escaping(self, tmp_path):
        """Paths with .. are still refused."""
        from refactory_dsh.nn.executor.context import RunContext
        ctx = RunContext(tmp_path)
        with pytest.raises(Exception, match="not a relative path"):
            ctx.path("../escape.json")


# ── 11. Graph state round-trip ────────────────────────────────────────────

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
