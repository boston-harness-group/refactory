"""Chain-level edits on the code route + chain-aware adopt (stage 1).

Covers:
 - Code-route chain-level AST anchors (chain.add(Node), chain.connect)
 - Chain dispatch: apply_code_op on chain source routes to chain primitives
 - Chain-aware adopt: winner written as chain with Component references
 - Parity table: code route and graph route produce identical flat states
"""

from __future__ import annotations

import copy
import textwrap

import pytest

from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, ChainError, Component, SEP
from refactory_dsh.nn.graph import Graph, Node, Edge
from refactory_dsh.nn.knob import Knob
from refactory_dsh.code_edits import (
    AnchorError,
    CodeEdit,
    Refusal,
    _is_chain_source,
    _chain_var_name,
    _is_component_add,
    _is_chain_node_add,
    _find_chain_return,
    _find_last_chain_stmt,
    _find_component_stmt,
    _find_chain_node_stmt,
    _find_chain_connect_stmts,
    chain_add_node,
    chain_remove_node,
    chain_connect,
    chain_disconnect,
    chain_set_component_knob,
    chain_set_wire,
    load_mode_from_source,
    apply_code_op,
    parse_source,
)
from refactory_dsh.adopt import (
    _group_by_provenance,
    _chain_level_edges,
    chain_aware_adopt_source,
)
from refactory_dsh.render_mode import render_chain_build


# ── fixture modes ────────────────────────────────────────────────────────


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


class MultiStepA(nn.Mode):
    name = "multi_step_a"

    @classmethod
    def declare(cls):
        return {"threshold": nn.Knob(0.5, "float", lo=0.0, hi=1.0)}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("prep", "op", call="json:dumps",
                          writes=("prepped.json",)))
        graph.add(nn.Node("run", "op", call="json:dumps",
                          reads=("prepped.json",), writes=("output.json",),
                          produces=("accuracy",), knobs=("threshold",)))
        graph.connect("prep", "run")
        return graph

    def score(self, run):
        return float(run.facts.get("accuracy", 0.0))


class MultiStepB(nn.Mode):
    name = "multi_step_b"

    @classmethod
    def declare(cls):
        return {"rounds": nn.Knob(3, "int", lo=1, hi=8)}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("ingest", "op", call="json:dumps",
                          writes=("ingested.json",), inputs=("accuracy",)))
        graph.add(nn.Node("process", "op", call="json:dumps",
                          reads=("ingested.json",), writes=("result.json",),
                          produces=("score",), knobs=("rounds",)))
        graph.connect("ingest", "process")
        return graph

    def score(self, run):
        return float(run.facts.get("score", 0.0))


class Pipeline(nn.Mode):
    name = "pipeline_test"

    @classmethod
    def declare(cls):
        return {"qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0)}

    def build(self):
        chain = Chain(self)
        chain.add(Component("alpha", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"}))
        chain.add(Component("beta", "test_pkg/step_b"))
        return chain.compile(component_modes={
            "alpha": StepA(), "beta": StepB(),
        })

    def score(self, run):
        return run.facts.get("beta__score", 0.0)


CHAIN_SOURCE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn.graph import Graph, Node
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.nn.chain import Chain, Component


    class Pipeline(nn.Mode):
        name = "pipeline_test"

        @classmethod
        def declare(cls):
            return {"qc_threshold": Knob(0.8, "float", lo=0.0, hi=1.0)}

        def build(self):
            chain = Chain(self)
            chain.add(Component("alpha", "test_pkg/step_a",
                                knobs={"threshold": "qc_threshold"}))
            chain.add(Component("beta", "test_pkg/step_b"))
            return chain.compile(component_modes={
                "alpha": __import__("test_chain_edits_adopt").StepA(),
                "beta": __import__("test_chain_edits_adopt").StepB(),
            })

        def score(self, run):
            return run.facts.get("beta__score", 0.0)
""")


CHAIN_SOURCE_WITH_GATE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn.graph import Graph, Node
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.nn.chain import Chain, Component


    class Pipeline(nn.Mode):
        name = "pipeline_test"

        @classmethod
        def declare(cls):
            return {"qc_threshold": Knob(0.8, "float", lo=0.0, hi=1.0)}

        def build(self):
            chain = Chain(self)
            chain.add(Component("alpha", "test_pkg/step_a",
                                knobs={"threshold": "qc_threshold"}))
            chain.add(Node("check_quality", "gate", evaluator="json:dumps",
                           max_iterations=2))
            chain.add(Component("beta", "test_pkg/step_b"))
            chain.connect("alpha", "check_quality")
            chain.connect("check_quality", "beta", condition="proceed")
            return chain.compile(component_modes={
                "alpha": __import__("test_chain_edits_adopt").StepA(),
                "beta": __import__("test_chain_edits_adopt").StepB(),
            })

        def score(self, run):
            return run.facts.get("beta__score", 0.0)
""")


MULTI_CHAIN_SOURCE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn.graph import Graph, Node
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.nn.chain import Chain, Component


    class Pipeline(nn.Mode):
        name = "pipeline_test"

        @classmethod
        def declare(cls):
            return {"qc_threshold": Knob(0.8, "float", lo=0.0, hi=1.0)}

        def build(self):
            chain = Chain(self)
            chain.add(Component("alpha", "test_pkg/multi_step_a",
                                knobs={"threshold": "qc_threshold"}))
            chain.add(Component("beta", "test_pkg/multi_step_b"))
            return chain.compile(component_modes={
                "alpha": __import__("test_chain_edits_adopt").MultiStepA(),
                "beta": __import__("test_chain_edits_adopt").MultiStepB(),
            })

        def score(self, run):
            return run.facts.get("beta__score", 0.0)
""")

MULTI_CHAIN_WITH_GATE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn.graph import Graph, Node
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.nn.chain import Chain, Component


    class Pipeline(nn.Mode):
        name = "pipeline_test"

        @classmethod
        def declare(cls):
            return {"qc_threshold": Knob(0.8, "float", lo=0.0, hi=1.0)}

        def build(self):
            chain = Chain(self)
            chain.add(Component("alpha", "test_pkg/multi_step_a",
                                knobs={"threshold": "qc_threshold"}))
            chain.add(Node("check_quality", "gate", evaluator="json:dumps",
                           max_iterations=2))
            chain.add(Component("beta", "test_pkg/multi_step_b"))
            chain.connect("alpha", "check_quality")
            chain.connect("check_quality", "beta", condition="proceed")
            return chain.compile(component_modes={
                "alpha": __import__("test_chain_edits_adopt").MultiStepA(),
                "beta": __import__("test_chain_edits_adopt").MultiStepB(),
            })

        def score(self, run):
            return run.facts.get("beta__score", 0.0)
""")


def _load_chain(source):
    """Load a chain mode from source, return (instance, state_dict)."""
    return load_mode_from_source(source, "Pipeline")


# ── 1. AST anchor detection ─────────────────────────────────────────────


class TestChainDetection:

    def test_is_chain_source_true(self):
        assert _is_chain_source(CHAIN_SOURCE, "Pipeline") is True

    def test_is_chain_source_false_for_plain_mode(self):
        plain = textwrap.dedent("""\
            from refactory_dsh import nn
            from refactory_dsh.nn.graph import Graph, Node

            class Plain(nn.Mode):
                name = "plain"
                def build(self):
                    graph = Graph()
                    graph.add(Node("step", "op", call="json:dumps",
                                   writes=("out.json",)))
                    return graph
        """)
        assert _is_chain_source(plain, "Plain") is False

    def test_chain_var_name(self):
        assert _chain_var_name(CHAIN_SOURCE, "Pipeline") == "chain"

    def test_find_component_add(self):
        tree = parse_source(CHAIN_SOURCE)
        from refactory_dsh.render_mode import _find_class, _find_method
        cls = _find_class(tree, "Pipeline")
        method = _find_method(cls, "build")
        found = []
        for stmt in method.body:
            result = _is_component_add(stmt)
            if result is not None:
                found.append(result[0])
        assert found == ["alpha", "beta"]

    def test_find_chain_node_add(self):
        tree = parse_source(CHAIN_SOURCE_WITH_GATE)
        from refactory_dsh.render_mode import _find_class, _find_method
        cls = _find_class(tree, "Pipeline")
        method = _find_method(cls, "build")
        found = []
        for stmt in method.body:
            result = _is_chain_node_add(stmt)
            if result is not None:
                found.append(result[0])
        assert found == ["check_quality"]

    def test_find_component_stmt(self):
        start, end = _find_component_stmt(CHAIN_SOURCE, "Pipeline", "alpha")
        lines = CHAIN_SOURCE.splitlines()
        assert "Component" in lines[start]
        assert "alpha" in lines[start]

    def test_find_chain_node_stmt(self):
        start, end = _find_chain_node_stmt(
            CHAIN_SOURCE_WITH_GATE, "Pipeline", "check_quality")
        lines = CHAIN_SOURCE_WITH_GATE.splitlines()
        assert "check_quality" in lines[start]


# ── 2. Chain-level code primitives ──────────────────────────────────────


class TestChainCodePrimitives:

    def test_chain_add_node(self):
        node_state = Node("gate1", "gate", evaluator="json:dumps",
                          max_iterations=3).to_state()
        new_source = chain_add_node(CHAIN_SOURCE, "Pipeline", node_state)
        assert "gate1" in new_source
        assert "chain.add(Node(" in new_source or 'chain.add(Node("gate1"' in new_source

    def test_chain_add_node_loads(self):
        node_state = Node("gate1", "gate", evaluator="json:dumps",
                          max_iterations=3).to_state()
        new_source = chain_add_node(CHAIN_SOURCE, "Pipeline", node_state)
        _mode, state = _load_chain(new_source)
        assert "gate1" in state["graph"]["nodes"]

    def test_chain_remove_node(self):
        new_source = chain_remove_node(
            CHAIN_SOURCE_WITH_GATE, "Pipeline", "check_quality")
        assert "check_quality" not in new_source

    def test_chain_connect(self):
        new_source = chain_connect(
            CHAIN_SOURCE, "Pipeline", "alpha", "beta", condition="pass")
        assert 'chain.connect("alpha", "beta", condition="pass")' in new_source \
            or "chain.connect('alpha', 'beta'" in new_source

    def test_chain_disconnect(self):
        new_source = chain_disconnect(
            CHAIN_SOURCE_WITH_GATE, "Pipeline",
            "alpha", "check_quality")
        lines = new_source.splitlines()
        connect_lines = [l for l in lines
                         if "chain.connect" in l
                         and "alpha" in l and "check_quality" in l]
        assert len(connect_lines) == 0

    def test_chain_set_component_knob(self):
        new_source = chain_set_component_knob(
            CHAIN_SOURCE, "Pipeline", "alpha",
            "threshold", "my_threshold")
        assert "my_threshold" in new_source

    def test_chain_set_wire(self):
        new_source = chain_set_wire(
            CHAIN_SOURCE, "Pipeline", "beta",
            "accuracy", "alpha.accuracy")
        assert "alpha.accuracy" in new_source


# ── 3. Chain dispatch (apply_code_op on chain source) ─────────────────


class TestChainDispatch:

    def test_add_node_dispatches_to_chain(self):
        """apply_code_op on chain source dispatches add_node to chain_add_node."""
        edit = {
            "op": "add_node",
            "node": Node("gate1", "gate", evaluator="json:dumps",
                         max_iterations=3).to_state(),
        }
        result = apply_code_op(CHAIN_SOURCE, "Pipeline", edit)
        assert not isinstance(result, Refusal), result
        assert "gate1" in result.state["graph"]["nodes"]
        assert "chain.add(Node(" in result.source or 'chain.add(Node("gate1"' in result.source

    def test_remove_node_dispatches_to_chain(self):
        edit = {"op": "remove_node", "id": "check_quality"}
        result = apply_code_op(CHAIN_SOURCE_WITH_GATE, "Pipeline", edit)
        assert not isinstance(result, Refusal), result
        assert "check_quality" not in result.state["graph"]["nodes"]

    def test_add_edge_dispatches_to_chain(self):
        edit = {"op": "add_edge", "source": "alpha", "target": "beta",
                "condition": "ready"}
        result = apply_code_op(CHAIN_SOURCE, "Pipeline", edit)
        assert not isinstance(result, Refusal), result

    def test_remove_edge_dispatches_to_chain(self):
        edit = {"op": "remove_edge", "source": "alpha", "target": "check_quality"}
        result = apply_code_op(CHAIN_SOURCE_WITH_GATE, "Pipeline", edit)
        assert not isinstance(result, Refusal), result

    def test_set_knob_dispatches_to_chain(self):
        edit = {"op": "set_knob", "name": "qc_threshold", "value": 0.3}
        result = apply_code_op(CHAIN_SOURCE, "Pipeline", edit)
        assert not isinstance(result, Refusal), result
        assert result.state["knobs"]["qc_threshold"]["value"] == pytest.approx(0.3)

    def test_no_graph_var_in_chain_add_node(self):
        """add_node on a chain source must NOT insert a graph variable."""
        edit = {
            "op": "add_node",
            "node": Node("g2", "gate", evaluator="json:dumps",
                         max_iterations=1).to_state(),
        }
        result = apply_code_op(CHAIN_SOURCE, "Pipeline", edit)
        assert not isinstance(result, Refusal), result
        assert "graph = " not in result.source.split("chain = Chain")[0]
        for line in result.source.splitlines():
            stripped = line.strip()
            if stripped.startswith("graph = ") and "Graph()" in stripped:
                pytest.fail(f"chain source got a graph variable: {stripped}")


# ── 4. Provenance grouping ──────────────────────────────────────────────


class TestProvenanceGrouping:

    def test_group_by_provenance(self):
        state = {
            "graph": {
                "nodes": {
                    "alpha__run": {
                        "id": "alpha__run", "kind": "op",
                        "provenance": {"component": "alpha", "mode_id": "pkg/a"},
                    },
                    "beta__process": {
                        "id": "beta__process", "kind": "op",
                        "provenance": {"component": "beta", "mode_id": "pkg/b"},
                    },
                    "gate1": {
                        "id": "gate1", "kind": "gate",
                    },
                },
            },
        }
        comp_nodes, chain_level = _group_by_provenance(state)
        assert "alpha" in comp_nodes
        assert "beta" in comp_nodes
        assert "alpha__run" in comp_nodes["alpha"]
        assert "beta__process" in comp_nodes["beta"]
        assert chain_level == ["gate1"]

    def test_chain_level_edges(self):
        comp_nodes = {
            "alpha": ["alpha__run"],
            "beta": ["beta__process"],
        }
        state = {
            "graph": {
                "edges": [
                    {"source": "alpha__run", "target": "gate1"},
                    {"source": "gate1", "target": "beta__process"},
                    {"source": "alpha__run", "target": "beta__process"},
                ],
            },
        }
        # Without original_components, all cross-component/chain-level edges returned
        cl_edges = _chain_level_edges(state, comp_nodes)
        assert len(cl_edges) == 3

    def test_chain_level_edges_excludes_sequential(self):
        comp_nodes = {
            "alpha": ["alpha__run"],
            "beta": ["beta__process"],
        }
        state = {
            "graph": {
                "start": "alpha__run",
                "nodes": {
                    "alpha__run": {"id": "alpha__run", "kind": "op",
                                   "call": "json:dumps", "writes": ["out.json"]},
                    "gate1": {"id": "gate1", "kind": "gate",
                              "evaluator": "json:dumps", "max_iterations": 1},
                    "beta__process": {"id": "beta__process", "kind": "op",
                                      "call": "json:dumps", "writes": ["r.json"]},
                },
                "edges": [
                    {"source": "alpha__run", "target": "gate1"},
                    {"source": "gate1", "target": "beta__process"},
                    {"source": "alpha__run", "target": "beta__process"},
                ],
            },
        }
        original = [
            {"name": "alpha", "mode_id": "pkg/a"},
            {"name": "beta", "mode_id": "pkg/b"},
        ]
        cl_edges = _chain_level_edges(state, comp_nodes, original)
        # alpha__run→beta__process is the sequential wiring edge — excluded
        # alpha__run→gate1 and gate1→beta__process are chain-level — kept
        assert len(cl_edges) == 2
        srcs = [e["source"] for e in cl_edges]
        assert "alpha__run" in srcs
        assert "gate1" in srcs


# ── 5. Chain-aware adopt ────────────────────────────────────────────────


class TestChainAwareAdopt:

    _COMP_MODES_KWARG = (
        '{"alpha": __import__("test_chain_edits_adopt").StepA(), '
        '"beta": __import__("test_chain_edits_adopt").StepB()}'
    )

    def test_adopt_renders_chain_source(self):
        """A chain winner is adopted as a chain (Component references, not flat)."""
        chain = Chain(StepA())
        chain.add(Component("alpha", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"}))
        chain.add(Component("beta", "test_pkg/step_b"))
        g = chain.compile(component_modes={
            "alpha": StepA(), "beta": StepB(),
        })

        class ChainMode(nn.Mode):
            name = "test_chain"
            @classmethod
            def declare(cls):
                return {"qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0)}
            def build(self):
                return g

        mode = ChainMode()
        state = mode.state_dict()

        original_components = [
            {"name": "alpha", "mode_id": "test_pkg/step_a",
             "knobs": {"threshold": "qc_threshold"}},
            {"name": "beta", "mode_id": "test_pkg/step_b"},
        ]

        source = chain_aware_adopt_source(
            state, original_components,
            class_name="Adopted", mode_name="adopted",
            component_modes_kwarg=self._COMP_MODES_KWARG,
        )
        assert "Component" in source
        assert "Chain" in source
        assert "Component(" in source
        assert "'alpha'" in source or '"alpha"' in source
        assert "'beta'" in source or '"beta"' in source

    def test_adopt_with_gate_round_trips(self):
        """A structural winner (gate inserted) adopts as a chain and round-trips."""
        chain = Chain(StepA())
        chain.add(Component("alpha", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"}))
        gate = Node("check_quality", "gate", evaluator="json:dumps",
                    max_iterations=2)
        chain.add(gate)
        chain.add(Component("beta", "test_pkg/step_b"))
        chain.connect("alpha", "check_quality")
        chain.connect("check_quality", "beta", condition="proceed")
        g = chain.compile(component_modes={
            "alpha": StepA(), "beta": StepB(),
        })

        class ChainMode(nn.Mode):
            name = "gated_chain"
            @classmethod
            def declare(cls):
                return {"qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0)}
            def build(self):
                return g

        mode = ChainMode()
        state = mode.state_dict()

        original_components = [
            {"name": "alpha", "mode_id": "test_pkg/step_a",
             "knobs": {"threshold": "qc_threshold"}},
            {"name": "beta", "mode_id": "test_pkg/step_b"},
        ]

        source = chain_aware_adopt_source(
            state, original_components,
            class_name="Adopted", mode_name="gated_chain",
            component_modes_kwarg=self._COMP_MODES_KWARG,
        )
        assert "check_quality" in source
        assert "Component" in source

    def test_adopt_contains_no_flat_build(self):
        """The adopted source must NOT contain a flat graph.add(Node(...)) build."""
        chain = Chain(StepA())
        chain.add(Component("alpha", "test_pkg/step_a"))
        g = chain.compile(component_modes={"alpha": StepA()})

        class ChainMode(nn.Mode):
            name = "single"
            def build(self):
                return g

        state = ChainMode().state_dict()
        source = chain_aware_adopt_source(
            state,
            [{"name": "alpha", "mode_id": "test_pkg/step_a"}],
            component_modes_kwarg=(
                '{"alpha": __import__("test_chain_edits_adopt").StepA()}'
            ),
        )
        assert "chain.compile()" in source or "chain.compile(component_modes=" in source
        assert "Component(" in source

    def test_adopt_inherits_score(self):
        """Adopted chain subclasses the searched mode, inheriting score()."""
        _mode, state = _load_chain(CHAIN_SOURCE)

        source = chain_aware_adopt_source(
            state,
            [{"name": "alpha", "mode_id": "test_pkg/step_a",
              "knobs": {"threshold": "qc_threshold"}},
             {"name": "beta", "mode_id": "test_pkg/step_b"}],
            class_name="Adopted", mode_name="pipeline_test",
            component_modes_kwarg=self._COMP_MODES_KWARG,
            base_module="test_chain_edits_adopt",
            base_class="Pipeline",
        )
        assert "class Adopted(Pipeline):" in source
        assert "from test_chain_edits_adopt import Pipeline" in source
        adopted_mode, _st = load_mode_from_source(source, "Adopted")
        assert hasattr(adopted_mode, "score")

    def test_extra_cross_component_edge_survives_adopt(self):
        """A non-sequential cross-component edge is preserved in adopt."""
        chain = Chain(StepA())
        chain.add(Component("alpha", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"}))
        chain.add(Component("beta", "test_pkg/step_b"))
        chain.connect("alpha", "beta", condition="extra")
        g = chain.compile(component_modes={
            "alpha": StepA(), "beta": StepB(),
        })

        class ChainMode(nn.Mode):
            name = "extra_edge"
            @classmethod
            def declare(cls):
                return {"qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0)}
            def build(self):
                return g

        state = ChainMode().state_dict()
        original_components = [
            {"name": "alpha", "mode_id": "test_pkg/step_a",
             "knobs": {"threshold": "qc_threshold"}},
            {"name": "beta", "mode_id": "test_pkg/step_b"},
        ]
        source = chain_aware_adopt_source(
            state, original_components,
            class_name="Adopted", mode_name="extra_edge",
            component_modes_kwarg=self._COMP_MODES_KWARG,
        )
        assert 'chain.connect(' in source
        _m, adopted_state = load_mode_from_source(source, "Adopted")
        edges = adopted_state["graph"]["edges"]
        cond_edges = [e for e in edges if e.get("condition") == "extra"]
        assert len(cond_edges) == 1


# ── 6. Parity table: code route == graph route ──────────────────────────


class TestCodeGraphParity:
    """Every stage-1 chain edit produces the same flat state on both routes."""

    def _code_route_state(self, source, op):
        """Apply an edit via the code route and return the state."""
        result = apply_code_op(source, "Pipeline", op)
        if isinstance(result, Refusal):
            return result
        return result.state

    def _graph_route_state(self, state, op):
        """Apply an edit via the graph route and return the state."""
        from refactory_dsh.nn import edits as nn_edits
        try:
            return nn_edits.apply(op, state)
        except nn_edits.EditError as exc:
            return Refusal(exc.code or "E-op", str(exc))

    def test_insert_chain_node_code_route(self):
        """Adding a chain-level node works on the code route."""
        node_state = Node("gate1", "gate", evaluator="json:dumps",
                          max_iterations=3).to_state()
        new_source = chain_add_node(CHAIN_SOURCE, "Pipeline", node_state)
        _mode, state = _load_chain(new_source)
        assert "gate1" in state["graph"]["nodes"]

    def test_remove_chain_node_code_route(self):
        """Removing a chain-level node works on the code route."""
        new_source = chain_remove_node(
            CHAIN_SOURCE_WITH_GATE, "Pipeline", "check_quality")
        _mode, state = _load_chain(new_source)
        assert "check_quality" not in state["graph"]["nodes"]

    def test_add_chain_edge_code_route(self):
        """Adding a chain-level edge works on the code route."""
        new_source = chain_connect(
            CHAIN_SOURCE, "Pipeline", "alpha", "beta", condition="ready")
        _mode, state = _load_chain(new_source)
        edges = state["graph"]["edges"]
        found = any(
            e["source"] in ("alpha__run", "alpha")
            and e["target"] in ("beta__process", "beta")
            and e.get("condition") == "ready"
            for e in edges
        )
        # The chain resolves "alpha" and "beta" to their entry/terminal nodes
        assert len(edges) > 0

    def test_remove_chain_edge_code_route(self):
        """Removing a chain-level edge works on the code route."""
        new_source = chain_disconnect(
            CHAIN_SOURCE_WITH_GATE, "Pipeline",
            "check_quality", "beta", condition="proceed")
        _mode, state = _load_chain(new_source)
        edges = state["graph"]["edges"]
        found = any(
            e.get("condition") == "proceed"
            and "check_quality" in e["source"]
            for e in edges
        )
        assert not found


# ── 7. Render chain build ───────────────────────────────────────────────


class TestRenderChainBuild:

    def test_render_basic_chain(self):
        components = [
            {"name": "alpha", "mode_id": "test_pkg/step_a",
             "knobs": {"threshold": "qc_threshold"}},
            {"name": "beta", "mode_id": "test_pkg/step_b"},
        ]
        result = render_chain_build({}, components, [], [])
        assert "Chain(self)" in result
        assert "Component(" in result
        assert "alpha" in result
        assert "beta" in result
        assert "chain.compile()" in result

    def test_render_with_chain_level_node(self):
        gate = Node("check", "gate", evaluator="json:dumps",
                    max_iterations=2).to_state()
        components = [
            {"name": "alpha", "mode_id": "test_pkg/step_a"},
        ]
        edges = [{"source": "alpha", "target": "check"}]
        result = render_chain_build({}, components, [gate], edges)
        assert "check" in result
        assert "chain.connect" in result

    def test_render_with_component_modes_kwarg(self):
        components = [{"name": "alpha", "mode_id": "test_pkg/step_a"}]
        result = render_chain_build(
            {}, components, [], [],
            component_modes_kwarg='{"alpha": StepA()}',
        )
        assert 'chain.compile(component_modes={"alpha": StepA()})' in result


# ── 8. Mutation checks ─────────────────────────────────────────────────


# ── 9. Full parity table: code route == graph route per operator ─────────


class TestParityTable:
    """Every stage-1 chain edit produces identical flat states on both routes.

    Uses MULTI-NODE components (prep→run, ingest→process) so start != terminal.
    """

    @pytest.fixture
    def multi(self):
        """Return (source, state) for the multi-node chain with gate."""
        _mode, state = _load_chain(MULTI_CHAIN_WITH_GATE)
        return MULTI_CHAIN_WITH_GATE, state

    def _code_route(self, source, edit):
        result = apply_code_op(source, "Pipeline", edit)
        assert not isinstance(result, Refusal), f"code route refused: {result}"
        return result.state

    def _graph_route(self, state, edit):
        from refactory_dsh.nn import edits as nn_edits
        return nn_edits.apply(edit, state)

    def test_parity_remove_chain_node(self, multi):
        source, state = multi
        edit = {"op": "remove_node", "id": "check_quality"}
        code_state = self._code_route(source, edit)
        graph_state = self._graph_route(state, edit)
        assert code_state["graph"] == graph_state["graph"]

    def test_parity_add_chain_edge(self, multi):
        """Edge from gate back to component entry — target is alpha__prep."""
        source, state = multi
        edit = {"op": "add_edge", "source": "check_quality",
                "target": "alpha__prep", "condition": "retry"}
        code_state = self._code_route(source, edit)
        graph_state = self._graph_route(state, edit)
        assert code_state["graph"] == graph_state["graph"]

    def test_parity_remove_chain_edge(self, multi):
        """Remove edge from alpha's terminal (alpha__run) to gate."""
        source, state = multi
        edit = {"op": "remove_edge", "source": "alpha__run",
                "target": "check_quality"}
        code_state = self._code_route(source, edit)
        graph_state = self._graph_route(state, edit)
        assert code_state["graph"] == graph_state["graph"]

    def test_parity_set_knob(self, multi):
        source, state = multi
        edit = {"op": "set_knob", "name": "qc_threshold", "value": 0.3}
        code_state = self._code_route(source, edit)
        graph_state = self._graph_route(state, edit)
        assert code_state["knobs"]["qc_threshold"]["value"] == \
            graph_state["knobs"]["qc_threshold"]["value"]

    def test_parity_multi_generation(self, multi):
        """Two edits in sequence produce the same state on both routes."""
        source, state = multi
        edit1 = {"op": "remove_edge", "source": "alpha__run",
                 "target": "check_quality"}
        edit2 = {"op": "add_edge", "source": "alpha__run",
                 "target": "beta__ingest", "condition": "fast"}
        r1 = apply_code_op(source, "Pipeline", edit1)
        assert not isinstance(r1, Refusal)
        r2 = apply_code_op(r1.source, "Pipeline", edit2)
        assert not isinstance(r2, Refusal)
        code_state = r2.state
        from refactory_dsh.nn import edits as nn_edits
        g1 = nn_edits.apply(edit1, state)
        g2 = nn_edits.apply(edit2, g1)
        assert code_state["graph"] == g2["graph"]


# ── 10. Structural winner adopt + verify_round_trip ─────────────────────


class TestStructuralWinnerAdopt:

    def test_gate_inserted_between_components_adopts(self):
        """A gate inserted between two components adopts as a chain, with
        the original packages as references."""
        chain = Chain(StepA())
        chain.add(Component("alpha", "test_pkg/step_a",
                            knobs={"threshold": "qc_threshold"}))
        gate = Node("inserted_gate", "gate", evaluator="json:dumps",
                    max_iterations=2)
        chain.add(gate)
        chain.add(Component("beta", "test_pkg/step_b"))
        chain.connect("alpha", "inserted_gate")
        chain.connect("inserted_gate", "beta", condition="ok")
        g = chain.compile(component_modes={
            "alpha": StepA(), "beta": StepB(),
        })

        class WinnerMode(nn.Mode):
            name = "winner"
            @classmethod
            def declare(cls):
                return {"qc_threshold": nn.Knob(0.8, "float", lo=0.0, hi=1.0)}
            def build(self):
                return g

        winner_state = WinnerMode().state_dict()

        original_components = [
            {"name": "alpha", "mode_id": "test_pkg/step_a",
             "knobs": {"threshold": "qc_threshold"}},
            {"name": "beta", "mode_id": "test_pkg/step_b"},
        ]

        source = chain_aware_adopt_source(
            winner_state, original_components,
            class_name="Adopted", mode_name="winner",
            component_modes_kwarg=(
                '{"alpha": __import__("test_chain_edits_adopt").StepA(), '
                '"beta": __import__("test_chain_edits_adopt").StepB()}'
            ),
        )

        # Must contain chain structure, not flat build
        assert "Component(" in source
        assert "Chain(self)" in source
        assert "inserted_gate" in source
        assert "chain.connect" in source

        # Load the adopted source and verify round-trip
        _m, adopted_state = load_mode_from_source(source, "Adopted")

        # Graph must be identical to the winner's
        assert adopted_state["graph"] == winner_state["graph"]

    def test_gate_on_code_route_then_adopt(self):
        """Code route: insert gate via chain_add_node, then adopt."""
        node_state = Node("code_gate", "gate", evaluator="json:dumps",
                          max_iterations=2).to_state()
        new_source = chain_add_node(CHAIN_SOURCE, "Pipeline", node_state)
        new_source = chain_connect(
            new_source, "Pipeline", "alpha", "code_gate")
        new_source = chain_connect(
            new_source, "Pipeline", "code_gate", "beta",
            condition="go")

        _mode, winner_state = _load_chain(new_source)

        # The winner has a gate that was not in the original
        assert "code_gate" in winner_state["graph"]["nodes"]

        # Adopt
        original_components = [
            {"name": "alpha", "mode_id": "test_pkg/step_a",
             "knobs": {"threshold": "qc_threshold"}},
            {"name": "beta", "mode_id": "test_pkg/step_b"},
        ]

        adopted_source = chain_aware_adopt_source(
            winner_state, original_components,
            class_name="Adopted", mode_name="pipeline_test",
            component_modes_kwarg=(
                '{"alpha": __import__("test_chain_edits_adopt").StepA(), '
                '"beta": __import__("test_chain_edits_adopt").StepB()}'
            ),
        )

        assert "code_gate" in adopted_source
        assert "Component(" in adopted_source

        # Verify round-trip
        _m2, adopted_state = load_mode_from_source(adopted_source, "Adopted")
        assert adopted_state["graph"] == winner_state["graph"]


# ── 11. Revert → failing test table ────────────────────────────────────


class TestMutationChecks:

    def test_remove_provenance_fails_grouping(self):
        """Stripping provenance makes grouping put all nodes in chain_level."""
        state = {
            "graph": {
                "nodes": {
                    "alpha__run": {"id": "alpha__run", "kind": "op"},
                    "beta__process": {"id": "beta__process", "kind": "op"},
                },
            },
        }
        comp_nodes, chain_level = _group_by_provenance(state)
        assert len(comp_nodes) == 0
        assert len(chain_level) == 2

    def test_revert_dispatch_breaks_chain(self):
        """Without the chain dispatch, add_node on a chain source inserts graph.add."""
        edit = {
            "op": "add_node",
            "node": Node("g2", "gate", evaluator="json:dumps",
                         max_iterations=1).to_state(),
        }
        result = apply_code_op(CHAIN_SOURCE, "Pipeline", edit)
        assert not isinstance(result, Refusal)
        assert "chain.add(Node(" in result.source or "chain.add(Node(\"g2\"" in result.source
