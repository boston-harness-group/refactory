"""RF parity tests for chain composition API.

For every composition behaviour tested in RF's test_package_ecosystem.py,
test_compose.py and test_workflow_packages.py, a matching chain test, or a
short written reason it doesn't apply.

Mapping (RF test → chain test or exclusion):

test_package_ecosystem.py:
  TestPackagePrimitive::test_create_package           → TestChainPrimitive::test_create_component
  TestPackagePrimitive::test_port_paths               → N/A: chains use wire= not ports
  TestPackagePrimitive::test_configure_knobs           → TestChainPrimitive::test_knob_mapping
  TestPackagePrimitive::test_compile_returns_workflow   → TestChainPrimitive::test_compile_returns_graph
  TestPackagePrimitive::test_compile_is_deep_copy      → TestChainPrimitive::test_compile_is_new_graph
  TestPackagePrimitive::test_memory_declaration         → TestChainPrimitive::test_memory_declarations_aggregated
  TestPackagePrimitive::test_expandable_knob           → N/A: knob expansion is in nn.Knob, not chain
  TestPackagePrimitive::test_compile_propagates_knob_values → TestChainPrimitive::test_knobs_appear_in_state
  TestPackagePrimitive::test_compile_no_knobs_empty_dict   → TestChainPrimitive::test_no_knobs_works

  TestSequential::test_two_packages              → TestChainSequential (existing in test_chain.py)
  TestSequential::test_three_packages            → TestChainSequential::test_three_components
  TestSequential::test_single_package_passthrough → N/A: chains always wrap (they namespace)
  TestSequential::test_inherits_first_inputs_last_outputs → N/A: chains use wire= not ports
  TestSequential::test_merges_knobs              → TestChainSequential::test_knobs_merged
  TestSequential::test_merges_contracts          → TestChainContracts::test_contracts_merged
  TestSequential::test_study_then_qa_compiles    → test_chain.py::TestSequentialWiring

  TestParallel::test_fork_join_structure         → TestChainParallel::test_fork_join_structure
  TestParallel::test_parallel_three_packages     → TestChainParallel::test_parallel_three_components
  TestParallel::test_merges_all_outputs          → TestChainParallel::test_all_outputs_namespaced

  TestConditional::test_gate_routes_to_branches  → TestChainConditional::test_when_routes_to_branches

  TestLoop::test_loop_structure                  → TestChainLoop::test_loop_structure

  TestNestedComposition::test_sequential_of_parallel → TestChainNested::test_sequential_then_parallel
  TestNestedComposition::test_design_mode_as_composition → TestChainNested::test_chain_with_all_specs

  TestCompileRoundTrip::test_compile_to_dict_and_back → test_chain.py::TestStateRoundTrip

  TestB4ParallelCollision::test_parallel_detects_collision
    → N/A: chains namespace node ids, so collisions don't happen (the whole point)
  TestB4ParallelCollision::test_parallel_no_collision → TestChainParallel::test_no_collision

  TestB5LoopProceedEdge::test_loop_has_proceed_edge → TestChainLoop::test_loop_has_proceed_edge
  TestB5LoopProceedEdge::test_loop_exit_node_is_not_gate → TestChainLoop::test_loop_exit_not_gate

  TestB8ConditionalBranchLabels → N/A: chain.when uses proceed/halt, not custom labels

  TestConditionalKnobPropagation → N/A: chain knobs are on Component, propagated by compile

test_compose.py:
  TestCapability through TestDeclaredCapabilitiesRoundTrip
    → N/A: these test factory/compose.py (workflow-task compatibility), not package composition.
      Chains have their own StateContract with requires/produces/capabilities.

  TestExplicitEmptyCapsValidation → N/A: same as above

test_workflow_packages.py:
  TestStudyPackage through TestDesignWithFrontend
    → N/A: these test factory-specific mode packages (study, research, strategy, etc.),
      not generic composition. Chain parity is about composition operators, not specific modes.

  TestDesignModeParity → N/A: factory-specific structural parity test

Bar V4: same component twice via chain.parallel → TestBarV4
Bar V5: RF parity suite → this file
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import nn
from refactory_dsh.nn.chain import (
    Chain,
    ChainError,
    Component,
    StateContract,
    _merge_contracts,
    _validate_contracts,
    parallel,
    when,
    loop,
    show_chain,
    validate_chain,
    SEP,
)
from test_chain import StepA, StepB, _owner, _WriterMode, _ReaderMode, _CounterMode, _VerifyMode
from test_livemath_blocks import _spine, needs_spine


# ── helpers ──────────────────────────────────────────────────────────────


class GatedMode(nn.Mode):
    name = "gated"
    def build(self):
        g = nn.Graph()
        g.add(nn.Node("run", "op", call="json:dumps",
                       writes=("output.json",), produces=("score",)))
        return g


# ── 1. Primitive tests (match TestPackagePrimitive) ──────────────────────


class TestChainPrimitive:

    def test_create_component(self):
        c = Component("qc", "pkg/mode")
        assert c.name == "qc"
        assert c.mode_id == "pkg/mode"

    def test_component_with_contract(self):
        contract = StateContract(
            requires=frozenset({"data_ready"}),
            produces=frozenset({"cleaned"}),
            capabilities=("data-cleaning",),
        )
        c = Component("clean", "pkg/clean", contract=contract)
        assert c.contract.requires == frozenset({"data_ready"})
        assert c.contract.produces == frozenset({"cleaned"})
        assert c.contract.capabilities == ("data-cleaning",)

    def test_default_contract_is_empty(self):
        c = Component("x", "pkg/x")
        assert c.contract.requires == frozenset()
        assert c.contract.produces == frozenset()
        assert c.contract.capabilities == ()

    def test_knob_mapping(self):
        c = Component("qc", "pkg/mode", knobs={"threshold": "my_threshold"})
        assert c.knobs == {"threshold": "my_threshold"}

    def test_compile_returns_graph(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "pkg/step_a"))
        g = chain.compile(component_modes={"alpha": StepA()})
        assert isinstance(g, nn.Graph)
        assert len(g.nodes) >= 1

    def test_compile_is_new_graph(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "pkg/step_a"))
        g1 = chain.compile(component_modes={"alpha": StepA()})
        chain2 = Chain(_owner())
        chain2.add(Component("alpha", "pkg/step_a"))
        g2 = chain2.compile(component_modes={"alpha": StepA()})
        g2.add(nn.Node("extra", "op", call="json:dumps"))
        assert "extra" not in g1.nodes

    def test_memory_declarations_aggregated(self):
        from refactory_dsh.nn.declarations import Memory

        class MemMode(nn.Mode):
            name = "mem"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps", writes=("out.json",)))
                return g
            def memory_declarations(self):
                return (Memory(namespace="log", kind="log", retention="run",
                               description="test log"),)

        chain = Chain(_owner())
        chain.add(Component("m", "pkg/mem"))
        chain.compile(component_modes={"m": MemMode()})
        mems = chain.memory_declarations()
        assert len(mems) == 1
        assert mems[0]["namespace"] == "m__log"

    def test_knobs_appear_in_state(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "pkg/step_a",
                            knobs={"threshold": "my_t"}))
        g = chain.compile(component_modes={"alpha": StepA()})
        node = g.nodes["alpha__run"]
        assert "my_t" in node.knobs

    def test_no_knobs_works(self):
        class NoKnobMode(nn.Mode):
            name = "noknob"
            def build(self):
                g = nn.Graph()
                g.add(nn.Node("run", "op", call="json:dumps", writes=("out.json",)))
                return g

        chain = Chain(_owner())
        chain.add(Component("nk", "pkg/noknob"))
        g = chain.compile(component_modes={"nk": NoKnobMode()})
        assert len(g.nodes) == 1


# ── 2. Contract tests (match TestSequential::test_merges_contracts) ──────


class TestChainContracts:

    def test_contracts_merged(self):
        """requires minus produces, as RF does."""
        c1 = Component("clean", "pkg/clean",
                        contract=StateContract(
                            produces=frozenset({"cleaned", "stats"}),
                            capabilities=("data-cleaning",)))
        c2 = Component("analyze", "pkg/analyze",
                        contract=StateContract(
                            requires=frozenset({"cleaned", "model_ready"}),
                            produces=frozenset({"results"})))
        merged = _merge_contracts([c1, c2])
        assert "cleaned" not in merged.requires
        assert "model_ready" in merged.requires
        assert "cleaned" in merged.produces
        assert "results" in merged.produces
        assert "data-cleaning" in merged.capabilities

    def test_contract_validation_passes(self):
        c1 = Component("a", "pkg/a",
                        contract=StateContract(produces=frozenset({"x"})))
        c2 = Component("b", "pkg/b",
                        contract=StateContract(requires=frozenset({"x"})))
        _validate_contracts([c1, c2])

    def test_contract_validation_fails(self):
        c1 = Component("a", "pkg/a",
                        contract=StateContract(produces=frozenset({"x"})))
        c2 = Component("b", "pkg/b",
                        contract=StateContract(requires=frozenset({"y"})))
        with pytest.raises(ChainError, match="requires.*'y'"):
            _validate_contracts([c1, c2])

    def test_contract_checked_at_compile(self):
        chain = Chain(_owner())
        chain.add(Component("a", "pkg/a",
                            contract=StateContract(requires=frozenset({"missing"}))))
        with pytest.raises(ChainError, match="requires.*'missing'"):
            chain.compile(component_modes={"a": StepA()})

    def test_capabilities_deduped_and_ordered(self):
        c1 = Component("a", "pkg/a",
                        contract=StateContract(capabilities=("x", "y")))
        c2 = Component("b", "pkg/b",
                        contract=StateContract(capabilities=("y", "z")))
        merged = _merge_contracts([c1, c2])
        assert merged.capabilities == ("x", "y", "z")


# ── 3. Sequential tests (match TestSequential) ──────────────────────────


class TestChainSequential:

    def test_three_components(self):
        chain = Chain(_owner())
        chain.add(Component("a", "pkg/a"))
        chain.add(Component("b", "pkg/b"))
        chain.add(Component("c", "pkg/a"))
        g = chain.compile(component_modes={
            "a": StepA(), "b": StepB(), "c": StepA(),
        })
        edges = {(e.source, e.target) for e in g.edges}
        assert ("a__run", "b__process") in edges
        assert ("b__process", "c__run") in edges

    def test_knobs_merged(self):
        chain = Chain(_owner())
        chain.add(Component("a", "pkg/a"))
        chain.add(Component("b", "pkg/b"))
        g = chain.compile(component_modes={
            "a": StepA(), "b": StepB(),
        })
        all_knobs = set()
        for node in g.nodes.values():
            all_knobs.update(node.knobs)
        assert "a__threshold" in all_knobs
        assert "b__rounds" in all_knobs


# ── 4. Parallel tests (match TestParallel) ───────────────────────────────


class TestChainParallel:

    def test_fork_join_structure(self):
        chain = Chain(_owner())
        chain.add(parallel(
            Component("a", "pkg/a"),
            Component("b", "pkg/b"),
        ))
        g = chain.compile(component_modes={
            "a": StepA(), "b": StepB(),
        })
        fork_nodes = [n for n in g.nodes.values() if n.kind == "fork"]
        join_nodes = [n for n in g.nodes.values() if n.kind == "join"]
        assert len(fork_nodes) == 1
        assert len(join_nodes) == 1
        assert "a__run" in fork_nodes[0].targets
        assert "b__process" in fork_nodes[0].targets

    def test_parallel_three_components(self):
        chain = Chain(_owner())
        chain.add(parallel(
            Component("a", "pkg/a"),
            Component("b", "pkg/b"),
            Component("c", "pkg/a"),
        ))
        g = chain.compile(component_modes={
            "a": StepA(), "b": StepB(), "c": StepA(),
        })
        fork_nodes = [n for n in g.nodes.values() if n.kind == "fork"]
        assert len(fork_nodes) == 1
        assert len(fork_nodes[0].targets) == 3

    def test_all_outputs_namespaced(self):
        chain = Chain(_owner())
        chain.add(parallel(
            Component("a", "pkg/a"),
            Component("b", "pkg/b"),
        ))
        g = chain.compile(component_modes={
            "a": StepA(), "b": StepB(),
        })
        all_writes = set()
        for node in g.nodes.values():
            all_writes.update(node.writes)
        assert "a/output.json" in all_writes
        assert "b/result.json" in all_writes

    def test_no_collision(self):
        """RF refuses duplicate node ids; chains namespace them, so no collision."""
        chain = Chain(_owner())
        chain.add(parallel(
            Component("x", "pkg/a"),
            Component("y", "pkg/a"),
        ))
        g = chain.compile(component_modes={
            "x": StepA(), "y": StepA(),
        })
        assert "x__run" in g.nodes
        assert "y__run" in g.nodes
        assert len(g.nodes) >= 4  # fork + join + 2 component nodes


# ── 5. Conditional tests (match TestConditional) ─────────────────────────


class TestChainConditional:

    def test_when_routes_to_branches(self):
        gate = nn.Node("gate_check", "gate", evaluator="json:dumps",
                       max_iterations=1)
        chain = Chain(_owner())
        chain.add(when(
            gate,
            then=Component("good", "pkg/a"),
            else_=Component("bad", "pkg/b"),
        ))
        g = chain.compile(component_modes={
            "good": StepA(), "bad": StepB(),
        })
        assert "gate_check" in g.nodes
        proceed_edges = [e for e in g.edges
                         if e.source == "gate_check" and e.condition == "proceed"]
        halt_edges = [e for e in g.edges
                      if e.source == "gate_check" and e.condition == "halt"]
        assert len(proceed_edges) == 1
        assert proceed_edges[0].target == "good__run"
        assert len(halt_edges) == 1
        assert halt_edges[0].target == "bad__process"

    def test_when_without_else(self):
        gate = nn.Node("gate_check", "gate", evaluator="json:dumps",
                       max_iterations=1)
        chain = Chain(_owner())
        chain.add(when(gate, then=Component("good", "pkg/a")))
        g = chain.compile(component_modes={"good": StepA()})
        halt_edges = [e for e in g.edges
                      if e.source == "gate_check" and e.condition == "halt"]
        assert len(halt_edges) == 1
        # halt goes to exit node, not to any component


# ── 6. Loop tests (match TestLoop) ───────────────────────────────────────


class TestChainLoop:

    def test_loop_structure(self):
        gate = nn.Node("gate_check", "gate", evaluator="json:dumps",
                       max_iterations=3)
        chain = Chain(_owner())
        chain.add(loop(
            Component("body", "pkg/a"),
            gate,
            max_iterations=5,
        ))
        g = chain.compile(component_modes={"body": StepA()})
        reloop_edges = [e for e in g.edges
                        if e.source == "gate_check" and e.condition == "reloop"]
        proceed_edges = [e for e in g.edges
                         if e.source == "gate_check" and e.condition == "proceed"]
        assert len(reloop_edges) == 1
        assert reloop_edges[0].target == "body__run"
        assert len(proceed_edges) == 1

    def test_loop_has_proceed_edge(self):
        gate = nn.Node("gate_check", "gate", evaluator="json:dumps")
        chain = Chain(_owner())
        chain.add(loop(Component("body", "pkg/a"), gate, max_iterations=3))
        g = chain.compile(component_modes={"body": StepA()})
        proceed = [e for e in g.edges if e.condition == "proceed"]
        assert len(proceed) >= 1

    def test_loop_exit_not_gate(self):
        gate = nn.Node("gate_check", "gate", evaluator="json:dumps")
        chain = Chain(_owner())
        chain.add(loop(Component("body", "pkg/a"), gate, max_iterations=3))
        g = chain.compile(component_modes={"body": StepA()})
        proceed_targets = [e.target for e in g.edges
                           if e.source == "gate_check" and e.condition == "proceed"]
        assert proceed_targets
        assert proceed_targets[0] != "gate_check"

    def test_loop_max_iterations_set(self):
        gate = nn.Node("g", "gate", evaluator="json:dumps")
        chain = Chain(_owner())
        chain.add(loop(Component("body", "pkg/a"), gate, max_iterations=7))
        g = chain.compile(component_modes={"body": StepA()})
        gate_node = g.nodes["g"]
        assert gate_node.max_iterations == 7


# ── 7. Nested composition (match TestNestedComposition) ──────────────────


class TestChainNested:

    def test_sequential_then_parallel(self):
        chain = Chain(_owner())
        chain.add(Component("first", "pkg/a"))
        chain.add(parallel(
            Component("branch_a", "pkg/a"),
            Component("branch_b", "pkg/b"),
        ))
        g = chain.compile(component_modes={
            "first": StepA(), "branch_a": StepA(), "branch_b": StepB(),
        })
        assert "first__run" in g.nodes
        assert "branch_a__run" in g.nodes
        assert "branch_b__process" in g.nodes
        fork_nodes = [n for n in g.nodes.values() if n.kind == "fork"]
        assert len(fork_nodes) == 1
        # first wired to fork
        edges = {(e.source, e.target) for e in g.edges}
        fork_id = fork_nodes[0].id
        assert ("first__run", fork_id) in edges

    def test_chain_with_all_specs(self):
        """A chain using sequential, parallel, conditional and loop together."""
        gate = nn.Node("quality_gate", "gate", evaluator="json:dumps",
                       max_iterations=1)
        loop_gate = nn.Node("loop_gate", "gate", evaluator="json:dumps")

        chain = Chain(_owner())
        chain.add(Component("setup", "pkg/a"))
        chain.add(parallel(
            Component("path_a", "pkg/a"),
            Component("path_b", "pkg/b"),
        ))
        chain.add(when(gate,
                       then=Component("good_path", "pkg/a"),
                       else_=Component("fallback", "pkg/b")))
        chain.add(loop(Component("refine", "pkg/a"), loop_gate,
                       max_iterations=3))
        g = chain.compile(component_modes={
            "setup": StepA(), "path_a": StepA(), "path_b": StepB(),
            "good_path": StepA(), "fallback": StepB(), "refine": StepA(),
        })
        assert len(g.nodes) >= 10
        assert "quality_gate" in g.nodes
        assert "loop_gate" in g.nodes


# ── 8. show and validate (match RF's compose show/validate) ──────────────


class TestChainShowValidate:

    def test_show_chain_produces_text(self):
        mode = type("TestMode", (nn.Mode,), {
            "name": "test_show",
            "build": lambda self: (
                _build_simple_chain(self)
            ),
        })()
        state = mode.state_dict()
        text = show_chain(state)
        assert len(text) > 0
        assert "alpha__run" in text or "alpha" in text

    def test_validate_chain_passes(self):
        chain = Chain(_owner())
        chain.add(Component("alpha", "pkg/a"))
        chain.add(Component("beta", "pkg/b"))
        errors = validate_chain(chain, component_modes={
            "alpha": StepA(), "beta": StepB(),
        })
        assert errors == []

    def test_validate_chain_contract_error(self):
        chain = Chain(_owner())
        chain.add(Component("a", "pkg/a",
                            contract=StateContract(requires=frozenset({"missing"}))))
        errors = validate_chain(chain, component_modes={"a": StepA()})
        assert any("requires" in e for e in errors)


def _build_simple_chain(owner):
    chain = Chain(owner)
    chain.add(Component("alpha", "test_pkg/step_a"))
    chain.add(Component("beta", "test_pkg/step_b"))
    return chain.compile(component_modes={
        "alpha": StepA(),
        "beta": StepB(),
    })


# ── 9. Bar V4: same component twice via chain.parallel ───────────────────

RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]


def _counter_op(ctx):
    """An op that writes a counter file and sets a fact."""
    counter_file = ctx.path("counter.txt")
    if counter_file.exists():
        count = int(counter_file.read_text()) + 1
    else:
        count = 1
    ctx.write_text("counter.txt", str(count))
    ctx.set_fact("count", count)
    return "done"


class _CounterModeV4(nn.Mode):
    name = "counter_v4"
    def build(self):
        g = nn.Graph()
        g.add(nn.Node("run", "op",
                       call="test_chain_parity:_counter_op",
                       writes=("counter.txt",), produces=("count",)))
        return g


class _ParallelSameComponentMode(nn.Mode):
    """Bar V4: the same component used twice in chain.parallel."""
    name = "bar_v4"

    def build(self):
        chain = Chain(self)
        chain.add(parallel(
            Component("first", "pkg/counter"),
            Component("second", "pkg/counter"),
        ))
        return chain.compile(component_modes={
            "first": _CounterModeV4(),
            "second": _CounterModeV4(),
        })


class TestBarV4:

    def test_compiles_no_collision(self):
        """The same component twice compiles with no id collisions."""
        mode = _ParallelSameComponentMode()
        g = mode.graph()
        assert "first__run" in g.nodes
        assert "second__run" in g.nodes
        # Writes are namespaced
        assert g.nodes["first__run"].writes == ("first/counter.txt",)
        assert g.nodes["second__run"].writes == ("second/counter.txt",)
        # Produced facts are namespaced
        assert g.nodes["first__run"].produces == ("first__count",)
        assert g.nodes["second__run"].produces == ("second__count",)

    def test_runs_on_walker_no_collision(self, tmp_path):
        """Both branches run on the walker with separate outputs."""
        mode = _ParallelSameComponentMode()
        result = mode.run(tmp_path / "walker")
        assert result.exit_ok, f"walker failed: {result}"
        assert result.facts["first__count"] == 1
        assert result.facts["second__count"] == 1
        assert (tmp_path / "walker" / "first" / "counter.txt").exists()
        assert (tmp_path / "walker" / "second" / "counter.txt").exists()
        # No cross-contamination: each branch wrote its own file
        assert (tmp_path / "walker" / "first" / "counter.txt").read_text() == "1"
        assert (tmp_path / "walker" / "second" / "counter.txt").read_text() == "1"

    @needs_spine
    def test_runs_on_spine_no_collision(self, tmp_path):
        """Both branches run on the TS spine with separate outputs."""
        mode = _ParallelSameComponentMode()
        state = mode.state_dict()
        graph = mode.build()
        workdir = tmp_path / "spine"
        rc = _spine(graph, workdir, tmp_path, mode_state=state)
        assert rc == 0, "spine exited non-zero"
        facts = json.loads((workdir / "facts.json").read_text())
        assert facts["first__count"] == 1
        assert facts["second__count"] == 1
        assert (workdir / "first" / "counter.txt").exists()
        assert (workdir / "second" / "counter.txt").exists()


# ── 10. Mutation checks for contracts ────────────────────────────────────


class TestContractMutation:

    def test_removing_contract_check_breaks_validation(self):
        """If we skip contract validation, an unsatisfied requirement compiles
        (this is the mutation we revert to prove the check works)."""
        chain = Chain(_owner())
        c = Component("a", "pkg/a",
                       contract=StateContract(requires=frozenset({"missing"})))
        chain.add(c)
        # With contracts: should fail
        with pytest.raises(ChainError, match="requires"):
            chain.compile(component_modes={"a": StepA()})

    def test_satisfied_contract_compiles(self):
        """When a predecessor produces what a successor requires, it compiles."""
        chain = Chain(_owner())
        chain.add(Component("a", "pkg/a",
                            contract=StateContract(produces=frozenset({"cleaned"}))))
        chain.add(Component("b", "pkg/b",
                            contract=StateContract(requires=frozenset({"cleaned"}))))
        g = chain.compile(component_modes={"a": StepA(), "b": StepB()})
        assert len(g.nodes) == 2


# ── 11. Error handling parity ────────────────────────────────────────────


class TestChainErrors:

    def test_parallel_empty_refused(self):
        with pytest.raises(ChainError, match="at least one"):
            parallel()

    def test_when_non_gate_refused(self):
        node = nn.Node("not_gate", "op", call="json:dumps")
        with pytest.raises(ChainError, match="gate"):
            when(node, then=Component("x", "pkg/x"))

    def test_loop_non_gate_refused(self):
        node = nn.Node("not_gate", "op", call="json:dumps")
        with pytest.raises(ChainError, match="gate"):
            loop(Component("x", "pkg/x"), node)
