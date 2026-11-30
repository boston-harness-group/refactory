"""The build loop (`build_loop.wire_build_loop`) is the one place design's loop is built.

Design mode's graph is its front plus exactly what `wire_build_loop` adds, and the
loop's seams (the builder's prompt, the report's op, the delivery nodes, the acceptance
kind and the knob-following limits) change what they name and nothing else.
"""
from __future__ import annotations

import pytest

from refactory_dsh import build_loop, design
from refactory_dsh.design import DesignMode
from refactory_dsh.nn import Graph, Node

#: The nodes of the build loop, emit through done, as design mode has them.
LOOP_NODES = {
    "emit", "materialise", "prepare_check", "early_asks_check", "check", "gate_check",
    "verifier", "fork_qa", "health_checker", "code_reviewer", "qa_director",
    "qa_director_rerun", "join_qa", "rerun_probes", "synthesize_qa", "qa_judge", "gate_qa",
    "audit_corrections", "overwatch", "gate_overwatch", "report", "pick_corrections",
    "apply_corrections", "deliver", "delivery_gate", "done",
}


def _design_loop(mode: DesignMode, **overrides) -> Graph:
    """The loop alone, wired as `DesignMode.build` wires it."""
    deliver, delivery_gate = design.design_delivery_nodes()
    args = dict(
        emit_prompt=design.DESIGN_EMIT_PROMPT, report=f"{design.OPS}:report_judged",
        deliver=deliver, delivery_gate=delivery_gate, acceptance="tests",
        defaults={name: knob.default for name, knob in mode.declare().items()},
        values=mode.values(),
    )
    args.update(overrides)
    graph = Graph()
    build_loop.wire_build_loop(graph, **args)
    return graph


def _edges(graph: Graph) -> set[tuple[str, str, str]]:
    return {edge.key() for edge in graph.edges}


def test_design_graph_is_its_front_plus_the_shared_loop():
    mode = DesignMode()
    full = mode.build()
    loop = _design_loop(mode)

    assert set(loop.nodes) == LOOP_NODES
    # Every loop node in design's graph is the one the helper made, field for field.
    for name in LOOP_NODES:
        assert full.nodes[name].to_state() == loop.nodes[name].to_state(), name
    # The loop's edges are all in design's graph; the front touches the loop only at
    # its entry, from the approval gate, and the loop never leaves itself.
    assert _edges(loop) <= _edges(full)
    crossing = {e for e in _edges(full) - _edges(loop)
                if e[0] in LOOP_NODES or e[1] in LOOP_NODES}
    assert crossing == {("gate_strategy", build_loop.ENTRY, "proceed")}
    # The front keeps design's own steps.
    front = set(full.nodes) - LOOP_NODES
    assert {"prepare", "research_director", "design_doc", "gate_strategy"} <= front


def test_design_adds_no_loop_node_itself(monkeypatch):
    """Without `wire_build_loop`, design's graph has none of the loop: it is built there."""
    calls = []

    def stub(graph, **kwargs):
        calls.append(kwargs)
        graph.add(Node(build_loop.ENTRY, "op", call="refactory_dsh.design_ops:noop"))

    monkeypatch.setattr(design, "wire_build_loop", stub)
    mode = DesignMode()  # a mode builds its graph once on construction
    calls.clear()
    graph = mode.build()
    assert len(calls) == 1
    assert set(graph.nodes) & LOOP_NODES == {build_loop.ENTRY}
    seams = calls[0]
    assert seams["emit_prompt"] == design.DESIGN_EMIT_PROMPT
    assert seams["report"] == "refactory_dsh.design_ops:report_judged"
    assert seams["acceptance"] == "tests"
    assert (seams["deliver"].call, seams["delivery_gate"].evaluator) == (
        "refactory_dsh.delivery:deliver_design",
        "refactory_dsh.delivery:evaluate_delivery_conflicts")


def test_seams_change_what_they_name():
    mode = DesignMode()
    install = Node("install", "op", call="pkg.ops:install_package")
    install_gate = Node("install_gate", "gate", evaluator="pkg.ops:gate_install")
    defaults = {name: knob.default for name, knob in mode.declare().items()}
    graph = _design_loop(
        mode, emit_prompt="Build {{name}}.", report="pkg.ops:report_package",
        deliver=install, delivery_gate=install_gate,
        defaults={**defaults, "check_attempts": 1, "check_attempt_cap": 0},
        values={**mode.values(), "builder_timeout_s": 600},
    )
    base = _design_loop(mode)

    assert graph.nodes["emit"].prompt_template == "Build {{name}}."
    assert graph.nodes["report"].call == "pkg.ops:report_package"
    assert graph.nodes["emit"].timeout_s == 600 != base.nodes["emit"].timeout_s
    assert (graph.nodes["prepare_check"].max_iterations
            == build_loop.prepare_check_iterations({**defaults, "check_attempts": 1,
                                                    "check_attempt_cap": 0})
            < base.nodes["prepare_check"].max_iterations)
    assert "deliver" not in graph.nodes and "delivery_gate" not in graph.nodes
    assert {("report", "install", ""), ("install", "install_gate", ""),
            ("install_gate", build_loop.ENTRY, "reloop"),
            ("install_gate", "done", "proceed")} <= _edges(graph)
    # Everything else is the same loop.
    rest = LOOP_NODES - {"emit", "report", "prepare_check", "deliver", "delivery_gate"}
    for name in rest:
        assert graph.nodes[name].to_state() == base.nodes[name].to_state(), name
    renamed = {"deliver": "install", "delivery_gate": "install_gate"}
    assert _edges(graph) == {tuple(renamed.get(part, part) for part in edge)
                             for edge in _edges(base)}


def test_unknown_acceptance_is_refused():
    with pytest.raises(ValueError, match="unknown acceptance check 'cobol'"):
        _design_loop(DesignMode(), acceptance="cobol")


def test_a_package_loop_reads_the_smokes_knobs_and_declares_its_receipts():
    """The package check runs the smoke beside the reviews, so the nodes that may run it
    read the smoke's knobs and may write its receipts; a design loop's nodes do not."""
    graph = _design_loop(DesignMode(), acceptance="package")
    base = _design_loop(DesignMode())
    for name in ("check", "gate_check", "prepare_check"):
        assert set(build_loop.PACKAGE_CHECK_KNOBS) <= set(graph.nodes[name].knobs), name
        assert set(build_loop.PACKAGE_CHECK_WRITES) <= set(graph.nodes[name].writes), name
        assert not set(build_loop.PACKAGE_CHECK_KNOBS) & set(base.nodes[name].knobs), name
    assert "package_view" in graph.nodes["prepare_check"].produces
    assert "package_view" not in base.nodes["prepare_check"].produces


def test_the_review_and_report_seams():
    """A front with no code map or pitfalls step, its own reviewer rules and its own
    report file: each seam changes what it names, and design's defaults are design's."""
    mode = DesignMode()
    graph = _design_loop(
        mode, emit_reads=("brief.json", "design.md"), pitfalls=False,
        review_notes={"qa_director": "\nRUN IT TWICE\n", "health_checker": "\nVIEW\n"},
        report_writes=("create.json",), report_produces=("created",))
    base = _design_loop(mode)
    assert graph.nodes["emit"].reads == ("brief.json", "design.md")
    assert base.nodes["emit"].reads == build_loop.DESIGN_EMIT_READS
    assert "pitfalls.json" not in graph.nodes["code_reviewer"].reads
    assert "{{pitfalls}}" not in graph.nodes["code_reviewer"].prompt_template
    assert "pitfalls.json" in base.nodes["code_reviewer"].reads
    # After the loop's own text (`wire_reviews` adds its evidence rules after both).
    assert "Changed functions:\n{{changed_functions}}\n\n\nRUN IT TWICE\n" in (
        graph.nodes["qa_director"].prompt_template)
    assert "\nVIEW\n" in graph.nodes["health_checker"].prompt_template
    assert "RUN IT TWICE" not in base.nodes["qa_director"].prompt_template
    assert (graph.nodes["code_reviewer"].prompt_template.split("Artifact directory", 1)[1]
            == base.nodes["code_reviewer"].prompt_template.split("Artifact directory", 1)[1])
    assert (graph.nodes["report"].writes, graph.nodes["report"].produces) == (
        ("create.json",), ("created",))
    with pytest.raises(ValueError, match="not reviewers"):
        _design_loop(mode, review_notes={"overwatch": "x"})


def test_design_declares_the_loop_knobs():
    declared = DesignMode.declare()
    for name, knob in build_loop.build_loop_knobs().items():
        assert declared[name] == knob, name
