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
    "emit", "materialise", "prepare_check", "check", "gate_check",
    "fork_qa", "code_reviewer", "qa_director",
    "join_qa",
    "synthesize_qa", "audit_corrections",
    "overwatch", "read_overwatch", "gate_judges",
    "report", "pick_corrections",
    "apply_corrections", "show_corrections", "deliver", "delivery_gate", "done",}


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
    assert {"prepare", "research_director", "design", "gate_strategy"} <= front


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

    # The mode's prompt, behind the fix prompt a pending fix takes instead (C51).
    from refactory_dsh import fix_tier
    assert graph.nodes["emit"].prompt_template == fix_tier.emit_template("Build {{name}}.")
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
        review_notes={"qa_director": "\nRUN IT TWICE\n"},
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
    assert "RUN IT TWICE" not in base.nodes["qa_director"].prompt_template
    # The full review (behind a narrow round's prompt, C51) differs only by the pitfalls.
    def full(node):
        template = node.prompt_template
        return template[template.index("{% endif %}{% else %}"):].split("Artifact directory", 1)[1]
    assert full(graph.nodes["code_reviewer"]) == full(base.nodes["code_reviewer"])
    assert (graph.nodes["report"].writes, graph.nodes["report"].produces) == (
        ("create.json",), ("created",))
    with pytest.raises(ValueError, match="not reviewers"):
        _design_loop(mode, review_notes={"overwatch": "x"})


def test_design_declares_the_loop_knobs():
    declared = DesignMode.declare()
    for name, knob in build_loop.build_loop_knobs().items():
        assert declared[name] == knob, name


# ── each rule once, where its reader sees it ────────────────────────────────

def _graphs() -> dict[str, Graph]:
    from refactory_dsh.create import CreateMode
    from refactory_dsh.edit import EditMode

    return {key: cls().build() for key, cls in (
        ("design", DesignMode), ("create", CreateMode), ("edit", EditMode))}


FULL = ("design", "create", "edit")
BLOCKING_LINE = "Reviews must mark observed noncompliance as BLOCKING"


def test_who_may_change_the_asks_is_said_once_to_each_reviewer_and_judge():
    """The baseline says a README or reviewer note cannot waive an ask; the review contexts
    said it again. Each reviewer and judge reads it once."""
    graphs = _graphs()
    for key in FULL:
        for node in ("code_reviewer", "qa_director", "overwatch"):
            prompt = graphs[key].nodes[node].prompt_template
            assert prompt.count("cannot waive") == 1, (key, node)


def test_only_reviewers_are_told_to_mark_noncompliance_blocking():
    graphs = _graphs()
    for key, graph in graphs.items():
        assert BLOCKING_LINE not in graph.nodes["emit"].prompt_template, key
    for node in ("synthesize_strategy", "design"):
        assert BLOCKING_LINE not in graphs["design"].nodes[node].prompt_template, node
    for key in FULL:
        for node in ("code_reviewer", "qa_director"):
            prompt = graphs[key].nodes[node].prompt_template
            assert prompt.count(BLOCKING_LINE) == 1, (key, node)


def test_a_finding_about_the_design_has_one_rule_for_where_it_goes():
    """The code reviewer was told both to report a run document's problem with its path and
    to report a false design.md claim against the code, the latter because of a scope filter
    no graph runs any more. One rule now, the same for each reviewer."""
    graphs = _graphs()
    for key in FULL:
        for node_id, node in graphs[key].nodes.items():
            assert "scope_filter_findings" not in (node.prompt_template or ""), (key, node_id)
        for node in ("code_reviewer", "qa_director"):
            prompt = graphs[key].nodes[node].prompt_template
            assert prompt.count(build_loop.FINDING_PATH_RULE) == 1, (key, node)
            assert "not against design.md" not in prompt, (key, node)


def test_a_builder_is_told_one_thing_about_subagents_per_mode():
    """A full mode's builder may use subagents for short read-only analysis."""
    graphs = _graphs()
    for key in FULL:
        prompt = graphs[key].nodes["emit"].prompt_template
        assert prompt.count("subagent") == 1 and "use subagents only for short, read-only" in prompt, key


def test_package_check_writes_covers_every_receipt_the_check_can_write():
    """Every file the package check and its helpers write through ctx must be in
    PACKAGE_CHECK_WRITES.  A missing entry causes an ExecutionError at runtime:
    'the node wrote a file that wasn't declared in its writes'."""
    from refactory_dsh import adversarial, claim_check, hygiene, input_guard
    from refactory_dsh import package_check, platform_cases, success_author
    from refactory_dsh import input_probe

    declared = set(build_loop.PACKAGE_CHECK_WRITES)
    # Every stage's receipt (package_check._RECEIPTS) must be declared.
    for stage, name in package_check._RECEIPTS.items():
        assert name in declared, f"stage {stage!r} receipt {name!r} not in PACKAGE_CHECK_WRITES"
    # The reused self-check's receipts must also be declared.
    for name in package_check.REUSED_RECEIPTS:
        assert name in declared, f"reused receipt {name!r} not in PACKAGE_CHECK_WRITES"
    # Other ctx writes: the receipt constants from each helper module.
    assert adversarial.RECEIPT in declared
    assert adversarial.LOCKS in declared
    assert claim_check.RECEIPT in declared
    assert hygiene.ADVICE in declared
    assert input_guard.DAMAGE_FILE in declared
    assert platform_cases.RECEIPT in declared
    assert success_author.RECEIPT in declared
    assert input_probe.RECEIPT in declared
    # The directory the success author retires cases into.
    assert success_author.RETIRED + "/" in declared
    # The archive list (create_ops.archive_receipts) must be a subset.
    from refactory_dsh import create_ops
    import inspect
    source = inspect.getsource(create_ops.archive_receipts)
    for name in package_check._RECEIPTS.values():
        assert name in source, f"archive_receipts does not list {name!r}"


def test_no_one_is_asked_for_a_net_test_count_nothing_reads():
    """Builders write no pull request, and nothing carries a builder's completion message
    into the report, so no builder is asked to state a net test count and no reviewer holds
    its absence against the change."""
    assert "net test count" not in build_loop.TEST_RULES
    assert "retire tests the change supersedes" in build_loop.TEST_RULES
    assert "net test count" not in build_loop.TEST_REVIEW_RULES
    graphs = _graphs()
    assert build_loop.TEST_RULES in graphs["design"].nodes["emit"].prompt_template


def test_a_package_code_reviewer_reviews_the_package_not_the_library():
    """A create run's code reviewer made up to 14 partial reads of refactory_dsh's source
    (1.4-4.9 min a run) and found nothing blocking there. A package's reviewer is told the
    library is given and to read `api.md`, which it now declares; design's, whose target
    may be refactory itself, is not."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.edit import EditMode

    for mode in (CreateMode, EditMode):
        node = mode().build().nodes["code_reviewer"]
        assert build_loop.PLATFORM_LIBRARY_RULE in node.prompt_template, mode
        assert "refactory_dsh) is given and not under review" in node.prompt_template
        assert "`api.md` in the run directory" in node.prompt_template
        # Unread internals must not pass unseen: an undocumented name is a finding.
        assert ("A call to a refactory_dsh name that api.md does not document is a "
                "finding.") in node.prompt_template
        assert "api.md" in node.reads, mode
    designed = DesignMode().build().nodes["code_reviewer"]
    assert "not under review" not in designed.prompt_template
    assert "api.md" not in designed.reads


@pytest.mark.parametrize("mode", ["create", "design"])
def test_review_nodes_are_told_to_use_no_todo_tool(mode):
    """Each review node spent 4-7 calls on to-do and goal tools (0.6-1.0 min a run) that
    fed nothing. A node's completion has no goal tools at all (`patches/agent-node.yml`),
    so the rule names only the to-do tool. It ends each one's whole prompt, outside the
    narrow and delta rounds' conditionals, so that every round carries it; no other agent
    gets it."""
    from refactory_dsh.create import CreateMode

    graph = (CreateMode if mode == "create" else DesignMode)().build()
    rule = build_loop.REVIEW_TOOLS_RULE
    assert "todo_write" in rule and "Use no to-do" in rule and "goal" not in rule
    for name in ("code_reviewer", "qa_director", "overwatch"):
        template = graph.nodes[name].prompt_template
        assert template.endswith(rule) and template.count(rule) == 1, name
        assert "{% endif %}" not in template[-len(rule):], name
    others = [node.id for node in graph.nodes.values()
              if node.id not in ("code_reviewer", "qa_director", "overwatch")
              and rule in (getattr(node, "prompt_template", "") or "")]
    assert others == []
