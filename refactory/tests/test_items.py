"""The item loader and the per-item commands DSH drives a data node through.

Issue #59: a data node iterates on both runtimes, and the item loader is one
implementation. These tests pin the loader against the three source formats, the
bounds, the unbound source, and — the point of the issue — that driving the
commands by hand produces the facts the walking executor produces for the same
graph.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import ANY

import pytest
from tests_support import untimed

from refactory_dsh import items, lowering, nn
from refactory_dsh import task as task_module
from refactory_dsh.nn.executor import CURRENT_ITEM, execute, load_items


def _probe_task():
    """A Task named, set up and judged without looking at the pass."""
    from refactory_dsh import task as task_module

    class Counting(task_module.Task):
        name = "counting"

        def instances(self):
            return [
                task_module.TaskInstance(id="alpha", metadata={"split": "train"}),
                task_module.TaskInstance(id="beta", metadata={"split": "test"}),
            ]

        def setup(self, instance, workspace):
            (workspace / f"setup-{instance.id}").write_text("prepared")

        def verify(self, instance, workspace):
            return task_module.VerifyResult(
                passed=True, score=1.0 if instance.id == "alpha" else 0.5
            )

    task_module.register_task("counting", Counting)
    return Counting


def _data_graph(**fields) -> nn.Graph:
    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        writes=(CURRENT_ITEM,), produces=("item_scores",), **fields,
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:record_item",
        reads=(CURRENT_ITEM,), writes=("seen.json",), produces=("seen",),
    ))
    graph.add(nn.Node(
        "report", "op", call="loop_ops:write_best",
        writes=("best.json",), produces=("best",),
    ))
    graph.connect("data", "report")
    return graph


def _drive(node: nn.Node, workdir: Path, index: int) -> None:
    """One item as DSH drives it: begin, the body op through the runner in the item's
    pass (`run.run_node`, which keeps its visit for the record), end."""
    from unittest import mock

    import refactory_dsh.run

    begun = items.command_begin(node, workdir, index)
    if "pass_dir" in begun:
        with mock.patch.object(refactory_dsh.run, "install_workspace_packages", lambda: None):
            refactory_dsh.run.run_node("loop_ops:record_item", workdir=Path(begun["pass_dir"]),
                                       node_id="work")
    items.command_end(node, workdir, index)


def _declared(graph: nn.Graph, workdir: Path) -> nn.Node:
    """Write the run's declarations and hand back the data node they describe."""
    lowering.write_declarations({"graph": graph.to_state()}, workdir)
    return items.data_node(workdir, "data")


# ── the loader: one implementation, both runtimes ──────────────────────


def test_the_loader_reads_jsonl_csv_and_directory(tmp_path):
    """The three source formats, read the one way both runtimes read them."""
    jsonl = tmp_path / "items.jsonl"
    jsonl.write_text('{"id": "first", "value": 1}\n\n{"value": 2}\n')
    rows = tmp_path / "items.csv"
    rows.write_text("id,value\nfirst,1\nsecond,2\n")
    directory = tmp_path / "projects"
    (directory / "one").mkdir(parents=True)
    (directory / "two").mkdir()
    (directory / "loose.txt").write_text("not a project")

    def node(**fields) -> nn.Node:
        return nn.Node("data", "data", subgraph_entry="w", subgraph_exit="w", **fields)

    assert load_items(node(source_path="items.jsonl", source_format="jsonl"), tmp_path) == [
        {"id": "first", "value": 1},
        # The id falls back to the line's position, so a blank line still counts.
        {"id": "2", "value": 2},
    ]
    assert load_items(node(source_path="items.csv", source_format="csv"), tmp_path) == [
        {"id": "first", "value": "1"},
        {"id": "second", "value": "2"},
    ]
    assert load_items(node(source_path="projects", source_format="directory"), tmp_path) == [
        {"id": "one", "path": str(directory / "one")},
        {"id": "two", "path": str(directory / "two")},
    ]


def test_the_loader_bounds_the_selection_and_refuses_an_unbound_source(tmp_path):
    """`limit` truncates; a source that was never bound is refused by name."""
    node = nn.Node(
        "data", "data", subgraph_entry="w", subgraph_exit="w",
        source_path="items.jsonl", source_format="jsonl", limit=1,
    )
    (tmp_path / "items.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')
    assert load_items(node, tmp_path) == [{"id": "a"}]

    unbound = nn.Node(
        "data", "data", subgraph_entry="w", subgraph_exit="w",
        source_path="absent.jsonl", source_format="jsonl",
    )
    with pytest.raises(nn.ExecutionError) as caught:
        load_items(unbound, tmp_path)
    assert "absent.jsonl" in str(caught.value)
    assert "bind the source" in str(caught.value)


def test_an_empty_selection_is_a_fact_and_iterates_nothing(tmp_path):
    """Zero items is a count, not a crash: the commands still answer."""
    node = _declared(_data_graph(inline_items=()), tmp_path)
    assert items.command_list(node, tmp_path) == {"count": 0, "ids": []}


# ── the three commands ────────────────────────────────────────────────


def test_begin_materialises_the_item_and_runs_the_task_setup(tmp_path):
    """The pass reads the item from disk, and the Task prepares first."""
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)

    assert items.command_list(node, tmp_path) == {"count": 2, "ids": ["alpha", "beta"]}
    result = items.command_begin(node, tmp_path, 1)
    assert result["id"] == "beta"
    assert result["split"] == "test"
    assert "pass_dir" in result
    assert json.loads((tmp_path / CURRENT_ITEM).read_text())["id"] == "beta"
    # Task.setup now runs in the pass directory.
    from pathlib import Path
    pass_dir = Path(result["pass_dir"])
    assert (pass_dir / "setup-beta").exists()


def test_end_folds_the_task_verdict_into_the_run_facts(tmp_path):
    """One verdict per pass, under the fact the walking executor writes."""
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)

    record = items.command_end(node, tmp_path, 0)
    assert record["id"] == "alpha"
    assert record["passed"] is True
    assert record["score"] == 1.0
    # F6 fields are present in the extended record.
    assert "exchanges" in record
    assert "prediction" in record
    assert "fail_reason" in record
    assert "error_kind" in record
    assert "error_text" in record
    assert "metadata" in record
    items.command_end(node, tmp_path, 1)
    facts = json.loads((tmp_path / "facts.json").read_text())
    # F6: item_scores now carry all record fields.
    for entry in facts["item_scores"]:
        assert "exchanges" in entry
        assert "prediction" in entry
        assert "metadata" in entry
    assert facts["item_scores"][0]["id"] == "alpha"
    assert facts["item_scores"][0]["passed"] is True
    assert facts["item_scores"][0]["score"] == 1.0
    assert facts["item_scores"][1]["id"] == "beta"
    assert facts["item_scores"][1]["passed"] is True
    assert facts["item_scores"][1]["score"] == 0.5


def test_task_bound_node_owns_scores_without_declaration(tmp_path):
    """node_owns_scores returns True for a Task-bound data node even without
    item_scores in produces, so both runtimes write scores."""
    from refactory_dsh.items import node_owns_scores
    _probe_task()
    node = nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                   writes=(CURRENT_ITEM,), task_ref="counting")
    assert "item_scores" not in node.produces, "no auto-add; produces stays as given"
    assert node_owns_scores(node), "Task-bound → owns scores"


def test_task_bound_undeclared_scores_reach_facts_on_both_runtimes(tmp_path):
    """A Task-bound data node with produces=[] writes item_scores on both runtimes."""
    _probe_task()
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                      writes=(CURRENT_ITEM,), task_ref="counting"))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item",
                      reads=(CURRENT_ITEM,), writes=("seen.json",), produces=("seen",)))
    graph.add(nn.Node("report", "op", call="loop_ops:write_best",
                      writes=("best.json",), produces=("best",)))
    graph.connect("data", "report")

    walked = tmp_path / "walked"
    result = execute(graph, walked)
    assert result.exit_ok, result.error
    assert "item_scores" in result.facts
    assert result.facts["item_scores"][0]["id"] == "alpha"

    driven = tmp_path / "driven"
    node = _declared(graph, driven)
    count = items.command_list(node, driven)["count"]
    for index in range(count):
        _drive(node, driven, index)
    driven_facts = json.loads((driven / "facts.json").read_text())
    assert "item_scores" in driven_facts
    assert driven_facts["item_scores"][0]["id"] == "alpha"

    assert untimed(driven_facts["item_scores"]) == untimed(result.facts["item_scores"])


def _other_task():
    """A second Task for multi-node tests."""
    class Other(task_module.Task):
        name = "other"
        def instances(self):
            return [task_module.TaskInstance(id="x1", metadata={"split": "train"})]
        def setup(self, instance, workspace):
            pass
        def verify(self, instance, workspace):
            return task_module.VerifyResult(passed=False, score=0.0)
    task_module.register_task("other", Other)
    return Other


def _two_data_graph(a_decl, b_decl, a_task=True, b_task=True):
    """A graph with two data nodes: A then B."""
    if a_task:
        _probe_task()
    if b_task:
        _other_task()
    g = nn.Graph()
    akw = {"task_ref": "counting"} if a_task else {"inline_items": ({"id": "a1"},)}
    g.add(nn.Node("A", "data", subgraph_entry="wa", subgraph_exit="wa",
                  writes=(CURRENT_ITEM,),
                  produces=("item_scores",) if a_decl else (), **akw))
    g.add(nn.Node("wa", "op", call="loop_ops:noop"))
    bkw = {"task_ref": "other"} if b_task else {"inline_items": ({"id": "b1"},)}
    g.add(nn.Node("B", "data", subgraph_entry="wb", subgraph_exit="wb",
                  writes=(CURRENT_ITEM,),
                  produces=("item_scores",) if b_decl else (), **bkw))
    g.add(nn.Node("wb", "op", call="loop_ops:noop"))
    g.add(nn.Node("report", "op", call="loop_ops:noop"))
    g.connect("A", "B")
    g.connect("B", "report")
    return g


def test_both_task_bound_nodes_both_own_scores(tmp_path):
    """Two Task-bound data nodes both own scores via task_ref; B writes last."""
    graph = _two_data_graph(a_decl=False, b_decl=False, a_task=True, b_task=True)
    result = execute(graph, tmp_path / "walked")
    assert result.exit_ok, result.error
    scores = result.facts.get("item_scores")
    assert scores is not None, "item_scores must exist (both Task-bound nodes own it)"
    ids = [s["id"] for s in scores]
    assert "x1" in ids, "B writes last, so its items are in the final scores"


def test_a_declared_b_undeclared_no_task_keeps_as_scores_on_both_runtimes(tmp_path):
    """A declared, B undeclared without a Task: both runtimes keep A's scores."""
    graph = _two_data_graph(a_decl=True, b_decl=False, b_task=False)
    walked = tmp_path / "walked"
    result = execute(graph, walked)
    assert result.exit_ok, result.error
    walker_scores = result.facts.get("item_scores")
    assert walker_scores is not None, "walker must have item_scores from A"
    assert any(s["id"] == "alpha" for s in walker_scores)

    driven = tmp_path / "driven"
    lowering.write_declarations({"graph": graph.to_state()}, driven)
    node_a = items.data_node(driven, "A")
    count_a = items.command_list(node_a, driven)["count"]
    for i in range(count_a):
        items.command_begin(node_a, driven, i)
        items.command_end(node_a, driven, i)
    node_b = items.data_node(driven, "B")
    count_b = items.command_list(node_b, driven)["count"]
    for i in range(count_b):
        items.command_begin(node_b, driven, i)
        items.command_end(node_b, driven, i)
    spine_facts = json.loads((driven / "facts.json").read_text())
    assert spine_facts.get("item_scores") is not None, "spine must have item_scores from A"
    spine_ids = {s["id"] for s in spine_facts["item_scores"]}
    walker_ids = {s["id"] for s in walker_scores}
    assert spine_ids == walker_ids, "both runtimes produce the same item ids"


def test_no_task_bound_no_declaration_gives_no_scores(tmp_path):
    """Neither node is Task-bound or declares item_scores: no scores in facts."""
    graph = _two_data_graph(a_decl=False, b_decl=False, a_task=False, b_task=False)
    result = execute(graph, tmp_path / "walked")
    assert result.exit_ok, result.error
    assert result.facts.get("item_scores") is None, (
        "no node owns item_scores, so no scores should be written"
    )


def test_parallel_walker_respects_node_owns_scores(tmp_path):
    """The parallel walker path (walker.py ~380) also uses node_owns_scores."""
    _probe_task()
    graph = _data_graph(task_ref="counting", parallelism=2)
    result = execute(graph, tmp_path)
    assert result.exit_ok, result.error
    assert "item_scores" in result.facts
    assert len(result.facts["item_scores"]) == 2


def _scored_a_then_failing_b(parallelism=1):
    """A declared+Task A, then an undeclared no-Task B whose op always fails."""
    _probe_task()
    g = nn.Graph()
    g.add(nn.Node("A", "data", subgraph_entry="wa", subgraph_exit="wa",
                  writes=(CURRENT_ITEM,), task_ref="counting",
                  produces=("item_scores",), parallelism=parallelism))
    g.add(nn.Node("wa", "op", call="loop_ops:record_item",
                  reads=(CURRENT_ITEM,), writes=("seen.json",), produces=("seen",)))
    g.add(nn.Node("B", "data", subgraph_entry="wb", subgraph_exit="wb",
                  writes=(CURRENT_ITEM,),
                  inline_items=({"id": "f1"}, {"id": "f2"})))
    g.add(nn.Node("wb", "op", call="loop_ops:boom"))
    g.add(nn.Node("report", "op", call="loop_ops:noop"))
    g.connect("A", "B")
    g.connect("B", "report")
    return g


def test_scored_node_survives_failing_undeclared_node_sequential(tmp_path):
    """A's item_scores survive when a later no-Task undeclared B fails all items."""
    graph = _scored_a_then_failing_b()
    result = execute(graph, tmp_path / "walked")
    scores = result.facts.get("item_scores")
    assert scores is not None, "A's item_scores must survive B's iteration"
    ids = {s["id"] for s in scores}
    assert "alpha" in ids, "A's items must be in item_scores"
    assert "f1" not in ids, "B's items must NOT be in item_scores"


def test_scored_node_survives_failing_undeclared_node_parallel(tmp_path):
    """Same as sequential, but A uses the parallel walker path."""
    graph = _scored_a_then_failing_b(parallelism=2)
    result = execute(graph, tmp_path / "walked")
    scores = result.facts.get("item_scores")
    assert scores is not None, "A's item_scores must survive B's iteration (parallel)"
    ids = {s["id"] for s in scores}
    assert "alpha" in ids


def test_scored_node_survives_failing_undeclared_node_spine(tmp_path):
    """Spine runtime: A's item_scores survive a later undeclared B."""
    graph = _scored_a_then_failing_b()
    driven = tmp_path / "driven"
    lowering.write_declarations({"graph": graph.to_state()}, driven)
    node_a = items.data_node(driven, "A")
    count_a = items.command_list(node_a, driven)["count"]
    for i in range(count_a):
        items.command_begin(node_a, driven, i)
        items.command_end(node_a, driven, i)
    node_b = items.data_node(driven, "B")
    count_b = items.command_list(node_b, driven)["count"]
    for i in range(count_b):
        items.command_begin(node_b, driven, i)
        items.command_end(node_b, driven, i)
    spine_facts = json.loads((driven / "facts.json").read_text())
    assert spine_facts.get("item_scores") is not None, "spine must keep A's item_scores"
    assert any(s["id"] == "alpha" for s in spine_facts["item_scores"])


def test_a_task_with_no_opinion_adds_no_score(tmp_path):
    """`verify` returning `None` is the Task saying the mode's own score stands."""
    from refactory_dsh import task as task_module

    class Silent(task_module.Task):
        name = "silent"

    task_module.register_task("silent", Silent)
    node = _declared(_data_graph(task_ref="silent"), tmp_path)
    assert items.command_end(node, tmp_path, 0) == {}
    assert not (tmp_path / "facts.json").exists()


def test_an_out_of_range_item_is_refused_by_name(tmp_path):
    node = _declared(_data_graph(inline_items=({"id": "only"},)), tmp_path)
    with pytest.raises(items.ItemsError) as caught:
        items.command_begin(node, tmp_path, 4)
    assert "out of range" in str(caught.value)


def test_the_commands_refuse_a_node_that_is_not_a_data_node(tmp_path):
    """The declarations say which node is which, and a wrong id is named."""
    graph = _data_graph(inline_items=({"id": "only"},))
    lowering.write_declarations({"graph": graph.to_state()}, tmp_path)
    with pytest.raises(items.ItemsError) as caught:
        items.data_node(tmp_path, "work")
    assert "'op'" in str(caught.value)

    with pytest.raises(items.ItemsError) as caught:
        items.data_node(tmp_path, "nowhere")
    assert "not declared" in str(caught.value)


def test_the_command_line_reports_the_count_as_json(tmp_path, monkeypatch, capsys):
    """`main` is what the runtime calls: one JSON object on stdout, or a reason on stderr."""
    import refactory_dsh.run

    monkeypatch.setattr(refactory_dsh.run, "install_workspace_packages", lambda: None)
    monkeypatch.setenv("REFACTORY_WORKDIR", str(tmp_path))
    _declared(_data_graph(inline_items=({"id": "a"}, {"id": "b"})), tmp_path)

    assert items.main(["list", "--node", "data"]) == 0
    assert json.loads(capsys.readouterr().out) == {"count": 2, "ids": ["a", "b"]}

    assert items.main(["list"]) == 1
    assert "--node is required" in capsys.readouterr().err

    assert items.main(["dance"]) == 2
    assert "usage" in capsys.readouterr().err


# ── parity: the commands produce what the walker produces ─────────────


def test_driving_the_commands_produces_the_walkers_facts(tmp_path):
    """The acceptance the issue is about: same facts, either runtime.

    The walking executor runs the whole loop itself; DSH runs the subgraph from
    outside and drives the item loop through these three commands, each body op
    through the runner (`run.run_node`, in the item's pass). Both must land on the
    same `item_scores` -- the op's visit in each record's ``steps`` included -- or a
    mode means two different things.
    """
    _probe_task()
    graph = _data_graph(task_ref="counting")

    walked = tmp_path / "walked"
    result = execute(graph, walked)
    assert result.exit_ok, result.error

    driven = tmp_path / "driven"
    node = _declared(graph, driven)
    count = items.command_list(node, driven)["count"]
    for index in range(count):
        _drive(node, driven, index)

    assert [record.get("steps") for record in result.facts["item_scores"]] == [
        [{"node": "work", "kind": "op", "output": ANY, "digest": ANY, "empty": False}]] * 2

    assert untimed(json.loads((driven / "facts.json").read_text())["item_scores"]) == (
        untimed(result.facts["item_scores"])
    )
    assert json.loads((driven / CURRENT_ITEM).read_text()) == json.loads(
        (walked / CURRENT_ITEM).read_text()
    ), "the last item on disk differs between the runtimes"


def test_the_declarations_carry_the_data_nodes_source(tmp_path):
    """The IR carries the source; the runtime's declarations have to as well."""
    graph = _data_graph(
        task_ref="counting", source_path="items.jsonl", source_format="jsonl", limit=3,
        inline_items=({"id": "a"},),
    )
    path = lowering.write_declarations({"graph": graph.to_state()}, tmp_path)
    entry = json.loads(path.read_text())["data"]
    assert entry["data"] == {
        "subgraph_entry": "work",
        "subgraph_exit": "work",
        "task_ref": "counting",
        "source_path": "items.jsonl",
        "source_format": "jsonl",
        "inline_items": [{"id": "a"}],
        "limit": 3,
    }


# ── the part of the items a run directory names ───────────────────────────


def test_the_loader_and_the_dsh_reader_select_the_same_part(tmp_path):
    """One helper, both runtimes: the walker's loader and `items_of` agree.

    The part is written beside the run rather than passed in, which is what makes it
    the same answer whichever runtime reads it.
    """
    node = nn.Node(
        "data", "data", subgraph_entry="w", subgraph_exit="w",
        inline_items=tuple({"id": name} for name in "abcd"),
    )
    task_module.write_subset(tmp_path, task_module.TRAIN, 0.3)
    assert [item["id"] for item in load_items(node, tmp_path)] == ["a", "b", "c"]
    assert [item["id"] for item in items.items_of(node, tmp_path)] == ["a", "b", "c"]

    task_module.write_subset(tmp_path, task_module.HOLDOUT, 0.3)
    assert [item["id"] for item in load_items(node, tmp_path)] == ["d"]
    assert [item["id"] for item in items.items_of(node, tmp_path)] == ["d"]


def test_without_a_selection_every_item_is_iterated(tmp_path):
    """A mode run outside the outer loop has no run directory naming a part."""
    node = nn.Node(
        "data", "data", subgraph_entry="w", subgraph_exit="w",
        inline_items=({"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}),
    )
    assert [item["id"] for item in load_items(node, tmp_path)] == ["a", "b", "c", "d"]


def test_both_runtimes_iterate_the_part_the_run_directory_names(tmp_path):
    """The walker and the commands DSH drives land on the same items, per part.

    The commands are what DSH runs one pass at a time, so a selection that only the
    walker honoured would make a mode mean two different things.
    """
    _probe_task()
    graph = _data_graph(task_ref="counting")
    assert [instance.id for instance in _probe_task()().instances()] == ["alpha", "beta"]

    for part, expected in (("train", ["alpha"]), ("holdout", ["beta"])):
        walked = tmp_path / f"walked-{part}"
        task_module.write_subset(walked, part, 0.5)
        result = execute(graph, walked)
        assert result.exit_ok, result.error

        driven = tmp_path / f"driven-{part}"
        task_module.write_subset(driven, part, 0.5)
        node = _declared(graph, driven)
        ids = items.command_list(node, driven)["ids"]
        for index in range(len(ids)):
            _drive(node, driven, index)

        assert ids == expected
        assert untimed(json.loads((driven / "facts.json").read_text())["item_scores"]) == (
            untimed(result.facts["item_scores"])
        ), "the runtimes disagree about the part they iterated"


def test_a_run_can_point_a_data_node_at_items_the_mode_never_saw(tmp_path):
    """The input port, fed at run time.

    A harness for a class of work is built once and fed many times. The graph declares
    the source it was built with, and the run may name another; without this the only
    way to use a produced harness on your own items is to edit the mode.
    """
    _probe_task()
    graph = _data_graph(task_ref="counting")
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "current_item.json").write_text("{}")

    mine = tmp_path / "mine"
    for name in ("gamma", "delta"):
        (mine / name).mkdir(parents=True)

    # The Task would supply alpha and beta; this run says otherwise.
    items.write_source(workdir, source_path=str(mine), source_format="directory")
    assert [item["id"] for item in load_items(_declared(graph, workdir), workdir)] == (
        ["delta", "gamma"]
    ), "the run's own source is what the node reads"


def test_an_item_directory_describes_itself_through_item_json(tmp_path):
    """A directory of items may carry each item's fields beside its content.

    The fields reach the pass the way a Task's metadata does, and the directory's own
    name stays the id, so a described item cannot rename itself out of the selection.
    """
    _probe_task()
    graph = _data_graph(task_ref="counting")
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "current_item.json").write_text("{}")
    mine = tmp_path / "mine"
    (mine / "one").mkdir(parents=True)
    (mine / "one" / "item.json").write_text(json.dumps({"main_class": "A", "id": "renamed"}))

    items.write_source(workdir, source_path=str(mine), source_format="directory")
    loaded = load_items(_declared(graph, workdir), workdir)
    assert loaded == [{"id": "one", "path": str(mine / "one"), "main_class": "A"}]


def test_a_run_can_point_one_node_somewhere_and_the_rest_nowhere_specific(tmp_path):
    """An entry for the node wins over the `*` entry."""
    workdir = tmp_path / "run"
    workdir.mkdir()
    items.write_source(workdir, source_path="/general")
    (workdir / "items.json").write_text(json.dumps({
        "*": {"source_path": "/general", "source_format": "jsonl"},
        "items": {"source_path": "/specific", "source_format": "csv"},
    }))
    assert items.source_override(workdir, "items")["source_path"] == "/specific"
    assert items.source_override(workdir, "other")["source_path"] == "/general"
    assert items.source_override(tmp_path / "elsewhere", "items") == {}


@pytest.mark.parametrize('archive_artifacts', [False, True])
def test_non_data_reset_archives_only_owned_outputs_when_requested(tmp_path, archive_artifacts):
    graph = nn.Graph()
    graph.add(nn.Node('check', 'op', call='loop_ops:write_number',
                      reads=('input.txt', 'shared.txt'), writes=('checked.json', 'shared.txt'),
                      produces=('checked',)))
    graph.add(nn.Node('finish', 'op', call='loop_ops:write_number',
                      writes=('finished.txt',), produces=('finished',)))
    graph.connect('check', 'finish')
    lowering.write_declarations({'graph': graph.to_state()}, tmp_path)
    original = {'checked.json': '{"old": true}', 'finished.txt': 'old result',
                'input.txt': 'declared input', 'shared.txt': 'read before rewrite',
                'unrelated.txt': 'unowned input'}
    for name, contents in original.items():
        (tmp_path / name).write_text(contents)
    prior_facts = {'checked': True, 'finished': 'old', 'unrelated': 'keep'}
    (tmp_path / 'facts.json').write_text(json.dumps(prior_facts))
    request = {'requested': 'check', 'start': 'check', 'nodes': ['check', 'finish'], 'restartData': []}
    if archive_artifacts:
        request['archiveArtifacts'] = True
    receipt = items.command_reset(tmp_path, request)
    assert receipt['cleared_facts'] == ['checked', 'finished']
    assert json.loads((tmp_path / 'facts.json').read_text()) == {'unrelated': 'keep'}
    archive = tmp_path / receipt['archive']
    assert json.loads((archive / 'facts.json').read_text()) == prior_facts
    if archive_artifacts:
        assert receipt['archived_artifacts'] == ['checked.json', 'finished.txt']
        assert receipt['retained_inputs'] == ['shared.txt']
        for name in ('checked.json', 'finished.txt'):
            assert not (tmp_path / name).exists()
            assert (archive / 'artifacts' / name).read_text() == original[name]
    else:
        assert receipt['archived_artifacts'] == []
        assert all((tmp_path / name).read_text() == contents for name, contents in original.items())
    for name in ('input.txt', 'shared.txt', 'unrelated.txt'):
        assert (tmp_path / name).read_text() == original[name]


def test_reset_keeps_files_an_outside_node_also_writes(tmp_path):
    """A redo archives only files the invalidated nodes own outright (#317).

    ``shared.txt`` is written by *prepare* (not redone) **and** *middle*
    (redone), so the redo keeps it: archiving it would leave nothing to
    recreate it. ``internal.txt`` is written **only** by redone nodes, so it is
    archived even though *downstream* reads it; being read by a redone node is
    not a reason to keep a file.
    """
    graph = nn.Graph()
    graph.add(nn.Node('prepare', 'op', call='loop_ops:write_number',
                      writes=('shared.txt',), produces=('prepared',)))
    graph.add(nn.Node('middle', 'op', call='loop_ops:write_number',
                      reads=('shared.txt',),
                      writes=('shared.txt', 'internal.txt'),
                      produces=('computed',)))
    graph.add(nn.Node('downstream', 'op', call='loop_ops:write_number',
                      reads=('internal.txt',), writes=('result.txt',),
                      produces=('finished',)))
    graph.connect('prepare', 'middle')
    graph.connect('middle', 'downstream')
    lowering.write_declarations({'graph': graph.to_state()}, tmp_path)

    original = {
        'shared.txt': 'written by prepare and middle',
        'internal.txt': 'written only by middle',
        'result.txt': 'result content',
    }
    for name, contents in original.items():
        (tmp_path / name).write_text(contents)

    prior_facts = {'prepared': True, 'computed': 42, 'finished': 'done'}
    (tmp_path / 'facts.json').write_text(json.dumps(prior_facts))

    request = {
        'requested': 'middle',
        'start': 'middle',
        'nodes': ['middle', 'downstream'],
        'archiveArtifacts': True,
    }
    receipt = items.command_reset(tmp_path, request)

    assert 'shared.txt' in receipt['retained_inputs']
    assert (tmp_path / 'shared.txt').read_text() == original['shared.txt']

    assert 'internal.txt' in receipt['archived_artifacts']
    assert not (tmp_path / 'internal.txt').exists()
    archive = tmp_path / receipt['archive']
    assert (archive / 'artifacts' / 'internal.txt').read_text() == original['internal.txt']

    assert 'result.txt' in receipt['archived_artifacts']
    assert not (tmp_path / 'result.txt').exists()
    assert (archive / 'artifacts' / 'result.txt').read_text() == original['result.txt']

    assert receipt['cleared_facts'] == ['computed', 'finished']
    assert json.loads((tmp_path / 'facts.json').read_text()) == {'prepared': True}


# ── F4 failure rule: spine-side item failure tests ───────────────────────────


def _failing_task():
    """A Task whose verify raises on the second item."""
    from refactory_dsh import task as task_module

    class FailVerify(task_module.Task):
        name = "fail_verify"

        def instances(self):
            return [
                task_module.TaskInstance(id="alpha", metadata={"split": "train"}),
                task_module.TaskInstance(id="beta", metadata={"split": "test"}),
            ]

        def setup(self, instance, workspace):
            pass

        def verify(self, instance, workspace):
            if instance.id == "beta":
                raise ValueError("beta verification failed")
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("fail_verify", FailVerify)
    return FailVerify


def _setup_failing_task():
    """A Task whose setup raises on the first item."""
    from refactory_dsh import task as task_module

    class FailSetup(task_module.Task):
        name = "fail_setup"

        def instances(self):
            return [
                task_module.TaskInstance(id="alpha", metadata={"split": "train"}),
                task_module.TaskInstance(id="beta", metadata={"split": "test"}),
            ]

        def setup(self, instance, workspace):
            if instance.id == "alpha":
                raise ValueError("alpha setup failed")

        def verify(self, instance, workspace):
            return task_module.VerifyResult(passed=True, score=0.5)

    task_module.register_task("fail_setup", FailSetup)
    return FailSetup


def test_command_end_failure_writes_error_record(tmp_path):
    """command_end with a failing verify writes an error record to item_scores."""
    _failing_task()
    node = _declared(_data_graph(task_ref="fail_verify"), tmp_path)

    # alpha succeeds
    result_alpha = items.command_end(node, tmp_path, 0)
    assert result_alpha["passed"] is True
    assert result_alpha["score"] == 1.0

    # beta fails
    result_beta = items.command_end(node, tmp_path, 1)
    assert "error" in result_beta
    assert result_beta["passed"] is False
    assert result_beta["score"] == 0.0
    assert "beta verification failed" in result_beta["error_text"]
    assert result_beta["error_kind"] == "ValueError"

    # Check facts
    facts = json.loads((tmp_path / "facts.json").read_text())
    scores = facts["item_scores"]
    assert len(scores) == 2
    beta_record = next(s for s in scores if s["id"] == "beta")
    assert beta_record["error_text"] is not None


def test_command_begin_failure_writes_error_record(tmp_path):
    """command_begin with a failing setup returns an error signal."""
    _setup_failing_task()
    node = _declared(_data_graph(task_ref="fail_setup"), tmp_path)

    result = items.command_begin(node, tmp_path, 0)
    assert "error" in result
    assert "alpha setup failed" in result["error"]

    # The error record is in facts
    facts = json.loads((tmp_path / "facts.json").read_text())
    scores = facts["item_scores"]
    assert len(scores) == 1
    assert scores[0]["passed"] is False
    assert scores[0]["score"] == 0.0
    assert "alpha setup failed" in scores[0]["error_text"]


def test_failure_records_match_between_runtimes(tmp_path):
    """Both paths produce identical item_scores including error records."""
    _failing_task()
    graph = _data_graph(task_ref="fail_verify")

    # Walker path
    walked = tmp_path / "walked"
    result = execute(graph, walked)
    assert result.exit_ok, result.error

    # Spine (command-driven) path
    driven = tmp_path / "driven"
    node = _declared(graph, driven)
    count = items.command_list(node, driven)["count"]
    for index in range(count):
        _drive(node, driven, index)

    driven_facts = json.loads((driven / "facts.json").read_text())
    assert untimed(driven_facts["item_scores"]) == untimed(result.facts["item_scores"])


def test_csv_no_id_column_gets_index_ids_on_spine(tmp_path):
    """CSV data with no id column gets index ids on the spine path."""
    _probe_task()
    csv_path = tmp_path / "items.csv"
    csv_path.write_text("value\nfoo\nbar\n")

    graph = _data_graph(
        task_ref="counting",
        source_path="items.csv",
        source_format="csv",
    )
    node = _declared(graph, tmp_path)
    listing = items.command_list(node, tmp_path)
    assert listing["ids"] == ["0", "1"]

    items.command_end(node, tmp_path, 0)
    items.command_end(node, tmp_path, 1)
    facts = json.loads((tmp_path / "facts.json").read_text())
    ids = [s["id"] for s in facts["item_scores"]]
    assert ids == ["0", "1"]


def test_item_scores_replace_on_rerun_spine(tmp_path):
    """item_scores uses replace-by-id: running end twice does not double-count."""
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)

    # First run
    items.command_end(node, tmp_path, 0)
    items.command_end(node, tmp_path, 1)

    # Second run (rerun)
    items.command_end(node, tmp_path, 0)
    items.command_end(node, tmp_path, 1)

    facts = json.loads((tmp_path / "facts.json").read_text())
    scores = facts["item_scores"]
    # One entry per item, not four
    assert len(scores) == 2
    ids = [s["id"] for s in scores]
    assert sorted(ids) == ["alpha", "beta"]


def test_all_items_failed_raises_on_last_end(tmp_path):
    """When every item fails, command_end for the last item raises ItemsError.

    This makes the spine match the walker's all-items-failed rule: exit code 1
    tells the TS drain the data node failed, producing exit_ok=False.
    """
    from refactory_dsh import task as task_module

    class AllFail(task_module.Task):
        name = "all_fail_spine"

        def instances(self):
            return [
                task_module.TaskInstance(id="alpha", metadata={"split": "train"}),
                task_module.TaskInstance(id="beta", metadata={"split": "test"}),
            ]

        def setup(self, instance, workspace):
            pass

        def verify(self, instance, workspace):
            raise ValueError(f"{instance.id} failed")

    task_module.register_task("all_fail_spine", AllFail)

    node = _declared(_data_graph(task_ref="all_fail_spine"), tmp_path)

    # Begin each item to initialize pass state tracking.
    items.command_begin(node, tmp_path, 0)
    # First item's end: writes error record, returns normally.
    result_alpha = items.command_end(node, tmp_path, 0)
    assert "error" in result_alpha

    items.command_begin(node, tmp_path, 1)
    # Second (last) item's end: after writing the error record, raises
    # ItemsError because all items have error_text.
    with pytest.raises(items.ItemsError, match="all.*failed"):
        items.command_end(node, tmp_path, 1)


def test_command_end_with_failed_reason_skips_verify(tmp_path):
    """command_end --failed skips verify and writes a failure record.

    This is the spine-side parity fix for subgraph failures: the walker never
    calls verify after a branch error, so command_end with failed_reason should
    not call verify either.
    """
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)

    # Call end with failed_reason — verify should be skipped.
    result = items.command_end(node, tmp_path, 0, failed_reason="subgraph crashed")
    assert "error" in result
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert "subgraph crashed" in result["error_text"]
    assert result["error_kind"] == "RuntimeError"

    # The error record is in facts.
    facts = json.loads((tmp_path / "facts.json").read_text())
    scores = facts["item_scores"]
    assert len(scores) == 1
    assert scores[0]["error_text"] is not None


def test_all_fail_counts_items_not_records(tmp_path):
    """The all-fail check counts items processed, not records (Ask 5).

    3 items where only alpha fails in verify; command_end for the last item
    does NOT raise ItemsError (1 of 3 is not all).
    """
    from refactory_dsh import task as task_module

    class OneOfThreeFails(task_module.Task):
        name = "one_of_three_fails"

        def instances(self):
            return [
                task_module.TaskInstance(id="alpha"),
                task_module.TaskInstance(id="beta"),
                task_module.TaskInstance(id="gamma"),
            ]

        def setup(self, instance, workspace):
            pass

        def verify(self, instance, workspace):
            if instance.id == "alpha":
                raise ValueError("alpha failed")
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("one_of_three_fails", OneOfThreeFails)
    node = _declared(_data_graph(task_ref="one_of_three_fails"), tmp_path)

    # Drive all 3 items through begin+end.
    for i in range(3):
        items.command_begin(node, tmp_path, i)
        items.command_end(node, tmp_path, i)

    # The last item's end should NOT raise (1 of 3 is not all).
    # If it raised, the test would have failed above.
    facts = json.loads((tmp_path / "facts.json").read_text())
    scores = facts["item_scores"]
    failed = [s for s in scores if s.get("error_text") is not None]
    assert len(failed) == 1, "exactly one item should have failed"


def test_csv_id_fallback_pinned(tmp_path):
    """CSV items without an id column get index-based ids (Ask 8).

    Targets the csv_item.setdefault('id', str(csv_index)) at executor.py:416.
    Fails when that single line is reverted (CSV rows would have no 'id' key).
    """
    csv_path = tmp_path / "items.csv"
    csv_path.write_text("value\nfoo\nbar\n")

    node = nn.Node(
        "data", "data", subgraph_entry="w", subgraph_exit="w",
        source_path="items.csv", source_format="csv",
    )
    loaded = load_items(node, tmp_path)
    assert [item["id"] for item in loaded] == ["0", "1"]


def test_walker_index_fallback_pinned(tmp_path):
    """Items with no id key get index-based ids from the walker (Ask 8).

    Inline items [{'value':'x'},{'value':'y'}] with no 'id' key; run through
    the walker; item_scores ids are ['0', '1']. Targets the
    item_id = str(item.get('id') or index) at executor.py:820.
    """
    from refactory_dsh import task as task_module
    from refactory_dsh.nn.executor import CURRENT_ITEM, execute

    class PassAllTask(task_module.Task):
        name = "pass_all_index"

        def verify(self, instance, workspace):
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("pass_all_index", PassAllTask)

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        task_ref="pass_all_index",
        inline_items=[{"value": "x"}, {"value": "y"}],
        writes=(CURRENT_ITEM,), produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:record_item",
        reads=(CURRENT_ITEM,), writes=("seen.json",), produces=("seen",),
    ))
    graph.add(nn.Node("report", "op", call="loop_ops:write_best",
                      writes=("best.json",), produces=("best",)))
    graph.connect("data", "report")

    result = execute(graph, tmp_path / "run")
    assert result.exit_ok, result.error
    scores = result.facts["item_scores"]
    assert [s["id"] for s in scores] == ["0", "1"]


def test_failed_kind_parameter(tmp_path):
    """command_end --failed-kind overrides error_kind (Ask 6).

    When failed_kind='timeout' is passed, the record's error_kind is 'timeout'
    instead of 'RuntimeError'.
    """
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)
    items.command_begin(node, tmp_path, 0)

    result = items.command_end(
        node, tmp_path, 0,
        failed_reason="timed out", failed_kind="timeout",
    )
    assert result["error_kind"] == "timeout"
    assert result["passed"] is False


# ── Ask 1: spine double-count fix ────────────────────────────────────────────


def test_setup_failure_counted_once(tmp_path):
    """With items [setup fails, passes], pass_state reports failed=1, not 2.

    Proves Ask 1: command_begin's setup handler no longer increments failed,
    so only command_end's --failed path counts the failure. The item_scores
    record preserves the original ValueError error_kind (not RuntimeError).
    Fails when the failed increment is re-added to command_begin.
    """
    _setup_failing_task()
    node = _declared(_data_graph(task_ref="fail_setup"), tmp_path)

    # Item 0: setup raises ValueError → command_begin returns {"error": ...}
    result0 = items.command_begin(node, tmp_path, 0)
    assert "error" in result0

    # The spine then fires end --failed for item 0.
    items.command_end(node, tmp_path, 0, failed_reason="alpha setup failed")

    # Item 1: setup succeeds
    items.command_begin(node, tmp_path, 1)
    items.command_end(node, tmp_path, 1)

    # Pass state: processed=2, failed=1 (not 2)
    ps = items._read_pass_state(tmp_path, node.id)
    assert ps["processed"] == 2, f"expected processed=2, got {ps}"
    assert ps["failed"] == 1, f"expected failed=1 (not double-counted), got {ps}"

    # The item_scores record for item 0 preserves the original error_kind
    facts = json.loads((tmp_path / "facts.json").read_text())
    scores = facts["item_scores"]
    alpha_record = next(s for s in scores if s["id"] == "alpha")
    assert alpha_record["error_kind"] == "ValueError", (
        f"expected ValueError (the original exception), got {alpha_record['error_kind']}"
    )


# ── Ask 5: pass-state reset and stale item_scores ───────────────────────────


def test_pass_state_reset_at_item_zero(tmp_path):
    """A rerun starting at item 0 resets pass_state (Ask 5).

    After a full run (2 items, 1 failed), beginning item 0 again resets the
    pass state to {processed: 1, failed: 0}, so the all-fail check on the
    rerun is judged on its own items.
    """
    _setup_failing_task()
    node = _declared(_data_graph(task_ref="fail_setup"), tmp_path)

    # First run: items 0 and 1
    items.command_begin(node, tmp_path, 0)
    items.command_end(node, tmp_path, 0, failed_reason="setup failed")
    items.command_begin(node, tmp_path, 1)
    items.command_end(node, tmp_path, 1)
    ps_after_first = items._read_pass_state(tmp_path, node.id)
    assert ps_after_first["processed"] == 2

    # Rerun: begin item 0 again
    items.command_begin(node, tmp_path, 0)
    ps_after_rerun_begin = items._read_pass_state(tmp_path, node.id)
    assert ps_after_rerun_begin == {"processed": 1, "failed": 0}, (
        f"pass state should be reset at item 0, got {ps_after_rerun_begin}"
    )


def test_stale_item_scores_cleared_on_rerun(tmp_path):
    """After a 3-item run, a rerun with 2 items has exactly 2 entries (Ask 5).

    Stale item_scores from the first run must not survive into the rerun.
    """
    from refactory_dsh import task as task_module

    class ThreeItems(task_module.Task):
        name = "three_items"

        def instances(self):
            return [
                task_module.TaskInstance(id="a"),
                task_module.TaskInstance(id="b"),
                task_module.TaskInstance(id="c"),
            ]

        def verify(self, instance, workspace):
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("three_items", ThreeItems)

    class TwoItems(task_module.Task):
        name = "two_items"

        def instances(self):
            return [
                task_module.TaskInstance(id="x"),
                task_module.TaskInstance(id="y"),
            ]

        def verify(self, instance, workspace):
            return task_module.VerifyResult(passed=True, score=0.5)

    task_module.register_task("two_items", TwoItems)

    # First run with 3 items
    node3 = _declared(_data_graph(task_ref="three_items"), tmp_path)
    for i in range(3):
        items.command_begin(node3, tmp_path, i)
        items.command_end(node3, tmp_path, i)
    facts3 = json.loads((tmp_path / "facts.json").read_text())
    assert len(facts3["item_scores"]) == 3

    # Rerun with 2 different items (different task)
    node2 = _declared(_data_graph(task_ref="two_items"), tmp_path)
    for i in range(2):
        items.command_begin(node2, tmp_path, i)
        items.command_end(node2, tmp_path, i)
    facts2 = json.loads((tmp_path / "facts.json").read_text())
    ids = [s["id"] for s in facts2["item_scores"]]
    assert sorted(ids) == ["x", "y"], (
        f"expected exactly the 2 new ids, got {ids}"
    )


# ── part/seed reach a Task by its signature, never by catching TypeError ──


def _typeerror_task():
    """A Task whose verify raises TypeError from inside when it is handed a part.

    Called again without part/seed it would pass, which is exactly what a
    ``except TypeError: retry without them`` fallback did: the genuine error
    vanished and the item scored as passed.
    """

    class Raising(task_module.Task):
        name = "raising_inside_verify"
        verify_calls: list[tuple[str | None, int | None]] = []

        def instances(self, *, part=None, seed=None):  # type: ignore[no-untyped-def]
            return [task_module.TaskInstance(id="only")]

        def verify(self, instance, workspace, *, part=None, seed=None):  # type: ignore[no-untyped-def]
            Raising.verify_calls.append((part, seed))
            if part is not None:
                return len(5)  # type: ignore[arg-type]  # a genuine TypeError
            return task_module.VerifyResult(passed=True, score=1.0)

    Raising.verify_calls = []
    task_module.register_task("raising_inside_verify", Raising)
    return Raising


def test_a_typeerror_inside_verify_is_the_items_failure_on_the_walker(tmp_path):
    raising = _typeerror_task()
    task_module.write_subset(tmp_path, "train", 0.0, seed=5)
    result = execute(_data_graph(task_ref="raising_inside_verify"), tmp_path)
    (record,) = result.facts["item_scores"]
    assert record["passed"] is False
    assert record["error_kind"] == "TypeError"
    assert raising.verify_calls == [("train", 5)]


def test_a_typeerror_inside_verify_is_the_items_failure_on_the_spine(tmp_path):
    raising = _typeerror_task()
    task_module.write_subset(tmp_path, "train", 0.0, seed=5)
    node = _declared(_data_graph(task_ref="raising_inside_verify"), tmp_path)
    record = items.command_end(node, tmp_path, 0)
    assert record["passed"] is False
    assert record["error_kind"] == "TypeError"
    assert raising.verify_calls == [("train", 5)]


# ── F5: pass isolation tests ────────────────────────────────────────────────


def test_command_begin_returns_pass_dir(tmp_path):
    """command_begin response includes pass_dir; the directory exists and contains current_item."""
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)

    result = items.command_begin(node, tmp_path, 0)
    assert "pass_dir" in result, "command_begin should return pass_dir"
    from pathlib import Path
    pass_dir = Path(result["pass_dir"])
    assert pass_dir.exists(), "pass directory should exist"
    assert (pass_dir / "current_item.json").exists(), "pass dir should have current_item.json"


def test_command_begin_materialises_declared_reads(tmp_path):
    """A run-level file listed in declared_reads is symlinked into the pass directory."""
    from refactory_dsh import lowering

    # Write a run-level file.
    (tmp_path / "run_input.txt").write_text("run-level-data")

    # Build a graph whose subgraph reads run_input.txt.
    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        writes=("current_item.json",), inline_items=({"id": "a"},),
        produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:read_run_level_input",
        reads=("current_item.json", "run_input.txt"), writes=(), produces=(),
    ))
    graph.add(nn.Node(
        "report", "op", call="loop_ops:write_best",
        writes=("best.json",), produces=("best",),
    ))
    graph.connect("data", "report")
    lowering.write_declarations({"graph": graph.to_state()}, tmp_path)
    node = items.data_node(tmp_path, "data")

    result = items.command_begin(node, tmp_path, 0)
    from pathlib import Path
    pass_dir = Path(result["pass_dir"])

    symlink = pass_dir / "run_input.txt"
    assert symlink.exists(), "run_input.txt should be symlinked into pass dir"
    assert symlink.is_symlink(), "run_input.txt should be a symlink"
    assert symlink.read_text() == "run-level-data"


def test_command_end_merges_only_declared_produces(tmp_path):
    """An undeclared fact in pass_dir/facts.json does not appear in run_dir/facts.json."""
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)

    # Begin item 0 to create the pass directory.
    result = items.command_begin(node, tmp_path, 0)
    from pathlib import Path
    pass_dir = Path(result["pass_dir"])

    # Write an undeclared fact into the pass directory's facts.json.
    facts_path = pass_dir / "facts.json"
    pass_facts = json.loads(facts_path.read_text()) if facts_path.exists() else {}
    pass_facts["undeclared_secret"] = "leaked"
    facts_path.write_text(json.dumps(pass_facts))

    # End the item.
    items.command_end(node, tmp_path, 0)

    # The undeclared fact should NOT be in run-level facts.
    run_facts = json.loads((tmp_path / "facts.json").read_text())
    assert "undeclared_secret" not in run_facts, (
        f"undeclared fact leaked to run facts: {run_facts.get('undeclared_secret')}"
    )


def test_command_end_merges_declared_produces_on_spine(tmp_path):
    """A declared produce written to pass_dir/facts.json is merged to run facts.

    The spine path writes facts to pass_dir/facts.json (via REFACTORY_WORKDIR).
    ``command_end`` must call ``merge_pass_results`` to merge declared produces
    back to the run-level facts.json.  Without the merge call, only
    ``item_scores`` would be merged (via the direct ``_write_facts`` call),
    and other declared produces would stay in the pass directory.

    Fails without the ``merge_pass_results`` call in ``command_end``.
    """
    _probe_task()

    # Build a data node that declares "custom_result" as a produce.
    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        task_ref="counting",
        writes=(CURRENT_ITEM,), produces=("item_scores", "custom_result"),
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:noop",
        reads=(CURRENT_ITEM,), writes=(), produces=(),
    ))
    graph.connect("data", "work")
    node = _declared(graph, tmp_path)

    # Begin item 0 to create the pass directory.
    result = items.command_begin(node, tmp_path, 0)
    from pathlib import Path
    pass_dir = Path(result["pass_dir"])

    # Write a declared produce fact into pass_dir/facts.json (simulating
    # what a subgraph op would do on the spine path).
    facts_path = pass_dir / "facts.json"
    pass_facts = json.loads(facts_path.read_text()) if facts_path.exists() else {}
    pass_facts["custom_result"] = {"merged": True}
    facts_path.write_text(json.dumps(pass_facts))

    # End the item.
    items.command_end(node, tmp_path, 0)

    # The declared produce should be in run-level facts.
    run_facts = json.loads((tmp_path / "facts.json").read_text())
    assert "custom_result" in run_facts, (
        f"declared produce 'custom_result' not merged to run facts: {list(run_facts.keys())}"
    )
    assert run_facts["custom_result"] == {"merged": True}


def test_rerun_clears_pass_directories(tmp_path):
    """command_begin at index 0 deletes old passes/<node_id>/."""
    _probe_task()
    node = _declared(_data_graph(task_ref="counting"), tmp_path)

    # First run: create pass dirs.
    for i in range(2):
        items.command_begin(node, tmp_path, i)
        items.command_end(node, tmp_path, i)

    passes_dir = tmp_path / "passes" / "data"
    assert passes_dir.exists(), "passes/data/ should exist after first run"

    # Write a sentinel.
    first_pass = next(passes_dir.iterdir())
    (first_pass / "sentinel.txt").write_text("old")

    # Rerun: begin item 0 again.
    items.command_begin(node, tmp_path, 0)

    # The sentinel should be gone (passes cleaned up).
    for subdir in passes_dir.iterdir():
        if subdir.is_dir():
            assert not (subdir / "sentinel.txt").exists(), "stale file survived rerun"


def test_part_and_seed_reach_only_the_hooks_that_take_them(tmp_path):
    """A pre-part/seed Task still runs; one taking only ``seed`` or ``**kwargs``
    gets what it names."""
    seen: dict[str, object] = {}

    class SeedOnly(task_module.Task):
        name = "seed_only"

        def instances(self, seed=None):  # type: ignore[no-untyped-def,override]
            seen["instances"] = seed
            return [task_module.TaskInstance(id="x")]

        def setup(self, instance, workspace, **extra):  # type: ignore[no-untyped-def,override]
            seen["setup"] = extra

        def verify(self, instance, workspace):  # type: ignore[no-untyped-def,override]
            seen["verify"] = True
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("seed_only", SeedOnly)
    task_module.write_subset(tmp_path, "train", 0.0, seed=9)
    result = execute(_data_graph(task_ref="seed_only"), tmp_path)
    assert result.exit_ok, result.error
    assert seen == {"instances": 9, "setup": {"part": "train", "seed": 9}, "verify": True}


# ── op and gate visits: what an item's record keeps of its code steps ──────


def _gated_graph() -> nn.Graph:
    """A data pass whose body op is sent back once per item by a code gate."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="next",
                      task_ref="counting", writes=(CURRENT_ITEM,), produces=("item_scores",)))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item", reads=(CURRENT_ITEM,),
                      writes=("seen.json",), produces=("seen",)))
    graph.add(nn.Node("check", "gate", evaluator="loop_ops:retry_each_item_once",
                      max_iterations=4, writes=("tried.json",)))
    graph.add(nn.Node("next", "op", call="loop_ops:noop"))
    graph.connect("work", "check")
    graph.connect("check", "work", condition="retry")
    graph.connect("check", "next", condition="proceed")
    return graph


def test_both_runtimes_keep_each_op_and_gate_visit_of_an_item_apart_from_its_model_calls(
        tmp_path):
    """Every visit, in run order, under ``steps``: the op's output (and whether it was
    empty), the gate's verdict and reason, the op it sent back run again. The walker
    keeps them in memory; DSH's runner (`run.run_node`, inside the item's pass) in the
    sidecar ``command_end`` reads. Both land on the same records; ``exchanges`` stays
    one entry per model call (none here)."""
    from unittest import mock

    import refactory_dsh.run

    _probe_task()
    graph = _gated_graph()
    walked = tmp_path / "walked"
    result = execute(graph, walked)
    assert result.exit_ok, result.error
    records = result.facts["item_scores"]
    for record in records:
        assert record["exchanges"] == []
        assert [(s["node"], s["kind"], s.get("verdict"), s.get("empty")) for s in record["steps"]] == [
            ("work", "op", None, False), ("check", "gate", "retry", None),
            ("work", "op", None, False), ("check", "gate", "proceed", None),
            ("next", "op", None, True)]
        assert record["steps"][1]["reason"] == f"item {record['id']} needs another look"
    assert records[0]["steps"][0]["digest"] != records[1]["steps"][0]["digest"]

    driven = tmp_path / "driven"
    node = _declared(graph, driven)
    for index in range(items.command_list(node, driven)["count"]):
        pass_dir = Path(items.command_begin(node, driven, index)["pass_dir"])
        with mock.patch.object(refactory_dsh.run, "install_workspace_packages", lambda: None):
            for target, node_id, kind in (("loop_ops:record_item", "work", "FnNode"),
                                          ("loop_ops:retry_each_item_once", "check", "GateNode"),
                                          ("loop_ops:record_item", "work", "FnNode"),
                                          ("loop_ops:retry_each_item_once", "check", "GateNode"),
                                          ("loop_ops:noop", "next", "FnNode")):
                with mock.patch.dict("os.environ", {refactory_dsh.run.NODE_ENV: json.dumps(
                        {"id": node_id, "type": kind})}):
                    refactory_dsh.run.run_node(target, workdir=pass_dir, node_id=node_id)
        items.command_end(node, driven, index)
    driven_records = json.loads((driven / "facts.json").read_text())["item_scores"]
    # Each item's own time is on both; its value is each run's own.
    assert all("duration_s" in r for r in [*driven_records, *records])
    assert untimed(driven_records) == untimed(records)


def test_no_visit_is_kept_outside_a_data_pass(tmp_path, monkeypatch):
    """A run-level op (``report``, after the pass) is no item's: nothing is written."""
    import refactory_dsh.run

    monkeypatch.setattr(refactory_dsh.run, "install_workspace_packages", lambda: None)
    (tmp_path / CURRENT_ITEM).write_text("{}")  # left by a pass, as the commands do
    refactory_dsh.run.run_node("loop_ops:noop", workdir=tmp_path, node_id="report")
    assert not (tmp_path / items.EXCHANGES_SIDECAR).exists()


def test_an_op_visit_says_what_it_gave_and_whether_it_was_empty(tmp_path):
    (tmp_path / "out.txt").write_text("  \n")
    silent = items.op_visit(tmp_path, "op", {"signal": "", "list": [], "none": None}, ["out.txt"])
    assert silent["empty"] is True
    (tmp_path / "out.txt").write_text("found it")
    loud = items.op_visit(tmp_path, "op", {"signal": "x" * 2000}, ["out.txt", "missing.txt"])
    assert loud["empty"] is False and loud["digest"] != silent["digest"]
    assert loud["output"].endswith("chars]") and "[cut:" in loud["output"]
    assert len(loud["output"]) < items.STEP_PREVIEW_CHARS + 40
    assert items.op_visit(tmp_path, "op", 0)["empty"] is True, "no facts returned"
    wrote = items.op_visit(tmp_path, "op", {}, ["out.txt"])
    assert wrote["empty"] is False and "out.txt: found it" in wrote["output"], "a file it wrote"


def test_a_pass_that_begins_again_counts_its_time_from_then(tmp_path):
    """A resumed or retried item's pass begins again: its time starts over, so it never
    counts the time the run was stopped; the spine's end reuses the pass's stamp."""
    from refactory_dsh.items import ITEM_STARTED, item_duration, prepare_pass_dir

    pass_dir = prepare_pass_dir(tmp_path, "data", "i1", 0)
    (pass_dir / ITEM_STARTED).write_text("1000.000\n")
    assert prepare_pass_dir(tmp_path, "data", "i1", 0, starting=False) == pass_dir
    assert item_duration(pass_dir) > 10 ** 6
    prepare_pass_dir(tmp_path, "data", "i1", 0)
    assert item_duration(pass_dir) < 60


def test_a_spent_timeout_retry_is_still_a_harness_timeout_and_quoted_words_are_not():
    """Once a node's declared retry on timeout is spent, its error is the retry wrapper's
    (`node_retry.RetriesExhausted`): the item is still ``timeout`` when the last attempt
    went silent, from the exception or from either runtime's anchored line. The same words
    quoted mid-line (a reply, an op's message) are no timeout."""
    from refactory_dsh.items import error_kind
    from refactory_dsh.node_retry import RetriesExhausted

    spent = RetriesExhausted("judge timed out twice (after 2s, then 4s); its declared retry "
                             "is spent. Last error: model completion timed out after 4s",
                             kind="timeout", cause="timeout")
    assert error_kind(spent) == "timeout"
    walker = ("judge: RetriesExhausted: judge timed out twice (after 2s, then 4s); its declared "
              "retry is spent. Last error: model completion timed out after 4s of inactivity")
    spine = ("worker: judge timed out twice (after 2s, then 4s); its declared retry is spent. "
             "Last error: model completion timed out after 4s of inactivity")
    assert error_kind(RuntimeError(walker)) == error_kind(RuntimeError(spine)) == "timeout"
    quoted = ("parse: ValueError: reply said 'judge timed out twice. Last error: model "
              "completion timed out after 4s'")
    assert error_kind(RuntimeError(quoted)) == "RuntimeError"


def _capped_graph(cap: int = 1, evaluator: str = "loop_ops:always_reloop") -> nn.Graph:
    """A data pass whose gate always sends its op back, capped at ``cap`` reloops; past
    the cap the item goes on with its last attempt (``on_exhausted: continue``)."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="next",
                      task_ref="counting", writes=(CURRENT_ITEM,), produces=("item_scores",)))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item", reads=(CURRENT_ITEM,),
                      writes=("seen.json",), produces=("seen",)))
    graph.add(nn.Node("check", "gate", evaluator=evaluator,
                      max_iterations=cap, on_exhausted="continue"))
    graph.add(nn.Node("next", "op", call="loop_ops:noop"))
    graph.connect("work", "check")
    graph.connect("check", "work", condition="reloop")
    graph.connect("check", "next", condition="proceed")
    return graph


@pytest.mark.parametrize("evaluator", ["loop_ops:always_reloop",
                                       "loop_ops:always_reloop_capitalised"])
def test_both_runtimes_mark_the_reloop_a_gate_s_cap_refused(tmp_path, evaluator):
    """With a cap of 1 the gate answers reloop twice; the second is refused and the item
    goes on. Both runtimes' records say so (``exhausted``, with the cap), so no reader
    counts one more reloop than ran."""
    from unittest import mock

    import refactory_dsh.run

    _probe_task()
    graph = _capped_graph(evaluator=evaluator)
    walked = execute(graph, tmp_path / "walked")
    assert walked.exit_ok, walked.error
    said = "Reloop" if "capitalised" in evaluator else "reloop"
    expected = [("work", None, None), ("check", said, None), ("work", None, None),
                ("check", said, 1), ("next", None, None)]
    for record in walked.facts["item_scores"]:
        assert [(s["node"], s.get("verdict"), s.get("cap")) for s in record["steps"]] == expected
        assert [s.get("exhausted", False) for s in record["steps"]] == [
            False, False, False, True, False]

    driven = tmp_path / "driven"
    node = _declared(graph, driven)
    for index in range(items.command_list(node, driven)["count"]):
        pass_dir = Path(items.command_begin(node, driven, index)["pass_dir"])
        with mock.patch.object(refactory_dsh.run, "install_workspace_packages", lambda: None):
            for target, node_id, kind in (("loop_ops:record_item", "work", "FnNode"),
                                          (evaluator, "check", "GateNode"),
                                          ("loop_ops:record_item", "work", "FnNode"),
                                          (evaluator, "check", "GateNode"),
                                          ("loop_ops:noop", "next", "FnNode")):
                with mock.patch.dict("os.environ", {refactory_dsh.run.NODE_ENV: json.dumps(
                        {"id": node_id, "type": kind})}):
                    refactory_dsh.run.run_node(target, workdir=pass_dir, node_id=node_id)
        items.command_end(node, driven, index)
    driven_records = json.loads((driven / "facts.json").read_text())["item_scores"]
    assert untimed(driven_records) == untimed(walked.facts["item_scores"])


def test_a_reloop_within_the_cap_is_not_marked():
    reloop = {"verdicts": ["reloop"], "max_iterations": 2}
    first = {"node": "check", "kind": "gate", "verdict": "reloop"}
    assert not items.refused_at_cap([], first, reloop)
    assert not items.refused_at_cap([first], {**first}, reloop)
    assert items.refused_at_cap([first, first], {**first}, reloop)
    assert not items.refused_at_cap([first, first], {**first, "verdict": "proceed"}, reloop)
    assert not items.refused_at_cap([first, first], {**first, "node": "other"}, reloop)



def _nested_graph(inner_cap: int, outer_cap: int) -> nn.Graph:
    """work -> inner (always reloop to work) -> mid -> outer (always reloop to work)."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="next",
                      task_ref="counting", writes=(CURRENT_ITEM,), produces=("item_scores",)))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item", reads=(CURRENT_ITEM,),
                      writes=("seen.json",), produces=("seen",)))
    graph.add(nn.Node("inner", "gate", evaluator="loop_ops:always_reloop",
                      max_iterations=inner_cap, on_exhausted="continue"))
    graph.add(nn.Node("mid", "op", call="loop_ops:noop"))
    graph.add(nn.Node("outer", "gate", evaluator="loop_ops:always_reloop",
                      max_iterations=outer_cap, on_exhausted="continue"))
    graph.add(nn.Node("next", "op", call="loop_ops:noop"))
    graph.connect("work", "inner")
    graph.connect("inner", "work", condition="reloop")
    graph.connect("inner", "mid", condition="proceed")
    graph.connect("mid", "outer")
    graph.connect("outer", "work", condition="reloop")
    graph.connect("outer", "next", condition="proceed")
    return graph


@pytest.mark.parametrize("caps", [(1, 1), (2, 1), (1, 2)])
def test_nested_capped_loops_are_marked_alike_and_said_with_each_gate_s_reruns(tmp_path, caps):
    """Nested loops: the spine's runner, replayed over the walker's visits, marks the same
    refusals; the request says each refused verdict on its own and each gate's reruns
    (its accepted reloops) once, never the item's total on every group."""
    from refactory_dsh.nn.loops import loop_edges
    from refactory_dsh.optim.base import _verdicts

    _probe_task()
    graph = _nested_graph(*caps)
    walked = execute(graph, tmp_path / "walked")
    assert walked.exit_ok, walked.error
    steps = walked.facts["item_scores"][0]["steps"]
    declared = {gate: {"verdicts": sorted({c for g, _t, c in loop_edges(graph) if g == gate}),
                       "max_iterations": graph.nodes[gate].max_iterations}
                for gate in ("inner", "outer")}
    replay: list[dict] = []
    for step in steps:
        visit = {key: step[key] for key in ("node", "kind", "verdict") if key in step}
        if visit.get("kind") == "gate" and items.refused_at_cap(replay, visit,
                                                                 declared[visit["node"]]):
            items.mark_refused(visit, declared[visit["node"]]["max_iterations"])
        replay.append(visit)
    marks = lambda seq: [(s["node"], bool(s.get("exhausted"))) for s in seq  # noqa: E731
                         if s.get("kind") == "gate"]
    assert marks(replay) == marks(steps)
    record = {"steps": steps}
    for gate, cap in zip(("inner", "outer"), caps):
        visits = [s for s in steps if s.get("node") == gate]
        taken = sum(1 for s in visits if not s.get("exhausted"))
        refused = sum(1 for s in visits if s.get("exhausted"))
        said = _verdicts(record, gate)
        assert said.count(f"(refused: cap of {cap} reached)") == refused, said
        if refused:
            assert said.endswith(f"{taken} rerun{'' if taken == 1 else 's'} taken"), said


# ── a gold-feedback train item is scored on its first attempt ────────────────

def test_an_item_told_it_was_wrong_scores_its_first_attempt(tmp_path):
    """A pass the feedback channel told was wrong fails, whatever its grade after; its
    grade after the feedback is kept. A pass told nothing keeps its grade."""
    from refactory_dsh import feedback
    from refactory_dsh.task import VerifyResult

    right = VerifyResult(passed=True, score=1.0)
    plain = items.make_item_record("a", right, pass_dir=tmp_path)
    assert (plain["passed"], plain["score"]) == (True, 1.0) and "gold_feedback" not in plain
    feedback._count_told_wrong(tmp_path)
    feedback._count_told_wrong(tmp_path)
    told = items.make_item_record("a", right, pass_dir=tmp_path)
    assert (told["passed"], told["score"]) == (False, 0.0)
    assert told["gold_feedback"] == {"told_wrong": 2, "passed_after": True, "score_after": 1.0}
    assert told["fail_reason"] == "first attempt wrong (right after gold feedback)"
    wrong = items.make_item_record("a", VerifyResult(passed=False, score=0.0, details="x"),
                                   fail_reason="eval-mismatch: x", pass_dir=tmp_path)
    assert wrong["fail_reason"] == \
        "first attempt wrong (still wrong after gold feedback); eval-mismatch: x"


def test_a_pass_that_starts_again_forgets_its_earlier_feedback(tmp_path):
    """A retried or resumed item starts its pass again (``starting``): the earlier
    attempt's count goes. The spine's end (not starting) keeps it."""
    from refactory_dsh import feedback

    pass_dir = items.prepare_pass_dir(tmp_path, "data", "a", 0)
    feedback._count_told_wrong(pass_dir)
    items.prepare_pass_dir(tmp_path, "data", "a", 0, starting=False)
    assert feedback.told_wrong(pass_dir) == 1
    items.prepare_pass_dir(tmp_path, "data", "a", 0)
    assert feedback.told_wrong(pass_dir) == 0


@pytest.mark.parametrize("text", ["", "{not json", "[]", '{"told_wrong": "many"}', '{"told_wrong": 0}'])
def test_a_damaged_count_fails_closed(tmp_path, text):
    """A count file that is there but unreadable counts as told wrong once, so damage
    never gives an item back its grade after the feedback."""
    from refactory_dsh import feedback

    path = tmp_path / feedback.TOLD_WRONG
    path.parent.mkdir(parents=True)
    path.write_text(text)
    assert feedback.told_wrong(tmp_path) == 1


@pytest.mark.parametrize("value,counted", [
    ({"passed": False, "feedback": "cells"}, 1), ({"passed": True}, 0), (None, 0),
    ("wrong", 0), ({"passed": 0}, 0)])
def test_only_feedback_saying_wrong_is_counted(tmp_path, monkeypatch, value, counted):
    """The channel op counts a value that says the attempt is wrong (a mapping whose
    ``passed`` is ``False``), and only on a gold-feedback train pass."""
    from types import SimpleNamespace

    from refactory_dsh import feedback

    pass_dir = items.prepare_pass_dir(tmp_path, "data", "a", 0, task_ref="probe")
    monkeypatch.setattr(task_module, "gold_feedback_on", lambda workdir: True)
    instance = SimpleNamespace(id="a")
    probe = SimpleNamespace(instances=lambda **kw: [instance],
                            train_feedback=lambda inst, workdir, **kw: value)
    monkeypatch.setattr(task_module, "load_task", lambda ref: probe)
    ctx = SimpleNamespace(_declared_facts=("train_feedback",), workdir=pass_dir, node_id="g")
    assert feedback.train_feedback(ctx) == {"train_feedback": value}
    assert feedback.told_wrong(pass_dir) == counted
    monkeypatch.setattr(task_module, "gold_feedback_on", lambda workdir: False)
    feedback.train_feedback(ctx)
    assert feedback.told_wrong(pass_dir) == counted


def test_command_begin_strips_grader_fields(tmp_path):
    """command_begin must not leak grader-only fields into its return value.

    The spine stores the return value and hands it to the driver and subagent;
    grader fields (the item's answer) must stay hidden.
    """
    from refactory_dsh import task as task_module

    class GraderTask(task_module.Task):
        name = "grader_leak_check"
        grader_fields = ("answer", "solution")

        def instances(self):
            return [
                task_module.TaskInstance(
                    id="q1",
                    metadata={"prompt": "What is 2+2?", "answer": "4", "solution": "add them"},
                ),
            ]

        def setup(self, instance, workspace):
            pass

        def verify(self, instance, workspace):
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("grader_leak_check", GraderTask)

    node = _declared(_data_graph(task_ref="grader_leak_check"), tmp_path)
    result = items.command_begin(node, tmp_path, 0)

    assert "pass_dir" in result
    assert "id" in result
    assert result["id"] == "q1"
    assert result["prompt"] == "What is 2+2?"
    assert "answer" not in result, f"grader field 'answer' leaked: {result}"
    assert "solution" not in result, f"grader field 'solution' leaked: {result}"


def test_command_begin_strips_grader_fields_concurrent(tmp_path):
    """The concurrent begin path also strips grader fields."""
    from refactory_dsh import task as task_module

    class GraderConcTask(task_module.Task):
        name = "grader_conc_check"
        grader_fields = ("expected",)

        def instances(self):
            return [
                task_module.TaskInstance(id="c1", metadata={"input": "hi", "expected": "hello"}),
                task_module.TaskInstance(id="c2", metadata={"input": "bye", "expected": "goodbye"}),
            ]

        def setup(self, instance, workspace):
            pass

        def verify(self, instance, workspace):
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("grader_conc_check", GraderConcTask)

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        task_ref="grader_conc_check",
        writes=(CURRENT_ITEM,), produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:record_item",
        reads=(CURRENT_ITEM,), writes=("seen.json",), produces=("seen",),
    ))
    graph.connect("data", "work")
    node = _declared(graph, tmp_path)

    items.command_prepare(node, tmp_path, requested=2)
    result = items.command_begin(node, tmp_path, 0, concurrent=True)
    assert "expected" not in result, f"grader field 'expected' leaked in concurrent begin: {result}"
    assert "pass_dir" in result
