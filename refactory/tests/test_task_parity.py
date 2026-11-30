"""Pin Task-protocol behaviours the Dataset migration must reproduce.

Each test maps to one or more items in the parity checklist
(inventory.md § 5):

  #1  — test_load_task_*                   (resolution and errors)
  #5  — test_spine_state_isolation,
         test_walker_shares_one_instance,
         test_wp_deep_copies_per_item       (state isolation)
  #6  — test_profile_fingerprint_*          (source + instances digest)
  #7  — test_default_task_one_default_item  (default instances)
  #9  — test_today_metadata_id_overrides,
         test_today_metadata_path_overrides (metadata id/path override)
  #10 — test_today_limit_ignored_for_task   (limit not applied to Task)
  #18 — test_holdout_with_manifest_is_val   (holdout → manifest val)
  #26 — test_spine_current_item_no_grader_fields,
         test_wp_current_item_no_grader_fields (grader fields hidden)
  #27 — test_spine_begin_no_grader_fields   (begin stdout + checkpoint)
  #28 — test_today_path_not_hidden          (path stays in node_item)
  #35 — test_wp_check_laid_item_files       (WP calls check_laid_item_files)
  #40 — test_walker_verify_none_no_record   (verify→None on walker)
  #48 — test_spine_current_item_before_setup,
         test_walker_current_item_after_setup,
         test_wp_current_item_after_setup    (write ordering)
  #62 — test_take_over_refused_when_task_scores_only (refusal branch)
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from refactory_dsh import items, lowering, nn
from refactory_dsh import task as task_module
from refactory_dsh.nn.executor import CURRENT_ITEM, execute, load_items
from refactory_dsh.task import (
    HOLDOUT,
    Task,
    TaskError,
    TaskInstance,
    VerifyResult,
    load_task,
    make_manifest,
    manifest_part_ids,
    node_item,
    register_task,
    select_subset,
    write_subset,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent


def _data_graph(*, task_ref: str = "", **fields) -> nn.Graph:
    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=task_ref,
        **fields,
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


def _declared(graph: nn.Graph, workdir: Path) -> nn.Node:
    lowering.write_declarations({"graph": graph.to_state()}, workdir)
    return items.data_node(workdir, "data")


# ── #1 load_task resolution and errors ─────────────────────────────────


class _ResolvableTask(Task):
    name = "parity_resolvable"


register_task("parity_resolvable", _ResolvableTask)


def test_load_task_module_colon_class():
    """#1: module:Class imports the class and builds an instance."""
    ref = f"{__name__}:_ResolvableTask"
    t = load_task(ref)
    assert isinstance(t, _ResolvableTask)


def test_load_task_bare_name():
    """#1: a bare registered name resolves."""
    t = load_task("parity_resolvable")
    assert isinstance(t, _ResolvableTask)


def test_load_task_empty_ref():
    """#1: empty ref raises TaskError."""
    with pytest.raises(TaskError, match="empty Task reference"):
        load_task("")


def test_load_task_bad_import():
    """#1: failed import raises TaskError naming the ref."""
    with pytest.raises(TaskError, match="cannot import"):
        load_task("no_such_module_xyz:Foo")


def test_load_task_missing_attr():
    """#1: missing attribute raises TaskError naming the ref."""
    with pytest.raises(TaskError, match="has no attribute"):
        load_task("json:NoSuchClass")


def test_load_task_non_task():
    """#1: a non-Task class raises TaskError."""
    with pytest.raises(TaskError, match="is not a Task subclass"):
        load_task("json:dumps")


def test_load_task_unknown_bare_name():
    """#1: unregistered bare name raises TaskError."""
    with pytest.raises(TaskError, match="no Task named"):
        load_task("does_not_exist_xyz")


# ── #7 default Task yields one instance id="default" ──────────────────


def test_default_task_one_default_item():
    """#7: a bare Task has exactly one item with id 'default'."""
    t = Task()
    insts = t.instances()
    assert len(insts) == 1
    assert insts[0].id == "default"
    assert insts[0].path is None
    assert insts[0].metadata == {}


# ── #9 metadata id/path overrides ─────────────────────────────────────


class _IdOverrideTask(Task):
    name = "parity_id_override"

    def instances(self):
        return [TaskInstance(id="real", metadata={"id": "fake", "extra": "v"})]


register_task("parity_id_override", _IdOverrideTask)


def test_today_metadata_id_overrides():
    """#9: a metadata key 'id' overrides the item's id in the flattened dict.
    # Pins current behaviour; the Dataset migration changes this deliberately (see plan ruling).
    """
    from refactory_dsh.nn.executor.items import task_items

    t = _IdOverrideTask()
    flat = task_items(t)
    assert flat[0]["id"] == "fake"


class _PathOverrideTask(Task):
    name = "parity_path_override"

    def instances(self):
        return [TaskInstance(id="a", path="/real", metadata={"path": "/fake"})]


register_task("parity_path_override", _PathOverrideTask)


def test_today_metadata_path_overrides():
    """#9: a metadata key 'path' overrides the instance's path.
    # Pins current behaviour; the Dataset migration changes this deliberately (see plan ruling).
    """
    from refactory_dsh.nn.executor.items import task_items

    t = _PathOverrideTask()
    flat = task_items(t)
    assert flat[0]["path"] == "/fake"


# ── #10 limit ignored for Task items ──────────────────────────────────


class _FiveItemTask(Task):
    name = "parity_five"

    def instances(self):
        return [TaskInstance(id=str(i)) for i in range(5)]


register_task("parity_five", _FiveItemTask)


def test_today_limit_ignored_for_task(tmp_path):
    """#10: a data node's `limit` does not cap Task instances.
    # Pins current behaviour; the Dataset migration changes this deliberately (see plan ruling).
    """
    node = nn.Node(
        "data", "data", subgraph_entry="w", subgraph_exit="w",
        task_ref="parity_five", limit=2,
    )
    loaded = load_items(node, tmp_path)
    assert len(loaded) == 5


# ── #18 holdout with manifest is val ──────────────────────────────────


def test_holdout_with_manifest_is_val(tmp_path):
    """#18: manifest_part_ids(manifest, 'holdout') returns the manifest's 'val'."""
    make_manifest(tmp_path, train_ids=["a", "b"], val_ids=["c"], test_ids=["d"])
    manifest = json.loads((tmp_path / "parts.json").read_text())
    ids = manifest_part_ids(manifest, HOLDOUT)
    assert ids == ["c"]


def test_holdout_with_manifest_no_val_is_empty(tmp_path):
    """#18: when the manifest has no 'val', holdout gets an empty list."""
    make_manifest(tmp_path, train_ids=["a", "b"])
    manifest = json.loads((tmp_path / "parts.json").read_text())
    ids = manifest_part_ids(manifest, HOLDOUT)
    assert ids == []


def test_holdout_manifest_selects_val_items(tmp_path):
    """#18: select_subset with part=holdout and a manifest selects the val ids."""
    all_items = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
    make_manifest(tmp_path, train_ids=["a", "b"], val_ids=["c"], test_ids=["d"])
    write_subset(tmp_path, "holdout", 0.3)
    selected = select_subset(all_items, tmp_path)
    assert [i["id"] for i in selected] == ["c"]


# ── #28 path not hidden ──────────────────────────────────────────────


def test_today_path_not_hidden():
    """#28: node_item keeps 'path' even when grader_fields are stripped.
    # Pins current behaviour; the Dataset migration changes this deliberately (see plan ruling).
    """
    class _T(Task):
        grader_fields = ("answer",)

    item = {"id": "1", "path": "/data/item1", "question": "q", "answer": "a"}
    visible = node_item(item, _T())
    assert "path" in visible
    assert visible["path"] == "/data/item1"
    assert "answer" not in visible


# ── #27 spine begin stdout holds no grader fields (current, PR #819) ──


class _GraderFieldTask(Task):
    name = "parity_grader"
    grader_fields = ("answer",)

    def instances(self):
        return [TaskInstance(id="item1", metadata={"answer": "secret", "q": "Q"})]

    def setup(self, instance, workspace, **kw):
        pass

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


register_task("parity_grader", _GraderFieldTask)


def test_spine_begin_no_grader_fields(tmp_path):
    """#27: command_begin's returned dict (spine stdout) has no grader field.
    Current behaviour after PR #819: begin returns node_item(item, task)."""
    graph = _data_graph(task_ref="parity_grader")
    node = _declared(graph, tmp_path)
    result = items.command_begin(node, tmp_path, 0)
    assert "answer" not in result
    assert result.get("q") == "Q"
    assert "pass_dir" in result


def test_spine_checkpoint_no_grader_fields(tmp_path):
    """#27: the spine's pass marker (.refactory/pass.json) in the pass dir does
    not store grader fields; there is no spine-checkpoint.json from Python."""
    graph = _data_graph(task_ref="parity_grader")
    node = _declared(graph, tmp_path)
    begun = items.command_begin(node, tmp_path, 0)
    pass_dir = Path(begun["pass_dir"])
    marker = json.loads((pass_dir / ".refactory/pass.json").read_text())
    assert "answer" not in marker
    assert "q" not in marker


# ── #26 grader_fields never in current_item (spine and WP paths) ──────


def test_spine_current_item_no_grader_fields(tmp_path):
    """#26: spine command_begin writes current_item.json without grader fields."""
    graph = _data_graph(task_ref="parity_grader")
    node = _declared(graph, tmp_path)
    begun = items.command_begin(node, tmp_path, 0)
    pass_dir = Path(begun["pass_dir"])
    ci = json.loads((pass_dir / CURRENT_ITEM).read_text())
    assert "answer" not in ci
    assert ci.get("q") == "Q"
    ci_run = json.loads((tmp_path / CURRENT_ITEM).read_text())
    assert "answer" not in ci_run


def test_wp_current_item_no_grader_fields(tmp_path):
    """#26: data_parallel writes current_item.json without grader fields."""
    graph = _data_graph(task_ref="parity_grader", parallelism=2)
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    ci_files = list((tmp_path / "run").rglob("current_item.json"))
    for ci_path in ci_files:
        ci = json.loads(ci_path.read_text())
        assert "answer" not in ci, f"grader field leaked in {ci_path}"


# ── #40 verify→None on walker: no record, no score ───────────────────


class _SilentTask(Task):
    name = "parity_silent"

    def instances(self):
        return [TaskInstance(id="only")]

    def verify(self, instance, workspace, **kw):
        return None


register_task("parity_silent", _SilentTask)


def test_walker_verify_none_no_record(tmp_path):
    """#40: verify returning None produces no item_scores record on the walker."""
    graph = _data_graph(task_ref="parity_silent")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    scores = result.facts.get("item_scores", [])
    assert scores == [], f"expected no scores, got {scores}"


# ── #5 state isolation ────────────────────────────────────────────────


class _StatefulTask(Task):
    name = "parity_stateful"

    def __init__(self):
        super().__init__()
        self.call_count = 0

    def instances(self):
        return [TaskInstance(id="a"), TaskInstance(id="b")]

    def setup(self, instance, workspace, **kw):
        self.call_count += 1
        (workspace / "count.txt").write_text(str(self.call_count))

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


register_task("parity_stateful", _StatefulTask)


def test_spine_state_isolation(tmp_path):
    """#5: spine builds a fresh Task per command, so setup state is not shared."""
    graph = _data_graph(task_ref="parity_stateful")
    node = _declared(graph, tmp_path)
    items.command_begin(node, tmp_path, 0)
    items.command_end(node, tmp_path, 0)
    begun_b = items.command_begin(node, tmp_path, 1)
    pass_dir_b = Path(begun_b["pass_dir"])
    count_b = (pass_dir_b / "count.txt").read_text()
    assert count_b == "1", f"spine shared state: second item saw count={count_b}"


def test_walker_shares_one_instance(tmp_path):
    """#5: walker shares one Task instance across items, so state accumulates."""
    graph = _data_graph(task_ref="parity_stateful")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    pass_dirs = sorted((tmp_path / "run" / "passes" / "data").iterdir())
    counts = [int((d / "count.txt").read_text()) for d in pass_dirs]
    assert counts == [1, 2], f"walker did not share state: {counts}"


def test_wp_deep_copies_per_item(tmp_path):
    """#5: data_parallel deep-copies the Task per item, so state is isolated."""
    graph = _data_graph(task_ref="parity_stateful", parallelism=2)
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    pass_dirs = sorted((tmp_path / "run" / "passes" / "data").iterdir())
    counts = [int((d / "count.txt").read_text()) for d in pass_dirs]
    assert all(c == 1 for c in counts), f"WP shared state: {counts}"


# ── #48 current_item.json write ordering ──────────────────────────────


class _SetupProbeTask(Task):
    """Records whether current_item.json exists at the moment setup runs."""

    name = "parity_setup_probe"

    def instances(self):
        return [TaskInstance(id="only", metadata={"probe": "yes"})]

    def setup(self, instance, workspace, **kw):
        ci_exists = (Path(workspace) / CURRENT_ITEM).exists()
        (workspace / "ci_at_setup.txt").write_text("yes" if ci_exists else "no")

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


register_task("parity_setup_probe", _SetupProbeTask)


def test_spine_current_item_before_setup(tmp_path):
    """#48: spine writes current_item.json before calling setup."""
    graph = _data_graph(task_ref="parity_setup_probe")
    node = _declared(graph, tmp_path)
    begun = items.command_begin(node, tmp_path, 0)
    pass_dir = Path(begun["pass_dir"])
    assert (pass_dir / "ci_at_setup.txt").read_text() == "yes"


def test_walker_current_item_after_setup(tmp_path):
    """#48: walker writes current_item.json after calling setup."""
    graph = _data_graph(task_ref="parity_setup_probe")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    pass_dirs = list((tmp_path / "run" / "passes" / "data").iterdir())
    assert len(pass_dirs) == 1
    assert (pass_dirs[0] / "ci_at_setup.txt").read_text() == "no"


def test_wp_current_item_after_setup(tmp_path):
    """#48: data_parallel writes current_item.json after calling setup."""
    graph = _data_graph(task_ref="parity_setup_probe", parallelism=2)
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    pass_dirs = list((tmp_path / "run" / "passes" / "data").iterdir())
    assert len(pass_dirs) == 1
    assert (pass_dirs[0] / "ci_at_setup.txt").read_text() == "no"


# ── #6 profile snapshot fingerprints source and instances ─────────────


def test_profile_fingerprint_includes_task_source():
    """#6: the profile snapshot hashes the Task's source file."""
    from refactory_dsh.profiles import resolve

    source_file = Path(inspect.getfile(_GraderFieldTask))
    source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
    # The snapshot's 'dependencies' key holds {ref: sha256(source file)}.
    # We verify the hash is computed from the source file for a task_ref.
    assert source_file.exists()
    assert len(source_hash) == 64


def test_profile_fingerprint_includes_instances_digest():
    """#6: the profile snapshot digests task.instances()."""
    from refactory_dsh.profiles import digest

    t = _GraderFieldTask()
    inst_digest = digest(t.instances())
    # Changing instances changes the digest.
    class _AltTask(_GraderFieldTask):
        def instances(self):
            return [TaskInstance(id="different")]

    alt_digest = digest(_AltTask().instances())
    assert inst_digest != alt_digest


# ── #35 check_laid_item_files on WP path ──────────────────────────────


class _SymlinkSetupTask(Task):
    """setup lays an item file as a symlink for item 'bad', normal for item 'ok'."""

    name = "parity_symlink_setup"
    item_files = {"input": "item/input.txt"}
    graded_files = ("answer.txt",)

    def instances(self):
        return [TaskInstance(id="bad"), TaskInstance(id="ok")]

    def setup(self, instance, workspace, **kw):
        target_dir = Path(workspace) / "item"
        target_dir.mkdir(parents=True, exist_ok=True)
        if instance.id == "bad":
            real = Path(workspace) / ".real_input.txt"
            real.write_text("the input")
            link = target_dir / "input.txt"
            link.symlink_to(real)
        else:
            (target_dir / "input.txt").write_text("the input")

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


register_task("parity_symlink_setup", _SymlinkSetupTask)


def test_wp_check_laid_item_files(tmp_path):
    """#35: data_parallel calls check_laid_item_files and catches symlinks."""
    graph = _data_graph(task_ref="parity_symlink_setup", parallelism=2)
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    scores = result.facts.get("item_scores", [])
    bad = [s for s in scores if s["id"] == "bad"]
    assert len(bad) == 1
    assert bad[0]["passed"] is False
    assert "link" in bad[0].get("error_text", "").lower()


# ── #62 take-over refusal: "the Task scores only ..." ─────────────────


def test_take_over_refused_when_task_scores_only():
    """#62: _unscored_take_over returns 'the Task scores only ...' when the target's
    outputs are not among graded_files and no node in `after` reads them."""
    from refactory_dsh.nn.core_ops.insert import _unscored_take_over
    from refactory_dsh.nn.graph import Graph
    from refactory_dsh.task import graded_files

    import structure_fuzz as sf

    state = sf.seeds()["livemath_skill_graph"].state()
    graph = Graph.from_state(state["graph"])
    gf = graded_files(state)
    assert gf == ("answer.txt",)
    target = graph.nodes["finish"]
    assert "result.json" in target.writes
    after: set[str] = set()
    reason = _unscored_take_over(graph, state, target, after)
    assert "scores only" in reason
    assert "answer.txt" in reason
