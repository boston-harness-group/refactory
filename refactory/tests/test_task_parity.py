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
  #18 — test_holdout_selects_val_items      (holdout → manifest val)
  #26 — test_spine_current_item_no_grader_fields,
         test_wp_current_item_no_grader_fields (grader fields hidden)
  #27 — test_spine_begin_no_grader_fields   (begin stdout; TS spine stores
         stdout as its checkpoint, so pinning stdout covers #27)
  #28 — test_today_path_not_hidden          (path stays in current_item)
  #35 — test_wp_check_laid_item_files       (WP calls check_laid_item_files)
  #40 — test_walker_verify_none_no_record   (verify→None on walker)
  #48 — test_spine_current_item_before_setup,
         test_walker_current_item_after_setup,
         test_wp_current_item_after_setup    (write ordering)
  #62 — test_take_over_refused_when_task_scores_only (refusal branch)
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from pathlib import Path

import pytest

from refactory_dsh import items, lowering, nn, profiles
from refactory_dsh import task as task_module
from refactory_dsh import tasks as tasks_module
from refactory_dsh.nn.executor import CURRENT_ITEM, execute, load_items
from refactory_dsh.task import (
    Task,
    TaskError,
    TaskInstance,
    VerifyResult,
    load_task,
    make_manifest,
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


def _patch_registry(monkeypatch, mode_class):
    """Patch registry.resolve to return *mode_class* without importing test_parts."""
    import refactory_dsh.registry as registry

    class _FakePackage:
        name = "fake"
        description = ""

        def mode(self, name):
            return mode_class

    monkeypatch.setattr(
        registry, "resolve",
        lambda project, identifier: (_FakePackage(), mode_class),
    )


# ---------------------------------------------------------------------------
# Task classes
# ---------------------------------------------------------------------------


class _ResolvableTask(Task):
    name = "parity_resolvable"


class _BareTask(Task):
    """A Task with no custom instances — inherits the default single item."""

    name = "parity_bare"

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _IdOverrideTask(Task):
    name = "parity_id_override"

    def instances(self):
        return [TaskInstance(id="real", metadata={"id": "fake", "extra": "v"})]

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _PathOverrideTask(Task):
    name = "parity_path_override"

    def instances(self):
        return [TaskInstance(id="a", path="/real", metadata={"path": "/fake"})]

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _FiveItemTask(Task):
    name = "parity_five"

    def instances(self):
        return [TaskInstance(id=str(i)) for i in range(5)]


class _HoldoutTask(Task):
    name = "parity_holdout"

    def instances(self):
        return [TaskInstance(id=x) for x in ("a", "b", "c", "d")]

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _GraderFieldTask(Task):
    name = "parity_grader"
    grader_fields = ("answer",)

    def instances(self):
        return [
            TaskInstance(id="item1", path="/data/item1",
                         metadata={"answer": "secret", "q": "Q"}),
            TaskInstance(id="item2", path="/data/item2",
                         metadata={"answer": "secret2", "q": "Q2"}),
        ]

    def setup(self, instance, workspace, **kw):
        pass

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _AltMetadataTask(Task):
    """Same shape as _GraderFieldTask, different metadata for fingerprint testing."""

    grader_fields = ("answer",)

    def instances(self):
        return [
            TaskInstance(id="item1", path="/data/item1",
                         metadata={"answer": "CHANGED", "q": "Q"}),
            TaskInstance(id="item2", path="/data/item2",
                         metadata={"answer": "secret2", "q": "Q2"}),
        ]


class _SilentTask(Task):
    name = "parity_silent"

    def instances(self):
        return [TaskInstance(id="only")]

    def verify(self, instance, workspace, **kw):
        return None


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


class _SetupProbeTask(Task):
    """Records whether current_item.json exists at the moment setup runs."""

    name = "parity_setup_probe"

    def instances(self):
        return [
            TaskInstance(id="probe1", metadata={"probe": "yes"}),
            TaskInstance(id="probe2", metadata={"probe": "yes"}),
        ]

    def setup(self, instance, workspace, **kw):
        ci_exists = (Path(workspace) / CURRENT_ITEM).exists()
        (workspace / "ci_at_setup.txt").write_text("yes" if ci_exists else "no")

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _SymlinkSetupTask(Task):
    """setup lays an item file as a symlink, hard link, or regular file."""

    name = "parity_symlink_setup"
    item_files = {"input": "item/input.txt"}
    graded_files = ("answer.txt",)

    def instances(self):
        return [
            TaskInstance(id="bad"),
            TaskInstance(id="hardlink"),
            TaskInstance(id="ok"),
        ]

    def setup(self, instance, workspace, **kw):
        target_dir = Path(workspace) / "item"
        target_dir.mkdir(parents=True, exist_ok=True)
        if instance.id == "bad":
            real = Path(workspace) / ".real_input.txt"
            real.write_text("the input")
            (target_dir / "input.txt").symlink_to(real)
        elif instance.id == "hardlink":
            real = Path(workspace) / ".real_input.txt"
            real.write_text("the input")
            os.link(real, target_dir / "input.txt")
        else:
            (target_dir / "input.txt").write_text("the input")

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _ScoredOpTask(Task):
    """Task declaring graded_files for the #62 take-over refusal test."""

    graded_files = ("answer.txt",)

    def instances(self):
        return [TaskInstance(id="a")]


# ── New-API (Dataset + Scorer) test tasks ─────────────────────────────


class _NewFiveDataset(tasks_module.Dataset):
    inputs = ()

    def __len__(self) -> int:
        return 5

    def __getitem__(self, i: int) -> dict:
        return {"id": str(i)}


class _NewFiveTask(tasks_module.Task):
    name = "parity_new_five"
    grader_fields: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__(_NewFiveDataset())


class _NewPathDataset(tasks_module.Dataset):
    inputs = ("q",)

    def __len__(self) -> int:
        return 2

    def __getitem__(self, i: int) -> dict:
        return [
            {"id": "item1", "path": "/data/item1", "answer": "secret", "q": "Q"},
            {"id": "item2", "path": "/data/item2", "answer": "secret2", "q": "Q2"},
        ][i]


class _NewPathTask(tasks_module.Task):
    name = "parity_new_path"

    def __init__(self) -> None:
        super().__init__(_NewPathDataset())

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


class _NewIdDataset(tasks_module.Dataset):
    inputs = ("extra",)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, i: int) -> dict:
        return {"id": "real", "extra": "v"}


class _NewIdTask(tasks_module.Task):
    name = "parity_new_id"
    grader_fields: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__(_NewIdDataset())

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


# ---------------------------------------------------------------------------
# Autouse fixture — no module-level register_task
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _register_parity_tasks(monkeypatch):
    """Register parity test Tasks via monkeypatch so TASKS is restored after each test."""
    for name, cls in [
        ("parity_resolvable", _ResolvableTask),
        ("parity_bare", _BareTask),
        ("parity_id_override", _IdOverrideTask),
        ("parity_path_override", _PathOverrideTask),
        ("parity_five", _FiveItemTask),
        ("parity_holdout", _HoldoutTask),
        ("parity_grader", _GraderFieldTask),
        ("parity_silent", _SilentTask),
        ("parity_stateful", _StatefulTask),
        ("parity_setup_probe", _SetupProbeTask),
        ("parity_symlink_setup", _SymlinkSetupTask),
        ("parity_new_five", _NewFiveTask),
        ("parity_new_path", _NewPathTask),
        ("parity_new_id", _NewIdTask),
    ]:
        monkeypatch.setitem(task_module.TASKS, name, cls)


# ── #1 load_task resolution and errors ─────────────────────────────────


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
    ref = "no_such_module_xyz:Foo"
    with pytest.raises(TaskError, match=re.escape(repr(ref))):
        load_task(ref)


def test_load_task_missing_attr():
    """#1: missing attribute raises TaskError naming the ref."""
    ref = "json:NoSuchClass"
    with pytest.raises(TaskError, match=re.escape(repr(ref))):
        load_task(ref)


def test_load_task_non_task():
    """#1: a non-Task class raises TaskError."""
    ref = "json:dumps"
    with pytest.raises(TaskError, match=re.escape(repr(ref))):
        load_task(ref)


def test_load_task_unknown_bare_name():
    """#1: unregistered bare name raises TaskError."""
    ref = "does_not_exist_xyz"
    with pytest.raises(TaskError, match=re.escape(repr(ref))):
        load_task(ref)


# ── #7 default Task yields one instance id="default" ──────────────────


def test_default_task_one_default_item(tmp_path):
    """#7: a data node bound to a bare Task subclass yields one item with id 'default'."""
    graph = _data_graph(task_ref="parity_bare")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    scores = result.facts.get("item_scores", [])
    assert len(scores) == 1
    assert scores[0]["id"] == "default"


# ── #9 metadata id/path overrides ─────────────────────────────────────


def test_today_metadata_id_overrides(tmp_path):
    """#9: metadata 'id' overrides the item's id as seen in item_scores and
    current_item.json (walker + spine)."""
    graph = _data_graph(task_ref="parity_id_override")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    scores = result.facts.get("item_scores", [])
    assert len(scores) == 1
    assert scores[0]["id"] == "fake"

    graph_s = _data_graph(task_ref="parity_id_override")
    node = _declared(graph_s, tmp_path / "spine")
    begun = items.command_begin(node, tmp_path / "spine", 0)
    ci = json.loads((Path(begun["pass_dir"]) / CURRENT_ITEM).read_text())
    assert ci["id"] == "fake"


def test_today_metadata_path_overrides(tmp_path):
    """#9: metadata 'path' overrides the instance's path as seen in item_scores and
    current_item.json (walker + spine)."""
    graph = _data_graph(task_ref="parity_path_override")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    ci_files = list((tmp_path / "run").rglob("current_item.json"))
    assert len(ci_files) > 0
    ci = json.loads(ci_files[0].read_text())
    assert ci["path"] == "/fake"

    graph_s = _data_graph(task_ref="parity_path_override")
    node = _declared(graph_s, tmp_path / "spine")
    begun = items.command_begin(node, tmp_path / "spine", 0)
    ci_s = json.loads((Path(begun["pass_dir"]) / CURRENT_ITEM).read_text())
    assert ci_s["path"] == "/fake"


# ── #10 limit ignored for Task items ──────────────────────────────────


def test_today_limit_ignored_for_task(tmp_path):
    """#10: a data node's `limit` does not cap Task instances."""
    graph = _data_graph(task_ref="parity_five", limit=2)
    node = _declared(graph, tmp_path)
    loaded = load_items(node, tmp_path)
    assert len(loaded) == 5


def test_today_limit_applied_for_override_items(tmp_path):
    """#10: limit IS applied when items come from the run-dir items.json override."""
    source = tmp_path / "items_source"
    source.mkdir()
    for i in range(5):
        (source / f"item_{i}").mkdir()

    run_dir = tmp_path / "run"
    graph = _data_graph(task_ref="parity_five", limit=2)
    _declared(graph, run_dir)
    (run_dir / "items.json").write_text(json.dumps({
        "data": {"source_path": str(source), "source_format": "directory"},
    }))
    loaded = load_items(items.data_node(run_dir, "data"), run_dir)
    assert len(loaded) == 2


# ── #18 holdout with manifest is val ──────────────────────────────────


def test_holdout_selects_val_items(tmp_path):
    """#18: load_items with parts.json (holdout) selects the manifest's val ids."""
    make_manifest(tmp_path, train_ids=["a", "b"], val_ids=["c"], test_ids=["d"])
    write_subset(tmp_path, "holdout", 0.3)
    graph = _data_graph(task_ref="parity_holdout")
    _declared(graph, tmp_path)
    loaded = load_items(items.data_node(tmp_path, "data"), tmp_path)
    assert [item["id"] for item in loaded] == ["c"]


def test_holdout_no_val_is_empty(tmp_path):
    """#18: when the manifest has no 'val', holdout selects nothing."""
    make_manifest(tmp_path, train_ids=["a", "b"])
    write_subset(tmp_path, "holdout", 0.3)
    graph = _data_graph(task_ref="parity_holdout")
    _declared(graph, tmp_path)
    loaded = load_items(items.data_node(tmp_path, "data"), tmp_path)
    assert loaded == []


# ── #28 path not hidden ──────────────────────────────────────────────


def test_today_path_not_hidden(tmp_path):
    """#28: path stays in current_item.json even when grader_fields are stripped
    (spine, walker and WP)."""
    graph_s = _data_graph(task_ref="parity_grader")
    node = _declared(graph_s, tmp_path / "spine")
    begun = items.command_begin(node, tmp_path / "spine", 0)
    ci = json.loads((Path(begun["pass_dir"]) / CURRENT_ITEM).read_text())
    assert ci["path"] == "/data/item1"
    assert "answer" not in ci

    graph_w = _data_graph(task_ref="parity_grader")
    result_w = execute(graph_w, tmp_path / "walk", max_steps=200)
    assert result_w.exit_ok, result_w.error
    walk_files = list((tmp_path / "walk").rglob("current_item.json"))
    assert len(walk_files) > 0
    for cp in walk_files:
        ci_w = json.loads(cp.read_text())
        assert "path" in ci_w
        assert "answer" not in ci_w

    graph_wp = _data_graph(task_ref="parity_grader", parallelism=2)
    result_wp = execute(graph_wp, tmp_path / "wp", max_steps=200)
    assert result_wp.exit_ok, result_wp.error
    assert result_wp.facts.get("data_parallelism_effective") is None, "fell back to serial"
    ci_wp = list((tmp_path / "wp").rglob("current_item.json"))
    assert len(ci_wp) > 0
    for cp in ci_wp:
        ci_wp_data = json.loads(cp.read_text())
        assert "path" in ci_wp_data
        assert "answer" not in ci_wp_data


# ── #27 spine begin stdout holds no grader fields (current, PR #819) ──


def test_spine_begin_no_grader_fields(tmp_path):
    """#27: command_begin's returned dict (spine stdout) has no grader field.
    The TS spine stores begin's stdout as its checkpoint, so pinning stdout covers #27."""
    graph = _data_graph(task_ref="parity_grader")
    node = _declared(graph, tmp_path)
    result = items.command_begin(node, tmp_path, 0)
    assert "answer" not in result
    assert result.get("q") == "Q"
    assert "pass_dir" in result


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
    assert result.facts.get("data_parallelism_effective") is None, "fell back to serial"
    ci_files = list((tmp_path / "run").rglob("current_item.json"))
    assert len(ci_files) > 0, "no current_item.json written"
    for ci_path in ci_files:
        ci = json.loads(ci_path.read_text())
        assert "answer" not in ci, f"grader field leaked in {ci_path}"


# ── #40 verify→None on walker: no record, no score ───────────────────


def test_walker_verify_none_no_record(tmp_path):
    """#40: verify returning None produces no item_scores record on the walker."""
    graph = _data_graph(task_ref="parity_silent")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    pass_dirs = list((tmp_path / "run" / "passes" / "data").iterdir())
    assert len(pass_dirs) == 1, "the item did not run"
    assert (pass_dirs[0] / "seen.json").exists(), "work node did not write its output"
    scores = result.facts.get("item_scores", [])
    assert scores == [], f"expected no scores, got {scores}"


# ── #5 state isolation ────────────────────────────────────────────────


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
    assert result.facts.get("data_parallelism_effective") is None, "fell back to serial"
    pass_dirs = sorted((tmp_path / "run" / "passes" / "data").iterdir())
    assert len(pass_dirs) == 2
    counts = [int((d / "count.txt").read_text()) for d in pass_dirs]
    assert all(c == 1 for c in counts), f"WP shared state: {counts}"


# ── #48 current_item.json write ordering ──────────────────────────────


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
    pass_dirs = sorted((tmp_path / "run" / "passes" / "data").iterdir())
    assert len(pass_dirs) == 2
    for pd in pass_dirs:
        assert (pd / "ci_at_setup.txt").read_text() == "no"


def test_wp_current_item_after_setup(tmp_path):
    """#48: data_parallel writes current_item.json after calling setup."""
    graph = _data_graph(task_ref="parity_setup_probe", parallelism=2)
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    assert result.facts.get("data_parallelism_effective") is None, "fell back to serial"
    pass_dirs = sorted((tmp_path / "run" / "passes" / "data").iterdir())
    assert len(pass_dirs) == 2
    for pd in pass_dirs:
        assert (pd / "ci_at_setup.txt").read_text() == "no"


# ── #6 profile snapshot fingerprints source and instances ─────────────


def _fp_mode_class(task_ref: str):
    """Build a minimal Mode whose graph references *task_ref*."""

    class _FPMode(nn.Mode):
        name = "fp_mode"

        def build(self):
            return _data_graph(task_ref=task_ref)

    return _FPMode


def _resolve_fingerprint(tmp_path, monkeypatch, task_ref):
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    _patch_registry(monkeypatch, _fp_mode_class(task_ref))
    return profiles.resolve(
        tmp_path, "fp_mode/probe",
        validate_settings=False,
        overrides={"optimizer": "random"},
    )


def test_profile_fingerprint_includes_task_source(tmp_path, monkeypatch):
    """#6: profiles.resolve hashes the Task's source into dependencies."""
    task_ref = f"{__name__}:_GraderFieldTask"
    resolved = _resolve_fingerprint(tmp_path, monkeypatch, task_ref)
    ec = resolved["evaluation_context"]
    dep_hash = ec["dependencies"][task_ref]
    expected = hashlib.sha256(
        Path(inspect.getfile(_GraderFieldTask)).read_bytes(),
    ).hexdigest()
    assert dep_hash == expected


def test_profile_fingerprint_includes_instances_digest(tmp_path, monkeypatch):
    """#6: profiles.resolve digests task.instances() into inputs."""
    task_ref = f"{__name__}:_GraderFieldTask"
    resolved = _resolve_fingerprint(tmp_path, monkeypatch, task_ref)
    ec = resolved["evaluation_context"]
    input_key = f"task:{task_ref}"
    assert input_key in ec["inputs"]
    expected = profiles.digest(_GraderFieldTask().instances())
    assert ec["inputs"][input_key] == expected


def test_profile_fingerprint_metadata_changes_digest(tmp_path, monkeypatch):
    """#6: two Tasks differing only in an instance's metadata give different inputs
    from profiles.resolve."""
    ref_a = f"{__name__}:_GraderFieldTask"
    ref_b = f"{__name__}:_AltMetadataTask"
    resolved_a = _resolve_fingerprint(tmp_path / "a", monkeypatch, ref_a)
    resolved_b = _resolve_fingerprint(tmp_path / "b", monkeypatch, ref_b)
    input_a = resolved_a["evaluation_context"]["inputs"][f"task:{ref_a}"]
    input_b = resolved_b["evaluation_context"]["inputs"][f"task:{ref_b}"]
    assert input_a != input_b


# ── #35 check_laid_item_files on WP path ──────────────────────────────


def test_wp_check_laid_item_files(tmp_path):
    """#35: data_parallel calls check_laid_item_files and catches symlinks and hard links."""
    graph = _data_graph(task_ref="parity_symlink_setup", parallelism=2)
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    assert result.facts.get("data_parallelism_effective") is None, "fell back to serial"
    scores = result.facts.get("item_scores", [])
    bad = [s for s in scores if s["id"] == "bad"]
    assert len(bad) == 1
    assert bad[0]["passed"] is False
    assert "link" in bad[0].get("error_text", "").lower()
    hardlink = [s for s in scores if s["id"] == "hardlink"]
    assert len(hardlink) == 1
    assert hardlink[0]["passed"] is False
    assert "hard link" in hardlink[0].get("error_text", "").lower()
    ok = [s for s in scores if s["id"] == "ok"]
    assert len(ok) == 1
    assert ok[0]["passed"] is True


# ── #62 take-over refusal: "the Task scores only ..." ─────────────────


def test_take_over_refused_when_task_scores_only():
    """#62: _pre_insert raises _Refused with 'scores only' when the target's
    outputs are not among graded_files and no node after reads them."""
    from refactory_dsh.nn.core_ops._common import _Refused
    from refactory_dsh.nn.core_ops.insert import _pre_insert

    task_ref = f"{__name__}:_ScoredOpTask"

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        writes=("current_item.json",), produces=("item_scores",),
        task_ref=task_ref,
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:record_item",
        reads=("current_item.json",), writes=("seen.json",), produces=("seen",),
    ))
    graph.add(nn.Node(
        "finish", "agent", prompt_template="do thing",
        writes=("result.json",),
    ))
    graph.add(nn.Node(
        "end", "agent", prompt_template="do end",
        reads=("seen.json",), writes=("best.json",), produces=("best",),
    ))
    graph.connect("data", "finish")
    graph.connect("finish", "end")

    state = {"graph": graph.to_state()}
    edit = {
        "op": "insert", "after": "end", "takes_over": "finish",
        "kind": "agent", "text": "test step",
    }

    with pytest.raises(_Refused, match="scores only"):
        _pre_insert(edit, state)


# ── Dataset API rulings ──────────────────────────────────────────────────


def test_new_api_limit_applied_for_task(tmp_path):
    """Ruling #1: new-API tasks respect the data node's limit."""
    graph = _data_graph(task_ref="parity_new_five", limit=2)
    node = _declared(graph, tmp_path)
    loaded = load_items(node, tmp_path)
    assert len(loaded) == 2


def test_new_api_id_cannot_be_overridden(tmp_path):
    """Ruling #2: new-API items have one 'id' key; metadata cannot shadow it."""
    graph = _data_graph(task_ref="parity_new_id")
    result = execute(graph, tmp_path / "run", max_steps=200)
    assert result.exit_ok, result.error
    scores = result.facts.get("item_scores", [])
    assert len(scores) == 1
    assert scores[0]["id"] == "real"


def test_new_api_path_hidden_when_not_in_inputs(tmp_path):
    """Ruling #3: new-API tasks with auto-computed grader_fields hide path."""
    graph_s = _data_graph(task_ref="parity_new_path")
    node = _declared(graph_s, tmp_path / "spine")
    begun = items.command_begin(node, tmp_path / "spine", 0)
    ci = json.loads((Path(begun["pass_dir"]) / CURRENT_ITEM).read_text())
    assert "path" not in ci
    assert "answer" not in ci
    assert ci.get("q") == "Q"


# ── Item 2: cards through load_task ─────────────────────────────────────


def test_load_task_accepts_toml_card(tmp_path):
    """load_task resolves a .toml card path to a Task."""
    card_dir = HERE / "fixtures" / "card_probe"
    task = load_task(str(card_dir / "task.toml"))
    assert isinstance(task, tasks_module.Task)
    inst = task.instances()
    assert len(inst) == 3
    assert inst[0].id == "q1"


def test_card_through_command_begin_end(tmp_path):
    """A data node's task_ref can be a .toml card path, working through the spine."""
    card_path = str(HERE / "fixtures" / "card_probe" / "task.toml")
    graph = _data_graph(task_ref=card_path)
    node = _declared(graph, tmp_path)
    begun = items.command_begin(node, tmp_path, 0)
    ci = json.loads((Path(begun["pass_dir"]) / CURRENT_ITEM).read_text())
    assert ci["id"] == "q1"
    assert "question" in ci
    items.command_end(node, tmp_path, 0)


# ── Item 3: split → manifest (parts_manifest on tasks.Task) ────────────


class _SplitDataset(tasks_module.Dataset):
    inputs = ("q",)
    answer = "answer"

    def __init__(self):
        self._rows = [{"id": str(i), "q": f"Q{i}", "answer": f"A{i}"} for i in range(10)]
        self.split = {"val": 0.2, "test": 0.2, "seed": 0}

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, i):
        return self._rows[i]


class _SplitTask(tasks_module.Task):
    name = "parity_split"
    graded_files = ("answer.txt",)

    def __init__(self):
        super().__init__(_SplitDataset(), scorer=tasks_module.exact_match)

    def verify(self, instance, workspace, **kw):
        return VerifyResult(passed=True, score=1.0)


def test_parts_manifest_documented_shape():
    """{val=0.2, test=0.2, seed=0} gives 6 train, 2 val, 2 test on 10 items."""
    t = _SplitTask()
    m = t.parts_manifest()
    assert m is not None
    assert len(m["train"]) == 6
    assert len(m["val"]) == 2
    assert len(m["test"]) == 2


def test_parts_manifest_covers_all_items():
    """Train + val + test cover every item, no gaps."""
    t = _SplitTask()
    m = t.parts_manifest()
    all_ids = set(m["train"]) | set(m["val"]) | set(m["test"])
    assert all_ids == {str(i) for i in range(10)}


def test_parts_manifest_disjoint():
    """Parts share no items."""
    t = _SplitTask()
    m = t.parts_manifest()
    assert not set(m["train"]) & set(m["val"])
    assert not set(m["train"]) & set(m["test"])
    assert not set(m["val"]) & set(m["test"])


def test_parts_manifest_same_seed_same_manifest():
    """Same seed → same manifest."""
    assert _SplitTask().parts_manifest() == _SplitTask().parts_manifest()


def test_parts_manifest_different_seed_different_manifest():
    """A different seed gives a different manifest."""
    t1 = _SplitTask()
    ds2 = _SplitDataset()
    ds2.split = {"val": 0.2, "test": 0.2, "seed": 999}
    t2 = tasks_module.Task(ds2)
    assert t1.parts_manifest() != t2.parts_manifest()


def test_split_no_test_leak_through_items(tmp_path, monkeypatch):
    """With manifest in place, train subset sees no test items (both runtimes)."""
    monkeypatch.setitem(task_module.TASKS, "parity_split", _SplitTask)
    t = _SplitTask()
    m = t.parts_manifest()
    test_ids = set(m["test"])
    make_manifest(tmp_path, train_ids=m["train"],
                  val_ids=m.get("val"), test_ids=m.get("test"))
    write_subset(tmp_path, "train", 0.3)
    graph = _data_graph(task_ref="parity_split")
    node = _declared(graph, tmp_path)
    # Walker path
    loaded_walker = load_items(node, tmp_path)
    walker_ids = {item["id"] for item in loaded_walker}
    assert not walker_ids & test_ids, "train must not see test items (walker)"
    # Spine path
    loaded_spine = items.items_of(node, tmp_path)
    spine_ids = {item["id"] for item in loaded_spine}
    assert not spine_ids & test_ids, "train must not see test items (spine)"


def test_explicit_config_manifest_overrides_split(tmp_path, monkeypatch):
    """An explicit parts_manifest in config takes precedence over ds.split."""
    monkeypatch.setitem(task_module.TASKS, "parity_split", _SplitTask)
    explicit = {"train": ["0", "1"], "test": ["2"]}
    make_manifest(tmp_path, train_ids=explicit["train"], test_ids=explicit["test"])
    write_subset(tmp_path, "train", 0.3)
    graph = _data_graph(task_ref="parity_split")
    node = _declared(graph, tmp_path)
    loaded = load_items(node, tmp_path)
    loaded_ids = {item["id"] for item in loaded}
    assert loaded_ids == {"0", "1"}


# ── Item 4: node view through command_begin ─────────────────────────────


def test_node_view_shows_only_inputs_and_id(tmp_path):
    """command_begin writes current_item.json with only inputs + id visible."""
    graph = _data_graph(task_ref="parity_new_path")
    node = _declared(graph, tmp_path)
    begun = items.command_begin(node, tmp_path, 0)
    ci = json.loads((Path(begun["pass_dir"]) / CURRENT_ITEM).read_text())
    assert ci["id"] == "item1", "id must be visible"
    assert ci["q"] == "Q", "input field must be visible"
    assert "answer" not in ci, "non-input field must be hidden"
    assert "path" not in ci, "path must be hidden when not in inputs"


# ── Item 5: spine limit ruling ──────────────────────────────────────────


def test_spine_limit_applied(tmp_path):
    """The limit ruling applies on the spine path (items.command_begin)."""
    graph = _data_graph(task_ref="parity_new_five", limit=2)
    node = _declared(graph, tmp_path)
    loaded = items.items_of(node, tmp_path)
    assert len(loaded) == 2


# ── Item 6: ruling's real mechanism for id ──────────────────────────────


def test_new_api_id_duplicate_key_impossible():
    """An item dict has one 'id' key; dict comprehension {k: v for ... if k != 'id'}
    excludes it, so a second 'id' in metadata is structurally impossible.
    The ruling is enforced by dict semantics, not a runtime check."""
    item = {"id": "real", "extra": "v", "id": "shadow"}  # noqa: F601
    assert item["id"] == "shadow", "last wins in dict literal"
    mid = {k: v for k, v in item.items() if k != "id"}
    assert "id" not in mid, "comprehension excludes the only 'id' key"
