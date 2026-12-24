"""A smoke's item listing for a Task the package itself defines, behind the shield.

When a package under construction defines its own Task and binds it to a data node,
``smoke_sample`` reads that Task's items behind the shield instead of calling
``full_items`` → ``load_task`` in-process (which the guard refuses). The listing is a
question to the package, answered through a file the way every shielded question is
(``shielded_package.ask``): whatever the Task prints cannot reach the answer, and the
child answers the keys it computes with the same ``full_items`` the run uses. The
in-process refusal stays everywhere else; this bypass applies only in ``smoke_sample``.

PIT-001/002/003: no change to ``load_task``, the guard, ``wanted``,
``_under_construction``, ``full_items`` or any other caller.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import nn, registry, run_confine, shielded_package
from refactory_dsh import sandbox
from refactory_dsh.nn.graph import Node
from refactory_dsh.task import TaskError, _item_key  # noqa: SLF001

# A stand-in runner that does nothing: it shifts and execs the remaining args unchanged.
# Same as test_safe_by_default.STAND_IN.
_STAND_IN = ("/bin/sh", "-c", 'shift; exec "$@"', "refactory-shield", "stand-in")

_PKG_NAME_PREFIX = "smoke_own_"


# ── helpers ────────────────────────────────────────────────────────────────


def _package_files(name: str, items_body: str, declares: str = "") -> dict[str, str]:
    """A package's files: its manifest, a mode whose data node binds its own Task, and
    the Task itself. The same text makes the model-written package and its plain copy."""
    return {
        "__init__.py": (
            f'from refactory_dsh.nn import Package\n'
            f'from .mode import OwnMode\n\n'
            f'PACKAGE = Package(name="{name}", description="a mode with its own Task",\n'
            f'                  modes=(OwnMode,))\n'
        ),
        "mode.py": (
            f'from refactory_dsh import nn\n\n'
            f'class OwnMode(nn.Mode):\n'
            f'    name = "own"\n'
            f'    description = "run each item"\n\n'
            f'    def build(self):\n'
            f'        graph = nn.Graph()\n'
            f'        graph.add(nn.Node("data", "data", subgraph_entry="work",\n'
            f'                          subgraph_exit="work",\n'
            f'                          task_ref="refactory_packages.{name}.tasks:OwnTask",\n'
            f'                          writes=("current_item.json",),\n'
            f'                          produces=("item_scores",)))\n'
            f'        graph.add(nn.Node("work", "op",\n'
            f'                          call="refactory_packages.{name}.mode:work",\n'
            f'                          reads=("current_item.json",),\n'
            f'                          writes=("answer.txt",),\n'
            f'                          produces=("answered",)))\n'
            f'        return graph\n\n'
            f'def work(ctx):\n'
            f'    ctx.write_text("answer.txt", "done")\n'
            f'    return {{"answered": 1}}\n'
        ),
        "tasks.py": (
            'from refactory_dsh.task import Task, TaskInstance, VerifyResult\n\n'
            'class OwnTask(Task):\n'
            '    name = "own_task"\n'
            f'{declares}\n'
            '    def instances(self, **kw):\n'
            f'{items_body}\n\n'
            '    def setup(self, instance, workspace, **kw):\n'
            '        pass\n\n'
            '    def verify(self, instance, workspace, **kw):\n'
            '        return VerifyResult(passed=True, score=1.0)\n'
        ),
    }


_DEFAULT_ITEMS = (
    '        return [TaskInstance(id="i0", metadata={"want": 1}),\n'
    '                TaskInstance(id="i1", metadata={"want": 2})]'
)


def _write_package(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text)


def _make_package(tmp_path: Path, project: Path, *, origin: dict[str, Any] | None = None,
                  items: str | None = None, declares: str = "") -> str:
    """A package under construction with its own Task and a data node that binds it.

    ``origin``: when None, no .origin.json (the first build, before any file is committed);
    when given, written as .origin.json.
    ``items``: the Task's instances() body; defaults to two simple items.
    ``declares``: extra class-level lines of the Task (``_dataset_api`` and the like).
    """
    name = f"{_PKG_NAME_PREFIX}{uuid.uuid4().hex[:8]}"
    run_dir = tmp_path / "create-run"
    run_dir.mkdir(exist_ok=True)
    run_confine.mark(run_dir, package=name, by=run_confine.ORIGIN)
    (run_dir / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")

    pkg_dir = run_dir / ".factory" / "packages" / name
    _write_package(pkg_dir, _package_files(name, items or _DEFAULT_ITEMS, declares))
    if origin is not None:
        (pkg_dir / registry.ORIGIN).write_text(json.dumps(origin))

    # Install the workspace so the package is importable.
    ws_root = registry.workspace_root(project)
    ws_root.mkdir(parents=True, exist_ok=True)
    target = ws_root / name
    if not target.exists():
        target.symlink_to(pkg_dir)
    registry.install_workspace(project)
    return name


def _make_plain_package(project: Path, source_name: str, *, name: str) -> str:
    """An unshielded copy of ``source_name``: the same files in the project's workspace,
    with no record that a model wrote it. Its Task loads in-process, so it is the
    reference the shielded listing must equal."""
    source = registry.workspace_root(project) / source_name
    files = {path.name: path.read_text() for path in source.glob("*.py")}
    files = {key: value.replace(f"refactory_packages.{source_name}.",
                                f"refactory_packages.{name}.")
             for key, value in files.items()}
    files["__init__.py"] = files["__init__.py"].replace(
        f'name="{source_name}"', f'name="{name}"')
    _write_package(registry.workspace_root(project) / name, files)
    registry.install_workspace(project)
    return name


def _mode_for(name: str) -> nn.Mode:
    """A Mode whose state has the package's data node and Task binding, without importing
    the package itself."""
    class OwnMode(nn.Mode):
        mode_name = "own"
        description = "run each item"

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                              task_ref=f"refactory_packages.{name}.tasks:OwnTask",
                              writes=("current_item.json",), produces=("item_scores",)))
            graph.add(nn.Node("work", "op", call=f"refactory_packages.{name}.mode:work",
                              reads=("current_item.json",), writes=("answer.txt",),
                              produces=("answered",)))
            return graph

        def score(self, result):
            return 1.0

    OwnMode.name = "own"
    return OwnMode()


def _node(name: str, **fields: Any) -> Node:
    return Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                task_ref=f"refactory_packages.{name}.tasks:OwnTask", **fields)


# ── fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _clean_modules():
    yield
    for key in [k for k in sys.modules if k.startswith(f"refactory_packages.{_PKG_NAME_PREFIX}")]:
        del sys.modules[key]
    for name in list(shielded_package._in_process):
        if name.startswith(_PKG_NAME_PREFIX):
            shielded_package._in_process.discard(name)


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.fixture
def shield_env(monkeypatch):
    """Set up environment for shield testing: Linux, not already shielded, stand-in
    code_shield that does nothing but marks the child as shielded."""
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (_STAND_IN, ""))
    from refactory_dsh.workspace import UNCONFINED_OPT_IN
    monkeypatch.delenv(UNCONFINED_OPT_IN[0], raising=False)


# ── the listing works for a model-written Task ─────────────────────────────


def test_model_smoke_with_own_task(tmp_path, project, shield_env):
    """A package under construction whose mode binds its own Task with a data node:
    smoke_sample reads the items behind the shield, so the walker's in-process refusal
    never fires.

    Behavioural mutation check: make `smoke_sample` load the Task in-process again
    (`_smoke_item_keys` returning None unconditionally) and this test fails with the
    guard's TaskError."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project)
    workdir = tmp_path / "smoke"
    workdir.mkdir()
    shielded_package.install_guard()
    sample = sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)
    assert sample["nodes"] == ["data"]
    assert sample["per_node"]["data"] == ["i0", "i1"]


def test_a_task_that_prints_does_not_break_the_listing(tmp_path, project, shield_env):
    """Whatever the Task prints is not the answer: the child answers through a file
    (`shielded_package.ask`), so a print in ``instances()`` is harmless.

    This is the behavioural mutation target for the file answer: parse the child's
    stdout again and this test fails on the Task's own text."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(
        tmp_path, project,
        items=('        print("loading dataset...")\n'
               '        return [TaskInstance(id="i0"), TaskInstance(id="i1")]'))
    workdir = tmp_path / "smoke"
    workdir.mkdir()
    shielded_package.install_guard()
    sample = sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)
    assert sample["per_node"]["data"] == ["i0", "i1"]


def test_a_task_cannot_forge_the_answer_on_stdout(tmp_path, project, shield_env):
    """A Task that writes a plausible answer to stdout is ignored, not believed."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(
        tmp_path, project,
        items=('        import os\n'
               '        os.write(1, b\'["forged"]\\n\')\n'
               '        return [TaskInstance(id="real")]'))
    workdir = tmp_path / "smoke"
    workdir.mkdir()
    shielded_package.install_guard()
    sample = sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)
    assert sample["per_node"]["data"] == ["real"]


# ── the same items as the in-process loader ────────────────────────────────

_RICH_ITEMS = (
    '        from pathlib import Path\n'
    '        return [\n'
    '            TaskInstance(id=1),\n'
    '            TaskInstance(id="s"),\n'
    '            TaskInstance(id=None),\n'
    '            TaskInstance(id=("a", 1)),\n'
    '            TaskInstance(id=Path("/x/y")),\n'
    '            TaskInstance(id=[1, [2, 3]]),\n'
    '            TaskInstance(id={"k": {"n": 1}}),\n'
    '            TaskInstance(id="meta", metadata={"id": ("x", 2)}),\n'
    '            TaskInstance(id="intkeys", metadata={1: "x"}),\n'
    '            TaskInstance(id="seed-" + str(kw.get("seed"))),\n'
    '        ]'
)


def test_item_keys_match_an_unshielded_reference_load(tmp_path, project, shield_env):
    """The shielded listing's keys are exactly the ones an in-process load of the same
    Task yields: ints, strings, None, tuples, ``Path`` values, nested lists and dicts,
    and a dict with int keys all name their item the same way. The reference is a plain,
    NON-model-written copy of the same Task, loaded by ``full_items`` in this process."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project, items=_RICH_ITEMS)
    plain = _make_plain_package(project, name, name=f"{name}_plain")
    workdir = tmp_path / "fidelity"
    workdir.mkdir()
    # A part and a seed the Task's items may depend on: both loads must see them.
    (workdir / "subset.json").write_text(
        json.dumps({"part": "train", "holdout": 0.0, "seed": 7}))
    shielded_package.install_guard()

    shielded = sandbox._smoke_item_keys(_node(name), workdir)  # noqa: SLF001
    from refactory_dsh.nn.executor import full_items

    reference = [_item_key(item, index)
                 for index, item in enumerate(full_items(_node(plain), workdir))]
    assert shielded == reference
    # The values that a JSON round trip would have changed are all here.
    assert "('a', 1)" in shielded and "/x/y" in shielded
    assert "[1, [2, 3]]" in shielded and "{'k': {'n': 1}}" in shielded
    assert "('x', 2)" in shielded
    # The run's seed reached both loads, not just the in-process one.
    assert "seed-7" in shielded


def test_the_tasks_own_limit_applies_behind_the_shield(tmp_path, project, shield_env):
    """The child runs ``full_items``, so a dataset API's ``node.limit`` cuts the items
    exactly as the run's own loader does: a sample cannot name an id the run never yields."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    items = '        return [TaskInstance(id=f"i{n}") for n in range(5)]'
    name = _make_package(tmp_path, project, items=items, declares="    _dataset_api = True")
    workdir = tmp_path / "limits"
    workdir.mkdir()
    shielded_package.install_guard()
    assert sandbox._smoke_item_keys(_node(name, limit=2), workdir) == ["i0", "i1"]  # noqa: SLF001


# ── the in-process path still refuses ──────────────────────────────────────


def test_in_process_load_still_refuses(tmp_path, project, shield_env):
    """The in-process refusal of a model-written Task stays: load_task raises TaskError
    when called directly (not through the shielded child)."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    from refactory_dsh.task import load_task

    name = _make_package(tmp_path, project)
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="only behind the shield"):
        load_task(f"refactory_packages.{name}.tasks:OwnTask")


def test_linux_without_a_shield_keeps_the_refusal(tmp_path, project, monkeypatch):
    """On Linux where nothing can shield the child (no bubblewrap, no Landlock launcher),
    the sample is refused as it always was: a TaskError naming the shield, not a bare
    confinement error and not a silent in-process load."""
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield",
                        lambda confinement, **kw: (None, "no bubblewrap here"))
    from refactory_dsh.workspace import UNCONFINED_OPT_IN
    monkeypatch.delenv(UNCONFINED_OPT_IN[0], raising=False)

    name = _make_package(tmp_path, project)
    workdir = tmp_path / "no-shield"
    workdir.mkdir()
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="only behind the shield"):
        sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)


# ── the answer is checked ─────────────────────────────────────────────────


@pytest.mark.parametrize("answer", [{"keys": "i0"}, {"keys": [1, 2]}, {}, ["i0"]])
def test_the_answer_must_be_a_list_of_item_keys(tmp_path, project, shield_env, monkeypatch,
                                                answer):
    """A child that answers anything but a list of key strings is refused with a
    TaskError naming the Task, never left to fail later on the answer's shape."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project)
    workdir = tmp_path / "shape"
    workdir.mkdir()
    shielded_package.install_guard()
    monkeypatch.setattr(shielded_package, "ask", lambda *a, **kw: answer)
    with pytest.raises(TaskError, match="no list of item keys"):
        sandbox._smoke_item_keys(_node(name), workdir)  # noqa: SLF001


def test_zero_item_task_does_not_fall_through_to_full_items(tmp_path, project, shield_env):
    """A Task whose instances() returns [] must not fall through to full_items.

    ``_smoke_item_keys`` returns ``[]`` (not ``None``), so the sentinel check
    ``is not None`` keeps it; the old ``or`` truthiness would have let ``[]``
    fall through to ``full_items`` → ``load_task`` → TaskError from the guard.
    With zero items the smoke correctly returns an empty result.
    """
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project, items='        return []')
    workdir = tmp_path / "zero"
    workdir.mkdir()
    shielded_package.install_guard()
    with pytest.raises(sandbox.SampleRefused, match="has no train item to run"):
        sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)


def test_the_tasks_failure_is_reported_in_its_own_words(tmp_path, project, shield_env):
    """A Task that raises while listing its items is a TaskError with the Task's own
    message, not a bare exit code."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project,
                         items='        raise RuntimeError("deliberate test failure")')
    workdir = tmp_path / "fail"
    workdir.mkdir()
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="deliberate test failure"):
        sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)


# ── caps and the smoke's own timeout ──────────────────────────────────────


def test_the_listing_is_bounded_by_the_smokes_timeout(tmp_path, project, shield_env):
    """The listing child gets the smoke's own limit, not a fixed 300 s."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(
        tmp_path, project,
        items=('        import time\n'
               '        time.sleep(30)\n'
               '        return [TaskInstance(id="i0")]'))
    workdir = tmp_path / "timeout"
    workdir.mkdir()
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="within 1s"):
        sandbox._smoke_item_keys(_node(name), workdir, timeout_s=1)  # noqa: SLF001


def test_the_listing_is_capped(tmp_path, project, shield_env, monkeypatch):
    """The size cap is enforced: a Task whose keys exceed it is refused, on both sides."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.setattr(sandbox, "_SMOKE_TASK_ITEMS_CAP", 20)
    name = _make_package(
        tmp_path, project,
        items=('        return [TaskInstance(id="aaaa"), TaskInstance(id="bbbb"),\n'
               '                TaskInstance(id="cccc")]'))
    workdir = tmp_path / "cap"
    workdir.mkdir()
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="cap"):
        sandbox._smoke_item_keys(_node(name), workdir)  # noqa: SLF001


def test_listing_timeout_capped_by_budget(project, monkeypatch, shield_env, tmp_path):
    """When a budget is active, the listing's timeout in the generated code is capped by
    the budget's remaining time, not the full default.

    Mutation: use ``kwargs['timeout_s']`` before the budget cap in
    ``sandbox.smoke`` → the listing sees the uncapped timeout."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    from refactory_dsh.budgets import RunBudget

    name = _make_network_package(tmp_path, project)
    ledger_dir = tmp_path / "budget"
    ledger_dir.mkdir()
    budget = RunBudget.create(ledger_dir, {"max_elapsed_s": 60})
    import time
    time.sleep(0.1)

    captured: dict[str, Any] = {}

    def spy_run_sandboxed(code, **kwargs):
        captured["code"] = code
        return sandbox.SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 1.0, "iterations": 0, "sample": {}})

    monkeypatch.setattr(sandbox, "run_sandboxed", spy_run_sandboxed)
    sandbox.smoke(f"{name}/own", tmp_path / "smoke", project=project,
                  model_context={"budget_ledger": str(budget.path)},
                  timeout_s=3600)
    import re as re_mod
    match = re_mod.search(r"timeout_s=(\d+)", captured["code"])
    assert match, "timeout_s not found in generated code"
    listing_timeout = int(match.group(1))
    assert listing_timeout <= 60, (
        f"listing timeout {listing_timeout} exceeds budget of 60 s")


def test_package_error_in_listing_reported_as_task_error(tmp_path, project, shield_env,
                                                        monkeypatch):
    """When ``shielded_package.ask`` raises ``PackageError`` (a NETWORK package without
    approval), ``_smoke_item_keys`` reports it as a ``TaskError`` naming the refusal,
    instead of crashing with a bare ValueError traceback.

    Mutation: remove the ``PackageError`` except clause in ``_smoke_item_keys`` →
    the exception propagates as a bare ValueError."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    from refactory_dsh.nn.package import PackageError

    name = _make_package(tmp_path, project)
    workdir = tmp_path / "pkgerr"
    workdir.mkdir()
    shielded_package.install_guard()

    def raise_pkg_error(*args, **kwargs):
        raise PackageError(f"{name} needs approval")

    monkeypatch.setattr(shielded_package, "ask", raise_pkg_error)
    with pytest.raises(TaskError, match="needs approval"):
        sandbox._smoke_item_keys(_node(name), workdir)  # noqa: SLF001


# ── the model smoke takes the sandboxed path ──────────────────────────────


def test_model_smoke_runs_a_model_written_package_through_the_sandboxed_path(
        tmp_path, project, shield_env, monkeypatch):
    """`registry.smoke(model=True)` of a package a model wrote runs on `sandbox.smoke` --
    the path create's check takes, whose spine runs the Task behind the shield
    (`items.main`) -- instead of the walker, which loads the Task in this process and is
    refused by the guard.

    Behavioural mutation check: drop the sandboxed branch and the walker runs (the
    `Mode.evaluate` guard raises), or the run fails on the guard's TaskError."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    name = _make_package(tmp_path, project, origin={"created_by": "create"})
    calls: dict[str, Any] = {}

    class Ran:
        ok = True
        payload = {"exit_ok": True, "score": 1.0, "iterations": 1,
                   "sample": {"items": ["i0"], "item_limit": 3,
                              "per_node": {"data": ["i0"]}}}

        def problem(self):
            return ""

    def sandboxed(identifier: str, workdir: Path, **kwargs: Any) -> Any:
        calls.update(identifier=identifier, kwargs=kwargs)
        (Path(workdir) / "item_records.json").write_text(
            json.dumps([{"id": "i0", "score": 1.0}]))
        return Ran()

    class Client:
        def route(self):
            return {"provider": "dummy", "model": "dummy"}

        def context(self):
            return {"provider": "dummy", "model": "dummy"}

    def no_walker(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the walker ran: a model-written Task was loaded in-process")

    monkeypatch.setattr(sandbox, "smoke", sandboxed)
    monkeypatch.setattr(nn.Mode, "evaluate", no_walker)
    result = registry.smoke(project, f"{name}/own", model=True, client=Client())
    assert calls["identifier"] == f"{name}/own"
    assert calls["kwargs"]["model"] is True
    assert calls["kwargs"]["model_context"] == {"provider": "dummy", "model": "dummy"}
    assert result["exit_ok"] is True
    assert result["item_scores"] == {"i0": 1.0}


def test_registry_smoke_passes_network_approval_to_sandbox(
        tmp_path, project, shield_env, monkeypatch):
    """registry.smoke passes REFACTORY_RUN_NETWORK through ``env=`` to sandbox.smoke so
    the approval reaches the sandbox child only on the registry path.

    Mutation: remove the ``env=net_env`` argument in registry.smoke → the env var is
    absent from sandbox.smoke's kwargs."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.setenv(run_confine.NETWORK_ENV, "1")
    name = _make_package(tmp_path, project, origin={"created_by": "create"})
    calls: dict[str, Any] = {}

    class Ran:
        ok = True
        payload = {"exit_ok": True, "score": 1.0, "iterations": 1,
                   "sample": {"items": ["i0"], "item_limit": 3,
                              "per_node": {"data": ["i0"]}}}

        def problem(self):
            return ""

    def sandboxed(identifier: str, workdir: Path, **kwargs: Any) -> Any:
        calls.update(identifier=identifier, kwargs=kwargs)
        (Path(workdir) / "item_records.json").write_text(
            json.dumps([{"id": "i0", "score": 1.0}]))
        return Ran()

    class Client:
        def route(self):
            return {"provider": "dummy", "model": "dummy"}

        def context(self):
            return {"provider": "dummy", "model": "dummy"}

    monkeypatch.setattr(sandbox, "smoke", sandboxed)
    monkeypatch.setattr(nn.Mode, "evaluate", lambda *a, **kw: None)
    registry.smoke(project, f"{name}/own", model=True, client=Client())
    env = calls["kwargs"].get("env", {})
    assert env.get(run_confine.NETWORK_ENV) == "1"


# ── network approval reaches the shielded smoke path ─────────────────────


def _make_network_package(tmp_path: Path, project: Path) -> str:
    """A model-written package declaring NETWORK = True with its own Task."""
    name = _make_package(tmp_path, project, origin={"confined": True})
    pkg_dir = registry.workspace_root(project) / name
    init = pkg_dir / "__init__.py"
    init.write_text(init.read_text() + "\nNETWORK = True\n")
    return name


def test_network_approval_reaches_shielded_smoke(tmp_path, project, shield_env, monkeypatch):
    """A package with NETWORK=True, smoked with REFACTORY_RUN_NETWORK=1, proceeds past
    the approval check in shielded_package.ask.

    Behavioural mutation check: remove the forwarding of REFACTORY_RUN_NETWORK in
    sandbox.smoke and the sandboxed smoke of a NETWORK package refuses with
    PackageError."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.setenv(run_confine.NETWORK_ENV, "1")
    name = _make_network_package(tmp_path, project)
    workdir = tmp_path / "smoke"
    workdir.mkdir()
    shielded_package.install_guard()
    sample = sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)
    assert sample["nodes"] == ["data"]
    assert sample["per_node"]["data"] == ["i0", "i1"]


def test_network_approval_missing_refuses_shielded_smoke(tmp_path, project, shield_env,
                                                         monkeypatch):
    """A package with NETWORK=True, smoked WITHOUT REFACTORY_RUN_NETWORK=1, is refused
    with the approval message as a TaskError."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.delenv(run_confine.NETWORK_ENV, raising=False)
    from refactory_dsh.secrets import DUMMY_ENV
    monkeypatch.delenv(DUMMY_ENV, raising=False)
    name = _make_network_package(tmp_path, project)
    workdir = tmp_path / "smoke"
    workdir.mkdir()
    shielded_package.install_guard()
    with pytest.raises(TaskError, match="needs approval"):
        sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)


def test_no_network_declaration_unaffected(tmp_path, project, shield_env, monkeypatch):
    """A package without NETWORK=True is unaffected by the network approval path."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.delenv(run_confine.NETWORK_ENV, raising=False)
    name = _make_package(tmp_path, project, origin={"confined": True})
    workdir = tmp_path / "smoke"
    workdir.mkdir()
    shielded_package.install_guard()
    sample = sandbox.smoke_sample(_mode_for(name), workdir, 2, holdout=0.0)
    assert sample["nodes"] == ["data"]
    assert sample["per_node"]["data"] == ["i0", "i1"]


def test_smoke_does_not_forward_network_on_its_own(project, monkeypatch, shield_env,
                                                   tmp_path):
    """sandbox.smoke does not forward REFACTORY_RUN_NETWORK by itself: the caller passes
    it via ``env=`` when the smoke should have it (registry.smoke does; create's check,
    the empty-input run, adversarial and claim runs do not).

    Mutation: add unconditional forwarding in sandbox.smoke → the env var appears even
    when the caller did not pass it."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.setenv(run_confine.NETWORK_ENV, "1")
    name = _make_network_package(tmp_path, project)

    captured: dict[str, Any] = {}

    def spy_run_sandboxed(code, *, forwarded=None, **kwargs):
        captured["forwarded"] = dict(forwarded or {})
        return sandbox.SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 1.0, "iterations": 0, "sample": {}})

    monkeypatch.setattr(sandbox, "run_sandboxed", spy_run_sandboxed)
    sandbox.smoke(f"{name}/own", tmp_path / "smoke", project=project,
                  model_context={})
    assert run_confine.NETWORK_ENV not in captured["forwarded"]


def test_smoke_forwards_network_when_caller_passes_env(project, monkeypatch, shield_env,
                                                       tmp_path):
    """When the caller passes REFACTORY_RUN_NETWORK via ``env=``, it reaches the sandbox
    child through the forwarded dict.

    Mutation: drop ``forwarded.update(env or {})`` in sandbox.smoke → the env var is
    absent from forwarded."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the shield is Linux's")
    monkeypatch.delenv(run_confine.NETWORK_ENV, raising=False)
    name = _make_network_package(tmp_path, project)

    captured: dict[str, Any] = {}

    def spy_run_sandboxed(code, *, forwarded=None, **kwargs):
        captured["forwarded"] = dict(forwarded or {})
        return sandbox.SandboxResult(ok=True, payload={
            "exit_ok": True, "score": 1.0, "iterations": 0, "sample": {}})

    monkeypatch.setattr(sandbox, "run_sandboxed", spy_run_sandboxed)
    sandbox.smoke(f"{name}/own", tmp_path / "smoke", project=project,
                  model_context={}, env={run_confine.NETWORK_ENV: "1"})
    assert run_confine.NETWORK_ENV in captured["forwarded"]
    assert captured["forwarded"][run_confine.NETWORK_ENV] == "1"
