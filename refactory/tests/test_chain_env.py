"""Chain per-node environments: each stage runs in its own package's environment.

Two packages declare different libraries (wheels with the same module name, different
versions and values).  A chain of the two runs on the walker and the spine, and each
stage's op reports its own library's value.  A single-mode run is unchanged, and an
unbuildable stage gives an informative failure.

Revert check: with per-node selection removed (the run-level environment used for every
node), the conflicting-versions test fails because both stages see the same value.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from refactory_dsh import nn, package_env, registry
from refactory_dsh.nn.chain import Chain, ChainError, Component
from test_livemath_blocks import DRAIN_AGENT, NODE, PYTHON_BIN, REPO_ROOT, needs_spine

MODULE_NAME = "refactory_chainprobe"
DIST_A = "refactory-chainprobe-a"
DIST_B = "refactory-chainprobe-b"

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parent


def _versioned_wheel(directory: Path, *, dist_name: str, version: str, value: str) -> Path:
    """A pure-Python wheel with a unique import name per dist, so two packages'
    environments never clash on the same module."""
    import_name = dist_name.replace("-", "_")
    norm_name = dist_name.replace("-", "_")
    dist_info = f"{norm_name}-{version}.dist-info"
    files = {
        f"{import_name}/__init__.py": f'VALUE = {value!r}\n__version__ = {version!r}\n',
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n"
        ),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: test\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record = []
    for name, text in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=")
        record.append(f"{name},sha256={digest.decode()},{len(text.encode())}")
    record.append(f"{dist_info}/RECORD,,")
    path = directory / f"{norm_name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
        archive.writestr(f"{dist_info}/RECORD", "\n".join(record) + "\n")
    return path


_PKG_INIT = '''\
from refactory_dsh import nn
from .mode import Step

PACKAGE = nn.Package(name="{name}", description="chain env test",
                     modes=(Step,))
'''

_PKG_MODE = '''\
from refactory_dsh import nn


class Step(nn.Mode):
    name = "step"
    description = "one op that records its library version"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("run", "op",
                          call="refactory_packages.{name}.ops:record_version",
                          writes=("{name}_version.txt",),
                          produces=("{name}_lib_value",)))
        return graph

    def score(self, run):
        return 1.0
'''

_PKG_OPS = '''\
def record_version(ctx):
    import {import_name}
    ctx.write_text(ctx._declared[0], {import_name}.VALUE)
    return {{{fact_key!r}: {import_name}.VALUE}}
'''


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.setenv(package_env.ROOT_ENV, str(tmp_path / "envs"))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.chdir(project)
    if not package_env.shutil.which("uv"):
        pytest.skip("uv is not on PATH")
    return project


def _make_package(project: Path, tmp_path: Path, name: str, *,
                  dist_name: str, version: str, value: str) -> Path:
    wheel_dir = tmp_path / f"wheels_{name}"
    wheel_dir.mkdir(exist_ok=True)
    wheel = _versioned_wheel(wheel_dir, dist_name=dist_name, version=version, value=value)
    import_name = dist_name.replace("-", "_")
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_PKG_INIT.format(name=name))
    (root / "mode.py").write_text(_PKG_MODE.format(name=name))
    (root / "ops.py").write_text(_PKG_OPS.format(
        import_name=import_name, fact_key=f"{name}_lib_value"))
    (root / package_env.REQUIREMENTS).write_text(f"{dist_name} @ {wheel.as_uri()}\n")
    return root


_CHAIN_MODE = '''\
from refactory_dsh import nn
from refactory_dsh.nn.chain import Chain, Component


class Pipeline(nn.Mode):
    name = "pipeline"

    def build(self):
        chain = Chain(self)
        chain.add(Component("first", "{pkg_a}/step"))
        chain.add(Component("second", "{pkg_b}/step"))
        return chain.compile()

    def score(self, run):
        return 1.0
'''


def _make_chain_package(project: Path, pkg_a: str, pkg_b: str) -> Path:
    root = registry.workspace_root(project) / "chain_env_test"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh import nn\n"
        "from .mode import Pipeline\n\n"
        "PACKAGE = nn.Package(name='chain_env_test', description='chain test',\n"
        "                     modes=(Pipeline,))\n"
    )
    (root / "mode.py").write_text(_CHAIN_MODE.format(pkg_a=pkg_a, pkg_b=pkg_b))
    return root


# ── per-node environment record ─────────────────────────────────────────


def test_mark_run_records_per_node_environments_for_chain_graphs(project, tmp_path):
    """When mark_run is given a graph with provenance-bearing nodes, the record
    includes per-node environment entries."""
    root_a = _make_package(project, tmp_path, "cenv_a",
                           dist_name=DIST_A, version="1.0", value="A")
    root_b = _make_package(project, tmp_path, "cenv_b",
                           dist_name=DIST_B, version="2.0", value="B")
    _make_chain_package(project, "cenv_a", "cenv_b")
    mode = registry.resolve(project, "chain_env_test/pipeline")[1]()
    graph = mode.graph()
    run = tmp_path / "run"
    run.mkdir()
    package_env.mark_run(run, registry.workspace_root(project) / "chain_env_test", graph=graph)
    record = json.loads((run / package_env.RUN_RECORD).read_text())
    assert "nodes" in record
    env_a = package_env.environment_for(root_a)
    env_b = package_env.environment_for(root_b)
    first_run = record["nodes"].get("first__run", {})
    second_run = record["nodes"].get("second__run", {})
    assert first_run.get("package") == "cenv_a"
    assert first_run.get("env") == str(env_a)
    assert second_run.get("package") == "cenv_b"
    assert second_run.get("env") == str(env_b)


def test_for_run_with_node_id_returns_per_node_environment(project, tmp_path):
    """for_run(workdir, node_id=...) returns the node's own environment, not
    the run-level one."""
    root_a = _make_package(project, tmp_path, "cenv_na",
                           dist_name=DIST_A, version="1.0", value="A")
    root_b = _make_package(project, tmp_path, "cenv_nb",
                           dist_name=DIST_B, version="2.0", value="B")
    _make_chain_package(project, "cenv_na", "cenv_nb")
    mode = registry.resolve(project, "chain_env_test/pipeline")[1]()
    graph = mode.graph()
    run = tmp_path / "run"
    run.mkdir()
    package_env.mark_run(run, None, graph=graph)
    env_a = package_env.environment_for(root_a)
    env_b = package_env.environment_for(root_b)
    assert package_env.for_run(run) is None  # run-level: no package
    assert package_env.for_run(run, node_id="first__run") == env_a
    assert package_env.for_run(run, node_id="second__run") == env_b
    assert package_env.for_run(run, node_id="unknown") is None  # falls back to run-level


# ── each stage's op gets its own library (walker + spine) ────────────────


@pytest.mark.parametrize("runtime", ["walker", pytest.param("spine", marks=needs_spine)])
def test_chain_each_stage_sees_own_library(project, tmp_path, runtime):
    """[walker] / [spine] A chain of two packages with different libraries: each op
    sees its own package's library value, not the other's."""
    _make_package(project, tmp_path, f"cenv_{runtime[0]}a",
                  dist_name=DIST_A, version="1.0", value="value_a")
    _make_package(project, tmp_path, f"cenv_{runtime[0]}b",
                  dist_name=DIST_B, version="2.0", value="value_b")
    _make_chain_package(project, f"cenv_{runtime[0]}a", f"cenv_{runtime[0]}b")
    mode = registry.resolve(project, "chain_env_test/pipeline")[1]()
    run = tmp_path / "run"
    if runtime == "walker":
        result = mode.run(run)
        assert result.exit_ok, result.error
        facts = result.facts
    else:
        from refactory_dsh import lowering, run_confine
        state = mode.state_dict()
        run.mkdir(parents=True, exist_ok=True)
        run_confine.mark_run(run, mode, graph=mode.graph())
        lowering.write_declarations(state, run)
        graph_path, _ = lowering.write_mode_graph(
            state, tmp_path / "graphs", name="chain-env")
        env = {
            **os.environ,
            "REFACTORY_WORKDIR": str(run),
            "PYTHONPATH": f"{SOURCE_ROOT}:{HERE}",
            "PATH": f"{PYTHON_BIN}:{os.environ.get('PATH', '')}",
        }
        done = subprocess.run(
            [str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT),
             str(graph_path), str(run), f"{PYTHON_BIN}/python", "60000"],
            capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=180,
            env=env)
        assert done.returncode == 0, done.stderr[-2000:]
        facts = json.loads((run / "facts.json").read_text())
    pkg_a = f"cenv_{runtime[0]}a"
    pkg_b = f"cenv_{runtime[0]}b"
    assert facts.get(f"first__{pkg_a}_lib_value") == "value_a"
    assert facts.get(f"second__{pkg_b}_lib_value") == "value_b"


# ── spine: evaluate_on_dsh writes per-node map ──────────────────────────


def test_evaluate_on_dsh_records_per_node_environments(project, tmp_path, monkeypatch):
    """The spine entry point (evaluate_on_dsh) calls mark_run with the chain graph,
    so the run record contains per-node environment entries."""
    from refactory_dsh import dsh_runtime

    root_a = _make_package(project, tmp_path, "cenv_da",
                           dist_name=DIST_A, version="1.0", value="A")
    root_b = _make_package(project, tmp_path, "cenv_db",
                           dist_name=DIST_B, version="2.0", value="B")
    _make_chain_package(project, "cenv_da", "cenv_db")
    mode = registry.resolve(project, "chain_env_test/pipeline")[1]()
    run = tmp_path / "run"

    def started(state, workdir, **kwargs):
        raise RuntimeError("stopped before DSH")

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", started)
    with pytest.raises(RuntimeError, match="stopped before DSH"):
        dsh_runtime.evaluate_on_dsh(mode, mode.state_dict(), run)
    record = json.loads((run / package_env.RUN_RECORD).read_text())
    assert "nodes" in record
    env_a = package_env.environment_for(root_a)
    env_b = package_env.environment_for(root_b)
    assert record["nodes"]["first__run"]["env"] == str(env_a)
    assert record["nodes"]["second__run"]["env"] == str(env_b)


# ── agent: each stage's model client gets its own PATH (model.py:1455) ──


def test_chain_agent_node_gets_per_node_path(project, tmp_path):
    """An agent in a chain stage gets its own package's environment on PATH:
    python from that PATH imports the stage's library, not another's.
    Exercises the node_id= addition at model.py:1455."""
    from refactory_dsh.model import DshModelClient

    _make_package(project, tmp_path, "cenv_ma",
                  dist_name=DIST_A, version="1.0", value="agent_a")
    _make_package(project, tmp_path, "cenv_mb",
                  dist_name=DIST_B, version="2.0", value="agent_b")
    _make_chain_package(project, "cenv_ma", "cenv_mb")
    mode = registry.resolve(project, "chain_env_test/pipeline")[1]()
    run = tmp_path / "run"
    run.mkdir()
    package_env.mark_run(run, None, graph=mode.graph())
    client = DshModelClient(worker_backend="dsh", provider="p", model="m",
                            dsh_cli=str(tmp_path / "dsh"), attempts=1, timeout_s=60)
    import_a = DIST_A.replace("-", "_")
    import_b = DIST_B.replace("-", "_")
    for node_id, import_name, expected in [
        ("first__run", import_a, "agent_a"),
        ("second__run", import_b, "agent_b"),
    ]:
        agent_env = client.for_node(node_id)._environment(target_workdir=run)
        result = subprocess.run(
            ["python", "-c", f"import {import_name}; print({import_name}.VALUE)"],
            capture_output=True, text=True, env=agent_env)
        assert result.stdout.strip() == expected, (
            f"node {node_id}: expected {expected!r}, got stdout={result.stdout!r} "
            f"stderr={result.stderr[:200]}")


# ── sealed step: each stage's step_environment resolves its own env (seal.py:455) ──


def test_chain_sealed_step_gets_per_node_env(project, tmp_path):
    """A sealed step in a chain stage gets its own package's tool environment.
    Exercises the node_id= addition at seal.py:455."""
    from refactory_dsh import seal

    root_a = _make_package(project, tmp_path, "cenv_la",
                           dist_name=DIST_A, version="1.0", value="sealed_a")
    root_b = _make_package(project, tmp_path, "cenv_lb",
                           dist_name=DIST_B, version="2.0", value="sealed_b")
    _make_chain_package(project, "cenv_la", "cenv_lb")
    mode = registry.resolve(project, "chain_env_test/pipeline")[1]()
    run = tmp_path / "run"
    run.mkdir()
    package_env.mark_run(run, None, graph=mode.graph())
    env_a = package_env.environment_for(root_a)
    env_b = package_env.environment_for(root_b)
    import_a = DIST_A.replace("-", "_")
    import_b = DIST_B.replace("-", "_")
    for node_id, expected_env, import_name, expected in [
        ("first__run", env_a, import_a, "sealed_a"),
        ("second__run", env_b, import_b, "sealed_b"),
    ]:
        found = seal.step_environment(run, node_id=node_id)
        assert found is not None, f"step_environment returned None for {node_id}"
        who, environment, own_env = found
        assert own_env == str(expected_env)
        result = subprocess.run(
            [environment.python(), "-c",
             f"import {import_name}; print({import_name}.VALUE)"],
            capture_output=True, text=True)
        assert result.stdout.strip() == expected, (
            f"node {node_id}: expected {expected!r}, got stdout={result.stdout!r} "
            f"stderr={result.stderr[:200]}")


# ── single-mode run is unchanged ────────────────────────────────────────


def test_single_mode_run_unchanged(project, tmp_path):
    """A single-mode run (not a chain) uses the run-level environment as before."""
    root = _make_package(project, tmp_path, "cenv_single",
                         dist_name=DIST_A, version="1.0", value="single_ok")
    mode = registry.resolve(project, "cenv_single/step")[1]()
    run = tmp_path / "run"
    result = mode.run(run)
    assert result.exit_ok, result.error
    assert result.facts.get("cenv_single_lib_value") == "single_ok"
    record = json.loads((run / package_env.RUN_RECORD).read_text())
    assert "nodes" not in record or not record["nodes"]


# ── unbuildable stage ───────────────────────────────────────────────────


def test_unbuildable_stage_gives_informative_error(project, tmp_path):
    """When a chain component's package can't build its environment, the error
    names the stage, the package, and the reason."""
    root = registry.workspace_root(project) / "cenv_broken"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh import nn\n"
        "from .mode import Step\n\n"
        "PACKAGE = nn.Package(name='cenv_broken', description='broken',\n"
        "                     modes=(Step,))\n"
    )
    (root / "mode.py").write_text(
        "from refactory_dsh import nn\n\n"
        "class Step(nn.Mode):\n"
        "    name = 'step'\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('run', 'op', call='json:dumps', writes=('out.txt',)))\n"
        "        return g\n"
    )
    (root / "ops.py").write_text("pass\n")
    (root / package_env.REQUIREMENTS).write_text(
        "this-package-does-not-exist-at-all-12345\n"
    )
    _make_package(project, tmp_path, "cenv_ok",
                  dist_name=DIST_A, version="1.0", value="ok")
    chain_root = registry.workspace_root(project) / "chain_broken_test"
    chain_root.mkdir(parents=True)
    (chain_root / "__init__.py").write_text(
        "from refactory_dsh import nn\n"
        "from .mode import Pipeline\n\n"
        "PACKAGE = nn.Package(name='chain_broken_test', description='test',\n"
        "                     modes=(Pipeline,))\n"
    )
    (chain_root / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        "from refactory_dsh.nn.chain import Chain, Component\n\n"
        "class Pipeline(nn.Mode):\n"
        "    name = 'pipeline'\n"
        "    def build(self):\n"
        "        chain = Chain(self)\n"
        "        chain.add(Component('good', 'cenv_ok/step'))\n"
        "        chain.add(Component('bad', 'cenv_broken/step'))\n"
        "        return chain.compile()\n"
    )
    with pytest.raises(ChainError, match=r"stage 'bad'.*package 'cenv_broken'"):
        registry.resolve(project, "chain_broken_test/pipeline")[1]()
