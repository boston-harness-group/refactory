"""A package's own libraries (`package_env`): declared in its ``requirements.txt``, built
once outside any sandbox, used only in the processes its steps run in, on both runtimes.

The library is a wheel written here (no network: ``UV_OFFLINE``), so the tests show a
step importing something refactory itself does not have."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from refactory_dsh import package_env, registry

DEP = "refactory_envprobe_dep"
DIST = "refactory-envprobe-dep"

_INIT = '''\
from refactory_dsh import nn
from .mode import Probe

PACKAGE = nn.Package(name="{name}", description="a step that uses its own library",
                     modes=(Probe,))
'''
_MODE = '''\
from refactory_dsh import nn
{mode_import}

class Probe(nn.Mode):
    name = "probe"
    description = "one op that imports the package's own library"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("probe", "op", call="refactory_packages.{name}.ops:probe",
                          writes=("probe.txt",), produces=("dep_value",)))
        return graph

    def score(self, run):
        return 1.0 if run.facts.get("dep_value") == "from-the-package-env" else 0.0
'''
_OPS = f'''\
def probe(ctx):
    import {DEP}

    ctx.write_text("probe.txt", {DEP}.VALUE)
    return {{"dep_value": {DEP}.VALUE}}
'''


def _wheel(directory: Path, *, requires: tuple[str, ...] = ()) -> Path:
    """A pure-Python wheel of ``DEP`` (``VALUE = "from-the-package-env"``)."""
    files = {f"{DEP}/__init__.py": 'VALUE = "from-the-package-env"\n',
             f"{DEP}-1.0.dist-info/METADATA": "Metadata-Version: 2.1\n"
             f"Name: {DIST}\nVersion: 1.0\n" + "".join(f"Requires-Dist: {r}\n" for r in requires),
             f"{DEP}-1.0.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: test\n"
             "Root-Is-Purelib: true\nTag: py3-none-any\n"}
    record = []
    for name, text in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=")
        record.append(f"{name},sha256={digest.decode()},{len(text.encode())}")
    record.append(f"{DEP}-1.0.dist-info/RECORD,,")
    path = directory / f"{DEP}-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
        archive.writestr(f"{DEP}-1.0.dist-info/RECORD", "\n".join(record) + "\n")
    return path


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


def _package(project: Path, tmp_path: Path, name: str, *, requirements: str | None,
             mode_import: str = "", mode_text: str = "") -> Path:
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_INIT.format(name=name))
    (root / "mode.py").write_text(mode_text or _MODE.format(name=name, mode_import=mode_import))
    (root / "ops.py").write_text(_OPS)
    if requirements is not None:
        (root / package_env.REQUIREMENTS).write_text(requirements)
    return root


def _requires_dep(tmp_path: Path, **kwargs) -> str:
    return f"{DIST} @ {_wheel(tmp_path, **kwargs).as_uri()}\n"


def test_refactory_itself_does_not_have_the_library():
    assert importlib.util.find_spec(DEP) is None


def test_a_package_without_requirements_needs_no_environment(project, tmp_path):
    root = _package(project, tmp_path, "plain_probe", requirements=None)
    assert package_env.ensure(root) is None
    assert package_env.activate_for("refactory_packages.plain_probe.ops:probe") is None


def test_a_step_imports_its_packages_own_library_on_the_walker(project, tmp_path):
    """Loading the package builds its environment; the step, in its own process, imports
    the library first on its path; refactory's own process never has it."""
    _package(project, tmp_path, "env_probe", requirements=_requires_dep(tmp_path))
    mode = registry.resolve(project, "env_probe/probe")[1]
    env = package_env.environment_for(registry.workspace_root(project) / "env_probe")
    assert env is not None and (env / package_env.MARKER).is_file()
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error
    assert result.facts.get("dep_value") == "from-the-package-env"
    assert importlib.util.find_spec(DEP) is None, "the library leaked into refactory's process"


def test_two_packages_with_the_same_libraries_share_one_environment(project, tmp_path):
    requirements = _requires_dep(tmp_path)
    one = _package(project, tmp_path, "env_one", requirements=requirements)
    two = _package(project, tmp_path, "env_two", requirements=requirements)
    assert package_env.ensure(one) == package_env.ensure(two)


def test_a_step_whose_environment_is_not_built_says_how_to_build_it(project, tmp_path):
    _package(project, tmp_path, "env_unbuilt", requirements=_requires_dep(tmp_path))
    registry.install_workspace(project)  # as a step's process has it, without loading it
    with pytest.raises(package_env.PackageEnvError, match="not built"):
        package_env.activate_for("refactory_packages.env_unbuilt.ops:probe")


def test_a_library_that_clashes_with_refactorys_own_fails_at_build_time(project, tmp_path):
    """The lock is constrained to refactory's own versions: a library that needs another
    version of one of them is refused while building, naming it."""
    clash = "pyyaml<1" if importlib.util.find_spec("yaml") else "pytest<1"
    root = _package(project, tmp_path, "env_clash",
                    requirements=_requires_dep(tmp_path, requires=(clash,)))
    with pytest.raises(package_env.PackageEnvError) as caught:
        package_env.ensure(root)
    assert clash.split("<")[0] in str(caught.value).lower()


def test_mode_py_importing_a_declared_library_is_told_where_it_belongs(project, tmp_path):
    _package(project, tmp_path, "env_badmode", requirements=_requires_dep(tmp_path),
             mode_import=f"import {DEP}  # wrong place: refactory reads mode.py itself")
    with pytest.raises(registry.PackageError, match="import it in the steps that use it"):
        registry.load("env_badmode", project)


def test_a_sandboxed_run_is_told_the_real_cache(project, tmp_path, monkeypatch):
    """A sandboxed run's HOME is its own folder: it is handed the cache the parent resolved,
    through the sandbox's environment allowlist."""
    from refactory_dsh import sandbox

    monkeypatch.delenv(package_env.ROOT_ENV)
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home-refactory"))
    result = sandbox.run_sandboxed(
        "import os, json; print(json.dumps({'root': os.environ.get('REFACTORY_PACKAGE_ENVS')}))",
        workdir=tmp_path)
    seen = json.loads(result.stdout.strip().splitlines()[-1])["root"]
    assert seen == str((tmp_path / "home-refactory" / "package-envs").resolve())


def test_a_step_imports_its_packages_own_library_on_the_spine(project, tmp_path):
    """The same step through the real spine: its ``python -m refactory_dsh.run`` puts the
    package's environment first, as the walker's child does."""
    import os
    import subprocess

    from test_livemath_blocks import DRAIN_AGENT, NODE, PYTHON_BIN, REPO_ROOT, needs_spine

    if needs_spine.args[0]:
        pytest.skip(needs_spine.kwargs["reason"])
    from refactory_dsh import lowering

    _package(project, tmp_path, "env_spine", requirements=_requires_dep(tmp_path))
    mode = registry.resolve(project, "env_spine/probe")[1]
    state = mode().state_dict()
    workdir = tmp_path / "spine-run"
    workdir.mkdir()
    lowering.write_declarations(state, workdir)
    graph_path, _ = lowering.write_mode_graph(state, tmp_path / "graphs", name="env-spine")
    source_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "REFACTORY_WORKDIR": str(workdir),
           "PYTHONPATH": f"{source_root}:{Path(__file__).resolve().parent}",
           "PATH": f"{PYTHON_BIN}:{os.environ.get('PATH', '')}"}
    done = subprocess.run([str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path),
                           str(workdir), f"{PYTHON_BIN}/python", "60000"],
                          capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=180, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads((workdir / "facts.json").read_text()).get("dep_value") == "from-the-package-env"


def test_a_package_with_its_own_libraries_is_never_preloaded_into_the_forkserver(project, tmp_path):
    """The walker's forkserver pre-imports ops modules; one of a package with its own
    libraries would import them without the package's environment (a different version, or
    none), so it is left out and imported only in the step's own process."""
    from refactory_dsh.nn.executor import op_child

    _package(project, tmp_path, "env_preload", requirements=_requires_dep(tmp_path))
    _package(project, tmp_path, "plain_preload", requirements=None)
    for name in ("env_preload", "plain_preload"):
        mode = registry.resolve(project, f"{name}/probe")[1]
        op_child._ensure_forkserver_preload(mode().graph())
    assert "refactory_packages.plain_preload.ops" in op_child._forkserver_modules
    assert "refactory_packages.env_preload.ops" not in op_child._forkserver_modules


def test_an_ops_module_that_imports_its_library_at_the_top_runs_on_the_walker(project, tmp_path):
    """A module-level import, as most code is written: the step's process imports the
    module only after the environment is first on its path."""
    root = _package(project, tmp_path, "env_toplevel", requirements=_requires_dep(tmp_path))
    (root / "ops.py").write_text(
        f"import {DEP}\n\n\ndef probe(ctx):\n"
        f"    ctx.write_text(\"probe.txt\", {DEP}.VALUE)\n"
        f"    return {{\"dep_value\": {DEP}.VALUE}}\n")
    mode = registry.resolve(project, "env_toplevel/probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error
    assert result.facts.get("dep_value") == "from-the-package-env"


# ── the run's agents ─────────────────────────────────────────────────────


HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parent
#: Each runtime: the walker in process, and the TS spine's drain where it is installed.
_SPINE_READY = (package_env.shutil.which("node") is not None and (
    SOURCE_ROOT.parent / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists())
RUNTIMES = ["walker", pytest.param("spine", marks=pytest.mark.skipif(
    not _SPINE_READY, reason="the spine drain needs Node and the installed workspace (pnpm install)"))]

_AGENT_MODE = '''\
from refactory_dsh import nn


class Probe(nn.Mode):
    name = "probe"
    description = "one agent of a package with its own library"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("solve", "agent", prompt_template="Use the library.",
                          writes=("answer.txt",), produces=("answer",){extra}))
        return graph
'''

#: A stand-in DSH: records the PATH and VIRTUAL_ENV its process got, and what ``python``
#: on that PATH imports, as the agent's shell would run it.
_FAKE_DSH = f'''import json, os, subprocess, sys
sys.stdin.read()
probe = subprocess.run(["python", "-c", "import {DEP}; print({DEP}.VALUE)"],
                       capture_output=True, text=True)
with open(os.environ["PROBE_LOG"], "a") as log:
    log.write(json.dumps({{"PATH": os.environ.get("PATH", ""),
                          "VIRTUAL_ENV": os.environ.get("VIRTUAL_ENV"),
                          "imported": probe.stdout.strip()}}) + "\\n")
print("right")
'''

#: A stand-in DSH for a sealed step: runs each probe through the runner its patch gives
#: DSH's sandbox provider, as DSH's bash tool would, and writes the step's answer.
_SEALED_DSH = '''import json, pathlib, subprocess, sys
last = max(i for i, arg in enumerate(sys.argv) if arg == "--patch")
patch = json.loads(pathlib.Path(sys.argv[last + 1]).read_text())
runner = next(row["config"]["runnerCommand"] for row in patch if row.get("id") == "sandbox")
def bash(script):
    done = subprocess.run([*runner, "--ro-bind", "/", "/", "--", "bash", "-c", script],
                          cwd=pathlib.Path.cwd(), capture_output=True, text=True, timeout=60)
    return {"status": done.returncode, "out": done.stdout.strip()}
pathlib.Path("answer.txt").write_text(json.dumps({
    "imported": bash("python3 -c 'import DEP; print(DEP.VALUE)'"),
    "which": bash("command -v python3"),
    "write": bash("touch ENV/written-by-the-step"),
}))
'''.replace("DEP", DEP)


def _cli(tmp_path: Path, text: str) -> Path:
    script = tmp_path / "fake_dsh.py"
    script.write_text(text)
    cli = tmp_path / "dsh"
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    return cli


def _client(cli: Path):
    from refactory_dsh.model import DshModelClient

    return DshModelClient(worker_backend="dsh", provider="p", model="m", dsh_cli=str(cli),
                          attempts=1, timeout_s=60)


def _drain(graphs: Path):
    """``dsh_runtime.run_on_dsh`` through the real TS spine drain, its agent nodes lowered
    to worker dispatches as `run_on_dsh` lowers them."""
    from refactory_dsh import lowering, workers
    from refactory_dsh.dsh_runtime import FACTS, DshRun

    from test_livemath_blocks import DRAIN_AGENT, NODE, PYTHON_BIN, REPO_ROOT

    def run_on_dsh(state, workdir, *, name="mode", model=None, **_kwargs):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        lowering.write_declarations(state, workdir)
        context = model.context() if model is not None else None
        transform = None if context is None else (lambda workflow: workers.lower_workflow(
            workflow, workdir, context, lowering.node_declarations(state)))
        graph_path, _ = lowering.write_mode_graph(state, graphs, name=name, transform=transform)
        responses = graphs / "responses.json"
        responses.write_text("{}")
        env = {key: value for key, value in os.environ.items()
               if key != "REFACTORY_WORKER_CONTEXT"}
        env.update(REFACTORY_WORKDIR=str(workdir), PYTHONPATH=f"{SOURCE_ROOT}:{HERE}",
                   PATH=f"{PYTHON_BIN}:{env.get('PATH', '')}", **lowering.knob_environment(state))
        done = subprocess.run([str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path),
                               str(workdir), f"{PYTHON_BIN}/python", "60000", str(responses)],
                              capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=300,
                              env=env)
        facts_path = workdir / FACTS
        return DshRun(facts=json.loads(facts_path.read_text()) if facts_path.exists() else {},
                      workdir=workdir, returncode=done.returncode, stdout=done.stdout,
                      stderr=done.stderr)

    return run_on_dsh


def _run(runtime: str, mode, run: Path, tmp_path: Path, monkeypatch, client=None):
    """One run of ``mode`` from its start, as each runtime starts one."""
    if runtime == "walker":
        result = mode.run(run, model=client)
        assert result.exit_ok, result.error
        return result
    from refactory_dsh import dsh_runtime

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", _drain(tmp_path / "graphs"))
    result = dsh_runtime.evaluate_on_dsh(mode, mode.state_dict(), run,
                                         **({"model": client} if client is not None else {}))
    assert result.exit_ok, result.error
    return result


@pytest.mark.parametrize("runtime", ["walker", "spine-start"])
def test_the_run_start_records_the_packages_environment_for_its_agents(
        project, tmp_path, monkeypatch, runtime):
    """Both runtimes' run starts (`Mode.run`, `evaluate_on_dsh`) record the environment of
    the mode's package in the run, and a package that declares none clears a record a
    folder kept from an earlier run."""
    from refactory_dsh import dsh_runtime

    _package(project, tmp_path, "env_marked", requirements=_requires_dep(tmp_path))
    _package(project, tmp_path, "plain_marked", requirements=None)
    run = tmp_path / "run"
    seen = []

    def started(state, workdir, **kwargs):
        seen.append(package_env.for_run(workdir))
        raise RuntimeError("stopped before DSH")

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", started)
    for name in ("env_marked", "plain_marked"):
        mode = registry.resolve(project, f"{name}/probe")[1]()
        if runtime == "walker":
            mode.run(run)  # plain_marked's op cannot import the library: only its start counts
            seen.append(package_env.for_run(run))
        else:
            with pytest.raises(RuntimeError, match="stopped before DSH"):
                dsh_runtime.evaluate_on_dsh(mode, mode.state_dict(), run)
    env = package_env.environment_for(registry.workspace_root(project) / "env_marked")
    assert seen == [env, None]
    assert json.loads((run / package_env.RUN_RECORD).read_text())["env"] is None


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_agent_with_tools_finds_its_packages_library_on_its_path(
        project, tmp_path, monkeypatch, runtime):
    """[walker] / [spine] An agent of a package that declares libraries runs with the
    environment's ``bin`` first on its PATH and VIRTUAL_ENV naming it, so ``python`` in its
    shell imports the library; refactory's own process never has it."""
    _package(project, tmp_path, "env_agent", requirements=_requires_dep(tmp_path),
             mode_text=_AGENT_MODE.format(extra=""))
    mode = registry.resolve(project, "env_agent/probe")[1]()
    env = package_env.environment_for(registry.workspace_root(project) / "env_agent")
    log = tmp_path / "probe.jsonl"
    monkeypatch.setenv("PROBE_LOG", str(log))
    _run(runtime, mode, tmp_path / "run", tmp_path, monkeypatch, _client(_cli(tmp_path, _FAKE_DSH)))
    [call] = [json.loads(line) for line in log.read_text().splitlines()]
    assert call["PATH"].split(os.pathsep)[0] == str(env / "bin")
    assert call["VIRTUAL_ENV"] == str(env)
    assert call["imported"] == "from-the-package-env"
    assert importlib.util.find_spec(DEP) is None


def test_an_agent_of_a_package_without_libraries_keeps_its_path(project, tmp_path, monkeypatch):
    _package(project, tmp_path, "plain_agent", requirements=None,
             mode_text=_AGENT_MODE.format(extra=""))
    mode = registry.resolve(project, "plain_agent/probe")[1]()
    log = tmp_path / "probe.jsonl"
    monkeypatch.setenv("PROBE_LOG", str(log))
    _run("walker", mode, tmp_path / "run", tmp_path, monkeypatch,
         _client(_cli(tmp_path, _FAKE_DSH)))
    [call] = [json.loads(line) for line in log.read_text().splitlines()]
    assert str(package_env.envs_root()) not in call["PATH"] and call["imported"] == ""


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_run_without_libraries_nested_in_a_run_with_them_does_not_inherit_its_environment(
        project, tmp_path, monkeypatch, runtime):
    """[walker] / [spine] Every run start writes its own record, ``"env": null`` for a package
    that declares no libraries, so an agent of a run started inside another run's folder
    finds its own run's answer first, never the outer run's environment."""
    outer_root = _package(project, tmp_path, "env_outer", requirements=_requires_dep(tmp_path))
    env = package_env.ensure(outer_root)
    outer = tmp_path / "outer"
    package_env.mark_run(outer, outer_root)
    _package(project, tmp_path, "plain_inner", requirements=None,
             mode_text=_AGENT_MODE.format(extra=""))
    mode = registry.resolve(project, "plain_inner/probe")[1]()
    log = tmp_path / "probe.jsonl"
    monkeypatch.setenv("PROBE_LOG", str(log))
    inner = outer / "runs" / "inner"
    _run(runtime, mode, inner, tmp_path, monkeypatch, _client(_cli(tmp_path, _FAKE_DSH)))
    [call] = [json.loads(line) for line in log.read_text().splitlines()]
    assert str(env) not in call["PATH"], call["PATH"]
    assert call["VIRTUAL_ENV"] != str(env) and call["imported"] == ""
    assert package_env.for_run(inner) is None and package_env.for_run(outer) == env


def test_a_workspaces_own_path_does_not_take_the_environment_away(project, tmp_path):
    """A workspace's environment (a scratch folder's PATH, its VIRTUAL_ENV removed) is laid
    over the agent's last but one: the package's environment still leads."""
    root = _package(project, tmp_path, "env_overlay", requirements=_requires_dep(tmp_path))
    env = package_env.ensure(root)
    run = tmp_path / "run"
    package_env.mark_run(run, root)
    client = _client(tmp_path / "dsh")
    client._env_overrides = {"PATH": "/usr/bin:/bin", "VIRTUAL_ENV": None, "HOME": str(tmp_path)}
    seen = client._environment(target_workdir=run / "passes" / "data" / "0_a")
    assert seen["PATH"].split(os.pathsep) == [str(env / "bin"), "/usr/bin", "/bin"]
    assert seen["VIRTUAL_ENV"] == str(env)


def test_a_run_whose_recorded_environment_is_gone_says_how_to_build_it(project, tmp_path):
    root = _package(project, tmp_path, "env_gone", requirements=_requires_dep(tmp_path))
    env = package_env.ensure(root)
    run = tmp_path / "run"
    package_env.mark_run(run, root)
    (env / package_env.MARKER).unlink()
    with pytest.raises(package_env.PackageEnvError, match="is not built"):
        _client(tmp_path / "dsh")._environment(target_workdir=run)


def test_a_confined_command_imports_the_library_and_cannot_write_the_environment(
        project, tmp_path, monkeypatch):
    """Through the shield a built mode's agents run under (`run_confine.shield`): the
    environment, outside the run, is read only there, and ``python`` on the agent's PATH
    imports the library. The cache sits outside /tmp and /dev, as refactory's home does: the
    shield gives each command a /tmp of its own, and bubblewrap a /dev."""
    import tempfile

    from refactory_dsh import run_confine, workspace

    kind = workspace.confinement({"worker_backend": "dsh"}, SOURCE_ROOT.parent)[0]
    if not kind:
        pytest.skip("nothing on this machine can confine a command")
    # Beside the checkout: outside /tmp, and not under /dev, which bubblewrap gives afresh.
    cache = Path(tempfile.mkdtemp(dir=SOURCE_ROOT.parent, prefix=".envs-"))
    try:
        monkeypatch.setenv(package_env.ROOT_ENV, str(cache))
        root = _package(project, tmp_path, "env_confined", requirements=_requires_dep(tmp_path))
        env = package_env.ensure(root)
        run = tmp_path / "run"
        (run / ".refactory").mkdir(parents=True)
        (run / ".refactory" / "run-config.json").write_text("{}")
        run_confine.mark(run, package="env_confined", by=run_confine.ORIGIN)
        # What the shield covers of the person's home is `run_confine`'s own test's subject.
        monkeypatch.setattr(run_confine, "_credential_paths", lambda *granted, **how: [])
        runner, why = run_confine.shield(kind, SOURCE_ROOT.parent, run_confine.find(run), run)
        if runner is None:
            pytest.skip(why)
        shell = package_env.agent_environment(dict(os.environ), env)
        node = shutil.which("node")
        harness = Path(__file__).with_name("run_fence_test.mjs")
        if node is None or not (SOURCE_ROOT.parent / "node_modules" / ".pnpm").is_dir():
            pytest.skip("DSH's sandbox provider needs Node and the installed workspace")
        commands = [f"python -c 'import {DEP}; print({DEP}.VALUE)'",
                    f"touch {env}/written-by-the-agent",
                    "touch ok.txt"]
        # Through DSH's own provider with the shield as its runner, as a worker's commands
        # run (`run_confine`'s own test does the same), whichever runner this machine has.
        request = tmp_path / "request.json"
        request.write_text(json.dumps({
            "run": str(run), "commands": commands, "runner": list(runner),
            "env": {**run_confine.find(run).environment(), "PATH": shell["PATH"],
                    "VIRTUAL_ENV": shell["VIRTUAL_ENV"]}}))
        done = subprocess.run([node, str(harness), str(SOURCE_ROOT.parent), str(request), "provider"],
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-3000:]
        imported, written, ok = json.loads(done.stdout.strip().splitlines()[-1])["results"]
        assert imported["stdout"].strip() == "from-the-package-env", imported["stderr"][-2000:]
        assert written["status"] != 0 and not (env / "written-by-the-agent").exists()
        assert ok["status"] == 0 and (run / "ok.txt").is_file(), ok["stderr"][-1000:]
    finally:
        package_env.shutil.rmtree(cache, ignore_errors=True)


# ── sealed steps ─────────────────────────────────────────────────────────


def _sealable() -> None:
    from refactory_dsh import seal

    ok, why = seal.available()
    if not ok:
        pytest.skip(f"no seal here: {why}")


@pytest.fixture
def home_cache(project, monkeypatch) -> Path:
    """The environments' cache at its default place, inside refactory's home: the seal binds
    a package's own environment there and nothing else of refactory's home."""
    from refactory_dsh.paths import refactory_home

    cache = refactory_home() / "package-envs"
    monkeypatch.setenv(package_env.ROOT_ENV, str(cache))
    return cache


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_sealed_agent_runs_its_packages_interpreter_bound_read_only(
        project, home_cache, tmp_path, monkeypatch, runtime):
    """[walker] / [spine] A sealed step whose Task declares no interpreter runs the
    package's own environment as ``python3``: the library imports, and the environment,
    inside refactory's home, is bound read only."""
    _sealable()
    _package(project, tmp_path, "env_sealed", requirements=_requires_dep(tmp_path),
             mode_text=_AGENT_MODE.format(extra=', tools=("bash",), workspace="scratch"'))
    mode = registry.resolve(project, "env_sealed/probe")[1]()
    env = package_env.environment_for(registry.workspace_root(project) / "env_sealed")
    assert env.is_relative_to(home_cache)
    run = tmp_path / "run"
    cli = _cli(tmp_path, _SEALED_DSH.replace("ENV", str(env)))
    _run(runtime, mode, run, tmp_path, monkeypatch, _client(cli))
    answer = json.loads((run / "answer.txt").read_text())
    assert answer["imported"] == {"status": 0, "out": "from-the-package-env"}, answer
    assert answer["write"]["status"] != 0 and not (env / "written-by-the-step").exists()


def test_the_tasks_tool_environment_wins_over_the_packages(project, home_cache, tmp_path):
    from refactory_dsh import seal
    from refactory_dsh.items import PASS_MARKER

    root = _package(project, tmp_path, "env_task", requirements=_requires_dep(tmp_path))
    env = package_env.ensure(root)
    run = tmp_path / "run"
    package_env.mark_run(run, root)
    item = run / "passes" / "data" / "0_a"
    (item / PASS_MARKER).parent.mkdir(parents=True)
    assert seal.step_environment(item)[2] == str(env)
    (item / PASS_MARKER).write_text(json.dumps({"task": "item_files_ops:ToolEnvTask"}))
    who, environment, own = seal.step_environment(item)
    assert (who, own) == ("item_files_ops:ToolEnvTask", "")
    assert environment.summary.startswith("python3 (and python) = the tests' own interpreter")


def test_only_a_built_package_environment_is_let_inside_refactorys_home(
        project, home_cache, tmp_path):
    """The seal still refuses an interpreter inside refactory's home that is not a built
    package environment under the cache, however the step names it."""
    from refactory_dsh import seal
    from refactory_dsh.paths import refactory_home

    root = _package(project, tmp_path, "env_home", requirements=_requires_dep(tmp_path))
    env = package_env.ensure(root)
    ws = tmp_path / "ws"
    ws.mkdir()
    made = seal.tool_path(str(env / "bin" / "python"), tmp_path / "bin", workspace=ws,
                          own_env=str(env))
    assert str(env) in made.reads
    with pytest.raises(seal.SealError, match="refactory"):
        seal.tool_path(str(env / "bin" / "python"), tmp_path / "bin", workspace=ws)
    fake = refactory_home() / "not-an-env"
    package_env.shutil.copytree(env, fake, symlinks=True)
    with pytest.raises(seal.SealError, match="not a built package environment"):
        seal.tool_path(str(fake / "bin" / "python"), tmp_path / "bin", workspace=ws,
                       own_env=str(fake))


def test_a_sealed_code_step_imports_its_packages_library(project, home_cache, tmp_path):
    """A sealed script step (`snippet.sealed_execute`) whose Task declares no interpreter runs
    the package's own environment: ``import`` of a declared library works."""
    from refactory_dsh import snippet

    _sealable()
    root = _package(project, tmp_path, "env_script", requirements=_requires_dep(tmp_path))
    package_env.ensure(root)
    run = tmp_path / "run"
    package_env.mark_run(run, root)
    code = (f"import {DEP}\n\n\ndef main(inp):\n"
            f"    return {{'facts': {{'value': {DEP}.VALUE}}, 'files': {{}}}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}}, workdir=run,
                                    node_id="uses_dep")
    assert result["facts"]["value"] == "from-the-package-env"


# ── the outer loop ───────────────────────────────────────────────────────


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_an_outer_loop_scores_a_step_that_imports_its_packages_library(
        project, tmp_path, monkeypatch, runtime):
    """[walker] / [spine] One evaluation of the outer loop on a workspace package whose op
    imports its own declared library: the seed runs, imports it, and scores 1."""
    from refactory_dsh import dsh_runtime
    from refactory_dsh.loop import Loop, LoopConfig

    _package(project, tmp_path, "env_loop", requirements=_requires_dep(tmp_path))
    if runtime == "spine":
        monkeypatch.setattr(dsh_runtime, "run_on_dsh", _drain(tmp_path / "graphs"))
    loop = Loop("env_loop/probe", LoopConfig(
        epochs=1, batch_size=1, optimizer="random", seed=1, runs_root=tmp_path / "loop",
        max_evaluations=1, holdout=0.0, evaluator="dsh" if runtime == "spine" else "walker"),
        project=project)
    loop.run()
    seed = loop.population[0]
    assert seed.parent is None and seed.score == 1.0, (seed.score, loop.population)
    assert importlib.util.find_spec(DEP) is None


@pytest.mark.skipif(hasattr(__import__("os"), "geteuid") and __import__("os").geteuid() == 0,
                    reason="root ignores mode bits, so a read-only cache cannot be made here")
def test_a_process_that_cannot_write_the_cache_never_builds_and_says_where_to(project, tmp_path):
    """Inside a confined command the cache is read-only: an unbuilt environment is refused
    with where to build it, and a built one is still found without writing anything."""
    import os
    import stat

    root = _package(project, tmp_path, "env_confined", requirements=_requires_dep(tmp_path))
    cache = Path(os.environ[package_env.ROOT_ENV])
    cache.mkdir(parents=True, exist_ok=True)
    cache.chmod(stat.S_IRUSR | stat.S_IXUSR)  # read and enter, never write
    try:
        with pytest.raises(package_env.PackageEnvError, match="build it outside the sandbox"):
            package_env.ensure(root)
    finally:
        cache.chmod(stat.S_IRWXU)
    built = package_env.ensure(root)  # built where it may write
    cache.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert package_env.ensure(root) == built  # found again, writing nothing
    finally:
        cache.chmod(stat.S_IRWXU)
