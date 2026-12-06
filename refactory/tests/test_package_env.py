"""A package's own libraries (`package_env`): declared in its ``requirements.txt``, built
once outside any sandbox, used only in the processes its steps run in, on both runtimes.

The library is a wheel written here (no network: ``UV_OFFLINE``), so the tests show a
step importing something refactory itself does not have."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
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
             mode_import: str = "") -> Path:
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_INIT.format(name=name))
    (root / "mode.py").write_text(_MODE.format(name=name, mode_import=mode_import))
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
