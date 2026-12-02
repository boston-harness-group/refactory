"""A missing module in a built mode's run is judged by who owes it (m3, ``bookingkit``).

In d1_m3 the built mode ran its reproducer without the target repository on the import
path, the run failed with ``ModuleNotFoundError: No module named 'bookingkit'``, and a
word search filed that as an unavailable dependency: the self-check stopped instead of
sending the builder a fix-up. A module the package itself, or the target repository it
is given, provides -- or one the package imports without declaring it -- is the
product's defect. Only a module the package declares it needs (its ``tools.py``) and
that this machine lacks is unavailable.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from refactory_dsh import authoring_evidence as evidence
from refactory_dsh import create_ops, nn, registry
from tests_support import git_repo

#: The m3 failure as the smoke recorded it, and as the runtime reported the node.
M3_ERROR = "dsh run failed (exit 1): ModuleNotFoundError: No module named 'bookingkit'"
M3_NODE = ("prepare exited with code 1: ValueError: the reproducer does not exit 0 on the "
           "unmodified target (exit code 1): Traceback (most recent call last):\n"
           '  File "reproducer.py", line 6, in <module>\n'
           "    from bookingkit.rooms import Calendar\n"
           "ModuleNotFoundError: No module named 'bookingkit'")


# ── the classification, by structure ─────────────────────────────────────────────


@pytest.mark.parametrize("detail", [M3_ERROR, M3_NODE], ids=["receipt", "node-error"])
def test_a_module_the_target_provides_is_the_products_defect(detail):
    assert evidence.failure_kind(detail) == "unavailable"  # the word search, as it was
    assert evidence.module_failure_kind(
        detail, declared=frozenset(), provided=frozenset({"bookingkit"})) == "code_failure"


def test_a_module_imported_without_declaring_it_is_the_products_defect():
    assert evidence.module_failure_kind(
        M3_ERROR, declared=frozenset({"numpy"}), provided=frozenset()) == "code_failure"


def test_only_a_declared_dependency_that_is_absent_is_unavailable():
    detail = "dsh run failed (exit 1): ModuleNotFoundError: No module named 'pyvips.base'"
    assert evidence.module_failure_kind(
        detail, declared=frozenset({"pyvips"}), provided=frozenset()) == "unavailable"
    # The product's own module of that name wins over the declaration.
    assert evidence.module_failure_kind(
        detail, declared=frozenset({"pyvips"}), provided=frozenset({"pyvips"})) == "code_failure"


def test_what_else_a_failure_says_is_still_classified():
    """A missing module beside missing credentials is unavailable for the credentials;
    a timeout is still uncertain."""
    assert evidence.module_failure_kind(
        M3_ERROR + "\nno credentials for the model", declared=frozenset(),
        provided=frozenset({"bookingkit"})) == "unavailable"
    assert evidence.module_failure_kind(
        M3_ERROR, declared=frozenset({"bookingkit"}), provided=frozenset(),
        timed_out=True) == "uncertain"


def test_the_target_copy_in_the_run_provides_its_modules(tmp_path, monkeypatch):
    """`create_ops.smoke_failure_kind` reads what the product provides from the run: the
    copies of its inputs (a target repository, flat or with a src layout). Here the
    package even declares both modules; the target's copy providing them still makes
    their absence the product's defect."""
    from refactory_dsh import toolchain

    declared = tuple(toolchain.Tool(name=name, kind="python", probe=name, install="pip",
                                    why="test") for name in ("bookingkit", "srcpkg"))
    monkeypatch.setattr(toolchain, "read_tools", lambda name, project=None: declared)
    ctx = _context(tmp_path / "ctx", "m3_like_pkg")
    run = tmp_path / "smoke"
    srcpkg = M3_ERROR.replace("bookingkit", "srcpkg")
    assert create_ops.smoke_failure_kind(ctx, M3_ERROR, workdir=run) == "unavailable"
    assert create_ops.smoke_failure_kind(ctx, srcpkg, workdir=run) == "unavailable"
    for package in (run / "input-copies" / "knob-target" / "bookingkit",
                    run / "input-copies" / "knob-other" / "src" / "srcpkg"):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
    assert create_ops.smoke_failure_kind(ctx, M3_ERROR, workdir=run) == "code_failure"
    assert create_ops.smoke_failure_kind(ctx, srcpkg, workdir=run) == "code_failure"


def test_a_classification_that_fails_is_a_fix_up(tmp_path, monkeypatch):
    """Whatever goes wrong while classifying, the failure goes back to the builder."""
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    ctx = _context(tmp_path / "ctx", "m3_like_pkg", artifact=str(artifact))

    def broken(*args, **kwargs):
        raise RuntimeError("the tools declaration could not be read")

    monkeypatch.setattr(evidence, "module_failure_kind", broken)
    assert create_ops.smoke_failure_kind(ctx, M3_ERROR, workdir=tmp_path) == "code_failure"
    # And `smoke_failure`, whatever its classification raises, sends a fix-up.
    monkeypatch.setattr(create_ops, "smoke_failure_kind", broken)
    action, detail = create_ops.smoke_failure(ctx, ValueError("the new mode did not finish"))
    assert action == "repair" and "did not finish" in detail
    recorded = json.loads((ctx.workdir / "authoring-evidence.json").read_text())
    assert "could not be read" in json.dumps(recorded)


# ── a real smoke of a built mode ────────────────────────────────────────────────


def _package(project: Path, name: str, *, prepare: str, tools: str | None = None) -> None:
    """A workspace package with one op-only mode whose ``prepare`` op is ``prepare``."""
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from .mode import Fix\n\n"
        f"PACKAGE = Package(name={name!r}, modes=(Fix,), ops=('refactory_packages.{name}.ops',))\n")
    (root / "ops.py").write_text(prepare)
    (root / "mode.py").write_text(
        "from refactory_dsh import nn\n\n"
        "class Fix(nn.Mode):\n"
        "    name = 'fix'\n"
        "    knobs = {'target': ''}\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        f"        g.add(nn.Node('prepare', 'op', call='refactory_packages.{name}.ops:prepare',"
        " writes=('best.json',), produces=('best',), knobs=('target',)))\n"
        "        return g\n")
    if tools is not None:
        (root / "tools.py").write_text(tools)


def _context(run: Path, name: str, **facts) -> nn.RunContext:
    run.mkdir(parents=True, exist_ok=True)
    ctx = nn.RunContext(run, knobs={"smoke_timeout_s": 60, "smoke_items": 3},
                        facts={"name": name, "brief": "fix the defect", **facts},
                        enforce_writes=False)
    ctx.write_json("brief.json", {"brief": "fix the defect"})
    ctx.write_json("strategy.json", {"acceptance_criteria": ["it fixes the defect"]})
    return ctx


def _smoke(tmp_path: Path, monkeypatch, name: str, **package) -> tuple[nn.RunContext, Exception]:
    project = git_repo(tmp_path / "project")
    _package(project, name, **package)
    registry.install_workspace(project)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    ctx = _context(tmp_path / "run", name, artifact=str(registry.where(name, project)))
    with pytest.raises(Exception) as raised:
        create_ops.smoke(ctx)
    return ctx, raised.value


#: The m3 mode's defect: it runs the reproducer, which imports the target's package,
#: without the target on the import path, and fails with the reproducer's traceback.
_M3_PREPARE = (
    "import subprocess, sys\n\n"
    "def prepare(ctx):\n"
    "    ran = subprocess.run([sys.executable, '-c', 'from bookingkit.rooms import Calendar'],\n"
    "                         capture_output=True, text=True)\n"
    "    if ran.returncode != 0:\n"
    "        raise ValueError('the reproducer does not exit 0 on the unmodified target: '\n"
    "                         + ran.stderr)\n"
    "    ctx.write_json('best.json', {'best': 1.0})\n"
    "    return {'best': 1.0}\n")


def test_a_smoke_that_cannot_import_the_targets_module_sends_a_fix_up(tmp_path, monkeypatch):
    """The m3 failure, end to end: the smoke records a code failure, and the package check
    (`create_ops.smoke_failure`) sends the builder a fix-up instead of stopping."""
    ctx, exc = _smoke(tmp_path, monkeypatch, "m3_like_pkg", prepare=_M3_PREPARE)
    receipt = json.loads((ctx.workdir / "smoke.json").read_text())
    assert "No module named 'bookingkit'" in receipt["error"], receipt["error"]
    assert receipt["status"] == "code_failure"
    action, detail = create_ops.smoke_failure(ctx, exc)
    assert action == "repair" and "bookingkit" in detail


def test_a_smoke_missing_a_declared_dependency_is_still_unavailable(tmp_path, monkeypatch):
    """A package that declares the module it needs (`toolchain`), on a machine without it:
    the environment's gap, reported as unavailable, and no fix-up is asked of the builder."""
    tools = ("from refactory_dsh.toolchain import Tool\n\n"
             "TOOLS = (Tool(name='renderer', kind='python', probe='absent_renderer_zz',\n"
             "              install='pip install absent-renderer-zz', why='renders reports'),)\n")
    prepare = ("def prepare(ctx):\n"
               "    import absent_renderer_zz\n"
               "    return {'best': 1.0}\n")
    ctx, exc = _smoke(tmp_path, monkeypatch, "declared_dep_pkg", prepare=prepare, tools=tools)
    receipt = json.loads((ctx.workdir / "smoke.json").read_text())
    assert "No module named 'absent_renderer_zz'" in receipt["error"], receipt["error"]
    assert receipt["status"] == "unavailable"
    with pytest.raises(ValueError, match="validation unavailable"):
        create_ops.smoke_failure(ctx, exc)
