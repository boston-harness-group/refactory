"""Example packages use only the public API.

The public Python API is ``refactory_dsh.nn`` and ``refactory_dsh.tasks``.
Example packages (the ones users copy) must import only from those two
modules; strategy packages and other internal packages may reach deeper.

This test AST-scans every example package and fails if it imports a
non-public ``refactory_dsh`` module.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

_PACKAGES = Path(__file__).resolve().parents[1] / "refactory_packages"

EXAMPLE_PACKAGES = ("banking77", "game24", "discovery_math")

PUBLIC_MODULES = frozenset({"refactory_dsh", "refactory_dsh.nn", "refactory_dsh.tasks"})

INTERNAL_PACKAGES = (
    "annealing_pack",
    "circle_packing",
    "counting_pack",
    "dataset_probe",
    "default_pack",
    "fix_pack",
    "gepa",
    "java_build_pack",
    "lean_pack",
    "livemath",
    "loop_mode",
    "problem_files",
    "review_pack",
    "_sealed_build",
    "skillopt",
    "spreadsheetbench",
    "spreadsheetbench_v2",
    "sympy_pack",
    "team",
    "team_design",
)


def _non_public_imports(package_dir: Path) -> list[str]:
    """Return ``[file:line module]`` for every non-public refactory_dsh import."""
    findings: list[str] = []
    for py in sorted(package_dir.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        try:
            tree = ast.parse(py.read_text(), filename=str(py))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if not mod.startswith("refactory_dsh"):
                    continue
                top = ".".join(mod.split(".")[:2]) if "." in mod else mod
                if top not in PUBLIC_MODULES:
                    rel = py.relative_to(_PACKAGES)
                    findings.append(f"{rel}:{node.lineno} imports {mod}")
    return findings


@pytest.mark.parametrize("package", EXAMPLE_PACKAGES)
def test_example_package_uses_only_public_api(package: str):
    pkg_dir = _PACKAGES / package
    assert pkg_dir.is_dir(), f"example package {package} not found"
    bad = _non_public_imports(pkg_dir)
    assert bad == [], (
        f"example package {package!r} imports non-public refactory_dsh modules:\n  "
        + "\n  ".join(bad)
    )


def test_root_all_lists_exactly_the_re_exports():
    """``from refactory_dsh import *`` must expose only the declared public names."""
    import refactory_dsh
    declared = set(refactory_dsh.__all__)
    expected = {
        "nn", "tasks",
        "Dataset", "Graph", "Invariant", "Knob", "Mode", "Node",
        "Package", "Task", "TaskInstance", "Verdict", "VerifyResult",
    }
    assert declared == expected, (
        f"refactory_dsh.__all__ differs from expected:\n"
        f"  extra: {sorted(declared - expected)}\n"
        f"  missing: {sorted(expected - declared)}"
    )


def test_top_level_task_is_tasks_task():
    import refactory_dsh
    from refactory_dsh import tasks
    assert refactory_dsh.Task is tasks.Task


def test_top_level_verdict_is_tasks_verdict():
    import refactory_dsh
    from refactory_dsh import tasks
    assert refactory_dsh.Verdict is tasks.Verdict


def test_star_import_does_not_leak_internals():
    """``from refactory_dsh import *`` must not bring in internal modules."""
    import types
    import refactory_dsh
    # __all__ is what controls ``import *``; verify no internal modules are in it.
    internal_in_all = {
        name for name in refactory_dsh.__all__
        if isinstance(getattr(refactory_dsh, name, None), types.ModuleType)
        and name not in ("nn", "tasks")
    }
    assert internal_in_all == set(), (
        f"internal modules listed in __all__: {sorted(internal_in_all)}"
    )


def test_internal_packages_list_is_complete():
    """Every package not in EXAMPLE_PACKAGES must be in INTERNAL_PACKAGES."""
    on_disk = {
        d.name for d in sorted(_PACKAGES.iterdir())
        if d.is_dir() and not d.name.startswith("__")
    }
    declared = set(EXAMPLE_PACKAGES) | set(INTERNAL_PACKAGES)
    missing = on_disk - declared
    assert missing == set(), (
        f"packages not classified as example or internal: {sorted(missing)}; "
        "add them to EXAMPLE_PACKAGES or INTERNAL_PACKAGES in test_public_api.py"
    )
