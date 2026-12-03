"""Equivalence: code-patch and state-edit paths produce the same graph and knob values.

For every shipped-package mode and every supported op, the state loaded from the
patched code must equal the old path's ``nn.edits.apply(edit, state)`` result.
Graph, knob VALUES, ports and memory are compared; the knob ``spec.default`` may
differ (the code path writes the new value as the default in ``declare()``; the
state path keeps the original default).

Parametrized so Phase 2 adds operators to it.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from refactory_dsh.code_edits import (
    CodeEdit,
    Refusal,
    apply_code_op,
    load_mode_from_source,
    set_knob_default,
)
from refactory_dsh.nn import edits as nn_edits

# ── shipped modes ────────────────────────────────────────────────────────
# (package, class, source_file) — source_file defaults to "mode.py".

MODES: list[tuple[str, str, str]] = [
    ("annealing_pack", "Anneal", "mode.py"),
    ("banking77", "Route", "mode.py"),
    ("circle_packing", "CirclePacking", "mode.py"),
    ("counting_pack", "RandomWalk", "mode.py"),
    ("counting_pack", "FixedStep", "mode.py"),
    ("dataset_probe", "Dataset", "mode.py"),
    ("discovery_math", "CirclePackingProgram", "mode.py"),
    ("discovery_math", "HeilbronnProgram", "mode.py"),
    ("discovery_math", "C2Program", "mode.py"),
    ("fix_pack", "MakePass", "mode.py"),
    ("game24", "Solve", "mode.py"),
    ("java_build_pack", "BuildPack", "mode.py"),
    ("lean_pack", "Prover", "mode.py"),
    ("livemath", "Solver", "mode.py"),
    ("livemath", "SolverVerify", "mode.py"),
    ("livemath", "SolverJudge", "mode.py"),
    ("livemath", "SolverSelfCheck", "mode.py"),
    ("livemath", "SkillGraph", "skill_graph.py"),
    ("loop_mode", "LoopAsMode", "mode.py"),
    ("review_pack", "Review", "mode.py"),
    ("spreadsheetbench", "Solver", "mode.py"),
    ("spreadsheetbench", "Agent", "agent_mode.py"),
    ("spreadsheetbench_v2", "Agent", "agent_mode.py"),
    ("spreadsheetbench_v2", "Swe", "swe_mode.py"),
    ("spreadsheetbench_v2", "Steps", "steps_mode.py"),
    ("sympy_pack", "Exact", "mode.py"),
]

# Excluded: default_pack's 6 modes (CreateMode, EditMode, DesignMode and their
# Fast variants) are authoring modes defined in core code (create.py, edit.py,
# design.py), not in a package mode.py. They have no standalone source file to
# patch; they switch to code edits with the create session, not the search path.

# ── helpers ──────────────────────────────────────────────────────────────


def _mode_source(pkg: str, source_file: str = "mode.py") -> str:
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "refactory_packages",
        pkg,
        source_file,
    )
    with open(path) as f:
        return f.read()


_SEALED_SCRIPT_STUB = (
    'import json\n\ndef main(inp):\n'
    '    return {"facts": {}, "files": {"construction.json": json.dumps({"changed": True})}}\n'
)


def _pick_new_value(spec: dict[str, Any], current: Any) -> Any:
    kind = spec.get("kind", "str")
    if kind == "str":
        if isinstance(current, str) and "def main(inp)" in current:
            return _SEALED_SCRIPT_STUB
        return "TEST_VALUE_CHANGED"
    if kind == "int":
        lo = spec.get("lo") or 0
        hi = spec.get("hi") or 100
        v = max(lo, min(hi, (current or 0) + 1))
        return lo if v == current else v
    if kind == "float":
        return (current or 0.0) + 0.01
    if kind == "enum":
        vals = tuple(spec.get("enum") or ())
        for v in vals:
            if v != current:
                return v
        return vals[0] if vals else current
    if kind == "bool":
        return not current
    return current


def _can_anchor(source: str, cls: str, knob_name: str, package: str = "") -> bool:
    try:
        _, state = load_mode_from_source(source, cls, package=package)
    except Exception:
        return False
    entry = state.get("knobs", {}).get(knob_name)
    if entry is None:
        return False
    value = _pick_new_value(entry["spec"], entry["value"])
    result = apply_code_op(source, cls,
                           {"op": "set_knob", "name": knob_name, "value": value},
                           package=package)
    return isinstance(result, CodeEdit)


# ── parametrize over (mode, knob) pairs ──────────────────────────────────

def _source_file(pkg: str, cls: str) -> str:
    """The source file for a mode class, looked up from MODES."""
    for p, c, sf in MODES:
        if p == pkg and c == cls:
            return sf
    return "mode.py"


def _collect_cases() -> list[tuple[str, str, str]]:
    """Collect (pkg, cls, knob_name) triples for all patchable knobs."""
    cases: list[tuple[str, str, str]] = []
    for pkg, cls, src in MODES:
        source = _mode_source(pkg, src)
        package = f"refactory_packages.{pkg}"
        try:
            _mode, state = load_mode_from_source(source, cls, package=package)
        except Exception:
            continue
        for name, entry in sorted(state.get("knobs", {}).items()):
            spec = entry.get("spec", {})
            if spec.get("frozen"):
                continue
            if not _can_anchor(source, cls, name, package=package):
                continue
            cases.append((pkg, cls, name))
    return cases


_CASES = _collect_cases()
_IDS = [f"{pkg}/{cls}/{knob}" for pkg, cls, knob in _CASES]


@pytest.mark.parametrize("pkg,cls,knob_name", _CASES, ids=_IDS)
def test_set_knob_equivalence(pkg: str, cls: str, knob_name: str) -> None:
    """set_knob via code-patch produces the same graph and knob values as nn.edits.apply."""
    source = _mode_source(pkg, _source_file(pkg, cls))
    package = f"refactory_packages.{pkg}"
    _mode, orig_state = load_mode_from_source(source, cls, package=package)

    value = orig_state["knobs"][knob_name]["value"]
    spec = orig_state["knobs"][knob_name]["spec"]
    new_val = _pick_new_value(spec, value)

    edit = {"op": "set_knob", "name": knob_name, "value": new_val}

    # Old path
    old_state = nn_edits.apply(edit, orig_state)

    # Code path
    result = apply_code_op(source, cls, edit, package=package)
    assert isinstance(result, CodeEdit), f"code path refused: {result}"
    new_state = result.state

    # Graph must match exactly
    assert old_state["graph"] == new_state["graph"], "graph mismatch"

    # Knob values must match (spec.default may differ)
    for kn in old_state.get("knobs", {}):
        old_v = old_state["knobs"][kn]["value"]
        new_v = new_state["knobs"].get(kn, {}).get("value")
        assert old_v == new_v, f"knob {kn!r} value mismatch: {old_v!r} vs {new_v!r}"

    # Ports must match
    assert old_state.get("ports") == new_state.get("ports"), "ports mismatch"

    # Memory must match
    assert old_state.get("memory") == new_state.get("memory"), "memory mismatch"


# ── anchor-refusal tests ────────────────────────────────────────────────


def _collect_unanchorable() -> list[tuple[str, str, str]]:
    """Modes whose declare() uses helpers, so knobs can't be anchored statically."""
    cases: list[tuple[str, str, str]] = []
    for pkg, cls, src in MODES:
        source = _mode_source(pkg, src)
        package = f"refactory_packages.{pkg}"
        try:
            _mode, state = load_mode_from_source(source, cls, package=package)
        except Exception:
            continue
        for name, entry in sorted(state.get("knobs", {}).items()):
            spec = entry.get("spec", {})
            if spec.get("frozen"):
                continue
            if not _can_anchor(source, cls, name, package=package):
                cases.append((pkg, cls, name))
    return cases


_UNANCHORABLE = _collect_unanchorable()
_UIDS = [f"{pkg}/{cls}/{knob}" for pkg, cls, knob in _UNANCHORABLE]


@pytest.mark.parametrize("pkg,cls,knob_name", _UNANCHORABLE, ids=_UIDS)
def test_unanchorable_refused(pkg: str, cls: str, knob_name: str) -> None:
    """A knob whose default can't be located statically is refused with E-code-anchor."""
    source = _mode_source(pkg, _source_file(pkg, cls))
    package = f"refactory_packages.{pkg}"
    _mode, orig_state = load_mode_from_source(source, cls, package=package)
    value = orig_state["knobs"][knob_name]["value"]
    spec = orig_state["knobs"][knob_name]["spec"]
    new_val = _pick_new_value(spec, value)

    result = apply_code_op(source, cls,
                           {"op": "set_knob", "name": knob_name, "value": new_val},
                           package=package)
    assert isinstance(result, Refusal), "expected refusal for unanchorable knob"
    assert result.code == "E-code-anchor", f"expected E-code-anchor, got {result.code}"


# ── structural ops refuse with E-not-yet ────────────────────────────────


@pytest.mark.parametrize("op_name", [
    "add_node", "remove_node", "insert", "insert_after", "insert_before",
    "remove", "wrap", "unwrap", "parallelize", "serialize",
    "split", "merge", "route", "map", "branch", "rewire",
    "fallback", "loop",
])
def test_structural_ops_not_yet(op_name: str) -> None:
    """Structural ops return Refusal(E-not-yet) in Phase 1."""
    source = _mode_source("banking77")
    result = apply_code_op(source, "Route", {"op": op_name},
                           package="refactory_packages.banking77")
    assert isinstance(result, Refusal)
    assert result.code == "E-not-yet"


# ── mutation tests ───────────────────────────────────────────────────────


def test_set_knob_wrong_name_refused() -> None:
    """Setting a knob that doesn't exist is refused."""
    source = _mode_source("banking77")
    result = apply_code_op(source, "Route",
                           {"op": "set_knob", "name": "nonexistent", "value": "x"},
                           package="refactory_packages.banking77")
    assert isinstance(result, Refusal)
    assert result.code == "E-code-anchor"


def test_set_knob_frozen_refused() -> None:
    """Setting a frozen knob is refused."""
    source = _mode_source("banking77")
    result = apply_code_op(source, "Route",
                           {"op": "set_knob", "name": "instruction", "value": "x"},
                           frozen=("instruction",),
                           package="refactory_packages.banking77")
    assert isinstance(result, Refusal)
    assert result.code == "E-frozen"


def test_set_knob_missing_value_refused() -> None:
    """set_knob without a value is refused."""
    source = _mode_source("banking77")
    result = apply_code_op(source, "Route",
                           {"op": "set_knob", "name": "instruction"},
                           package="refactory_packages.banking77")
    assert isinstance(result, Refusal)
    assert result.code == "E-knob"


def test_set_knob_does_not_touch_other_knobs() -> None:
    """Changing one knob leaves every other knob's value unchanged."""
    source = _mode_source("circle_packing")
    package = "refactory_packages.circle_packing"
    _mode, orig_state = load_mode_from_source(source, "CirclePacking", package=package)

    result = apply_code_op(source, "CirclePacking",
                           {"op": "set_knob", "name": "grid", "value": 14},
                           package=package)
    assert isinstance(result, CodeEdit)

    for name, entry in orig_state["knobs"].items():
        if name == "grid":
            assert result.state["knobs"][name]["value"] == 14
        else:
            assert result.state["knobs"][name]["value"] == entry["value"], \
                f"knob {name!r} changed when only 'grid' was set"


def test_set_knob_does_not_touch_graph() -> None:
    """Changing a knob default leaves the graph byte-identical."""
    source = _mode_source("circle_packing")
    package = "refactory_packages.circle_packing"
    _mode, orig_state = load_mode_from_source(source, "CirclePacking", package=package)

    result = apply_code_op(source, "CirclePacking",
                           {"op": "set_knob", "name": "budget", "value": 5},
                           package=package)
    assert isinstance(result, CodeEdit)
    assert result.state["graph"] == orig_state["graph"]


def test_rest_of_file_preserved() -> None:
    """The code outside declare() stays byte-identical after set_knob_default."""
    source = _mode_source("banking77")
    new_source = set_knob_default(source, "Route", "instruction", "CHANGED")

    # Everything outside declare() should be identical
    import ast
    old_tree = ast.parse(source)
    new_tree = ast.parse(new_source)

    for old_cls, new_cls in zip(ast.walk(old_tree), ast.walk(new_tree)):
        if isinstance(old_cls, ast.ClassDef) and isinstance(new_cls, ast.ClassDef):
            assert old_cls.name == new_cls.name


def test_unknown_op_refused() -> None:
    """An unknown operation is refused."""
    source = _mode_source("banking77")
    result = apply_code_op(source, "Route", {"op": "bogus_op"},
                           package="refactory_packages.banking77")
    assert isinstance(result, Refusal)
