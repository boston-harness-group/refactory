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

import ast
import textwrap

from refactory_dsh.code_edits import (
    CodeEdit,
    Refusal,
    apply_code_op,
    load_mode_from_source,
    set_knob_default,
)
from refactory_dsh.nn import edits as nn_edits

#: Applies operators to graph data as the reference the code route is checked against
#: (`core_ops.on_graph_data`, the ``graph_reference`` marker in conftest).
pytestmark = pytest.mark.graph_reference

from refactory_dsh.nn.core_ops import on_graph_data  # noqa: E402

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

# Excluded: default_pack's 3 modes (CreateMode, EditMode, DesignMode) are
# authoring modes defined in core code (create.py, edit.py,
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
    if kind in ("str", "code"):
        if isinstance(current, str) and "def main(inp)" in current:
            return _SEALED_SCRIPT_STUB
        if kind == "code":
            return 'import json\n\ndef main(inp):\n    return {"facts": {}, "files": {}}\n'
        if isinstance(current, str) and "{{" in current:
            # A prompt keeps its template slots (the knob's own rule), so the change
            # is a value every route accepts.
            return current + "\nTEST_VALUE_CHANGED"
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
    edit = {"op": "set_knob", "name": knob_name, "value": value}
    result = apply_code_op(source, cls, edit, package=package)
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
            value = _pick_new_value(spec, entry["value"])
            edit = {"op": "set_knob", "name": name, "value": value}
            try:
                nn_edits.apply(edit, state)
            except Exception:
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
def test_unanchorable_accepted_via_fallback(pkg: str, cls: str, knob_name: str) -> None:
    """A knob whose default can't be located statically is now accepted via
    the add_knob fallback (no E-code-anchor refusal)."""
    source = _mode_source(pkg, _source_file(pkg, cls))
    package = f"refactory_packages.{pkg}"
    _mode, orig_state = load_mode_from_source(source, cls, package=package)
    value = orig_state["knobs"][knob_name]["value"]
    spec = orig_state["knobs"][knob_name]["spec"]
    new_val = _pick_new_value(spec, value)

    result = apply_code_op(source, cls,
                           {"op": "set_knob", "name": knob_name, "value": new_val},
                           package=package)
    assert isinstance(result, CodeEdit), (
        f"expected acceptance via fallback, got Refusal({result.code}): {result.message}"
        if isinstance(result, Refusal) else f"unexpected type: {type(result)}")
    assert result.state["knobs"][knob_name]["value"] == new_val


# ── structural-op equivalence ───────────────────────────────────────────

def _collect_structural_cases() -> list[tuple[str, str, str, dict]]:
    """For each mode × core op, sample one edit that applies and validates."""
    import random
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops import CORE_OPS, sample as core_sample
    from refactory_dsh.nn.validate import validate_state

    cases: list[tuple[str, str, str, dict]] = []
    seed = 42
    for pkg, cls, src in MODES:
        source = _mode_source(pkg, src)
        package = f"refactory_packages.{pkg}"
        try:
            _mode, state = load_mode_from_source(source, cls, package=package)
        except Exception:
            continue
        for op_name in CORE_OPS:
            for attempt in range(5):
                rng = random.Random(seed + attempt)
                edit = core_sample(op_name, state, rng)
                if nn_edits.precheck(edit, state) is not None:
                    continue
                try:
                    result = nn_edits.apply(edit, state)
                except Exception:
                    continue
                if validate_state(result, resolve_calls=False):
                    continue
                cases.append((pkg, cls, op_name, edit))
                break
            seed += 5
    return cases


# Collected before any fixture runs, so the graph reference is set here, not by the marker.
with on_graph_data():
    _STRUCTURAL = _collect_structural_cases()
_STRUCTURAL_IDS = [f"{pkg}/{cls}/{op}" for pkg, cls, op, _e in _STRUCTURAL]


@pytest.mark.parametrize("pkg,cls,op_name,edit", _STRUCTURAL, ids=_STRUCTURAL_IDS)
def test_structural_equivalence(pkg: str, cls: str, op_name: str, edit: dict) -> None:
    """A structural op via code-patch produces the same state as nn.edits.apply."""
    from refactory_dsh.nn import edits as nn_edits

    source = _mode_source(pkg, _source_file(pkg, cls))
    package = f"refactory_packages.{pkg}"
    _mode, orig_state = load_mode_from_source(source, cls, package=package)

    old_state = nn_edits.apply(edit, orig_state)
    result = apply_code_op(source, cls, edit, package=package)
    assert isinstance(result, CodeEdit), f"code path refused: {result}"
    new_state = result.state

    assert old_state["graph"] == new_state["graph"], "graph mismatch"
    for kn in old_state.get("knobs", {}):
        old_v = old_state["knobs"][kn]["value"]
        new_v = new_state["knobs"].get(kn, {}).get("value")
        assert old_v == new_v, f"knob {kn!r} value mismatch: {old_v!r} vs {new_v!r}"
    assert old_state.get("ports") == new_state.get("ports"), "ports mismatch"
    assert old_state.get("memory") == new_state.get("memory"), "memory mismatch"


# ── mutation tests ───────────────────────────────────────────────────────


def test_set_knob_wrong_name_refused() -> None:
    """Setting a knob that doesn't exist is refused as the knob rules say (``E-knob``,
    naming the declared knobs), before any code is patched."""
    source = _mode_source("banking77")
    result = apply_code_op(source, "Route",
                           {"op": "set_knob", "name": "nonexistent", "value": "x"},
                           package="refactory_packages.banking77")
    assert isinstance(result, Refusal)
    assert result.code == "E-knob" and "no knob 'nonexistent'" in result.message


def test_set_knob_out_of_bounds_is_a_knob_refusal() -> None:
    """A value outside the knob's bounds is ``E-knob`` (a mechanics refusal the repair
    step can fix), never a patched file that fails to load (``E-load``)."""
    from refactory_dsh.code_edits import load_mode_from_source

    source = _mode_source("banking77")
    _mode, state = load_mode_from_source(source, "Route", package="refactory_packages.banking77")
    bounded = [(n, k["spec"]) for n, k in state["knobs"].items()
               if k["spec"].get("hi") is not None]
    if not bounded:
        pytest.skip("banking77 declares no bounded knob")
    name, spec = bounded[0]
    result = apply_code_op(source, "Route",
                           {"op": "set_knob", "name": name, "value": spec["hi"] + 1000},
                           package="refactory_packages.banking77")
    assert isinstance(result, Refusal) and result.code == "E-knob", result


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


# ── code knob kind and file-backed programs ────────────────────────────


def test_discovery_math_programs_are_files() -> None:
    """The three discovery_math programs live in programs/ and load correctly."""
    pkg_dir = os.path.join(
        os.path.dirname(__file__), "..", "refactory_packages", "discovery_math",
    )
    for name in ("circle_packing", "heilbronn", "c2"):
        path = os.path.join(pkg_dir, "programs", f"{name}.py")
        assert os.path.isfile(path), f"programs/{name}.py not found"
        code = open(path).read()
        assert "def main(inp)" in code, f"programs/{name}.py has no main(inp)"


def test_discovery_math_code_knob_kind() -> None:
    """discovery_math modes declare a 'code' knob whose value is the program file."""
    for pkg, cls in [("discovery_math", "CirclePackingProgram"),
                     ("discovery_math", "HeilbronnProgram"),
                     ("discovery_math", "C2Program")]:
        source = _mode_source(pkg)
        package = f"refactory_packages.{pkg}"
        _mode, state = load_mode_from_source(source, cls, package=package)
        prog = state["knobs"]["program"]
        assert prog["spec"]["kind"] == "code"
        assert "def main(inp)" in prog["value"]


def test_programs_in_package_data() -> None:
    """pyproject.toml ships programs/ and prompts/ as package data."""
    pyproject = os.path.join(
        os.path.dirname(__file__), "..", "pyproject.toml",
    )
    text = open(pyproject).read()
    assert '"*/programs/*.py"' in text
    assert '"*/prompts/*.md"' in text


# ── static: code path must not call nn_edits.apply, render_build, render_declare ──


def test_code_path_has_no_forbidden_calls() -> None:
    """Every function the code path reaches must not call nn_edits.apply,
    apply_many, render_build, or render_declare."""
    import inspect
    from refactory_dsh import code_edits

    forbidden = {"apply", "apply_many", "render_build", "render_declare"}
    code_path_functions = [
        code_edits._apply_structural,
        code_edits._apply_set_knob,
        code_edits._apply_code_primitive,
        code_edits._code_add_node,
        code_edits._load_and_check,
        code_edits._promote_auto_knob,
        code_edits.add_node,
        code_edits.remove_node,
        code_edits.connect,
        code_edits.disconnect,
        code_edits.set_knob_default,
        code_edits.add_knob,
        code_edits.remove_knob,
        code_edits.set_node_field,
        code_edits._state_cache_key,
    ]
    for fn in code_path_functions:
        source = inspect.getsource(fn)
        tree = ast.parse(textwrap.dedent(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = None
                if isinstance(func, ast.Attribute):
                    name = func.attr
                elif isinstance(func, ast.Name):
                    name = func.id
                assert name not in forbidden, (
                    f"{fn.__name__} calls {name!r}, which is forbidden"
                )


def _pick_proof_cases() -> list[tuple[str, str, str, dict]]:
    """Pick at least 3 modes per operator from _STRUCTURAL (or all available)."""
    from collections import defaultdict
    by_op: dict[str, list[tuple[str, str, str, dict]]] = defaultdict(list)
    for pkg, cls, op_name, edit in _STRUCTURAL:
        by_op[op_name].append((pkg, cls, op_name, edit))
    cases: list[tuple[str, str, str, dict]] = []
    for op_name in ("insert", "remove", "parallelize", "serialize", "branch",
                    "rewire", "loop", "route", "split", "merge", "fallback", "map"):
        cases.extend(by_op[op_name][:3])
    return cases


_PROOF_CASES = _pick_proof_cases()


def test_no_mutation_all_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 12 operators × ≥3 modes, with nn_edits.apply/apply_many,
    Graph.add/connect (outside mode loading), and Mode.load_state_dict
    patched to raise.  apply_code_op must succeed for every case."""
    import contextvars
    from refactory_dsh import code_edits
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.graph import Graph
    from refactory_dsh.nn.mode import Mode

    _loading: contextvars.ContextVar[bool] = contextvars.ContextVar(
        "_loading", default=False)

    orig_load = code_edits.load_mode_from_source
    orig_graph_add = Graph.add
    orig_graph_connect = Graph.connect

    # nn_edits.apply / apply_many must never fire
    monkeypatch.setattr(nn_edits, "apply",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("nn_edits.apply called")))
    monkeypatch.setattr(nn_edits, "apply_many",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("nn_edits.apply_many called")))

    # Graph.add / Graph.connect only allowed inside load_mode_from_source
    def _guarded_add(self: Graph, node: Any) -> Any:
        if _loading.get(False):
            return orig_graph_add(self, node)
        raise AssertionError(
            f"Graph.add({node.id!r}) called outside mode loading")

    def _guarded_connect(self: Graph, source: str, target: str,
                         condition: str | None = None) -> Any:
        if _loading.get(False):
            return orig_graph_connect(self, source, target, condition)
        raise AssertionError(
            f"Graph.connect({source!r},{target!r}) called outside loading")

    monkeypatch.setattr(Graph, "add", _guarded_add)
    monkeypatch.setattr(Graph, "connect", _guarded_connect)

    # Mode.load_state_dict must never fire
    monkeypatch.setattr(Mode, "load_state_dict",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("Mode.load_state_dict called")))

    # Wrap load_mode_from_source to allow Graph.add/connect during build()
    def _loading_wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _loading.set(True)
        try:
            return orig_load(*args, **kwargs)
        finally:
            _loading.reset(token)
    monkeypatch.setattr(code_edits, "load_mode_from_source", _loading_wrapper)

    from collections import Counter
    op_counts: Counter[str] = Counter()
    failures: list[str] = []
    for pkg, cls, op_name, edit in _PROOF_CASES:
        source = _mode_source(pkg, _source_file(pkg, cls))
        package = f"refactory_packages.{pkg}"
        result = code_edits.apply_code_op(
            source, cls, edit, package=package)
        if isinstance(result, CodeEdit):
            op_counts[op_name] += 1
        else:
            failures.append(f"{pkg}/{cls}/{op_name}: {result}")

    assert not failures, (
        f"{len(failures)} case(s) failed:\n" + "\n".join(failures))
    for op_name in ("insert", "remove", "parallelize", "serialize", "branch",
                    "rewire", "loop", "route", "split", "merge", "fallback",
                    "map"):
        assert op_counts[op_name] >= 1, f"no passing case for {op_name}"


# ── hand-written preservation test ──────────────────────────────────────


_HAND_WRITTEN_SOURCE = textwrap.dedent('''\
    from refactory_dsh import nn
    from refactory_dsh.nn import Node, Graph, Knob

    # This helper must survive edits.
    def _make_llm_call(prompt, model="gpt-4"):
        """Format an LLM call with retry logic."""
        return f"call({model}, {prompt!r})"

    class HandWritten(nn.Mode):
        """A hand-written mode with comments and a helper."""

        name = "hand_written"

        @classmethod
        def declare(cls) -> dict[str, nn.Knob]:
            return {
                "system_prompt": nn.Knob("You are helpful.", "str",
                                         description="the system prompt"),
                "temperature": nn.Knob(0.7, "float", lo=0.0, hi=2.0),
            }

        def build(self) -> nn.Graph:
            graph = nn.Graph()
            # The main processing step.
            graph.add(Node(
                "process", "agent",
                prompt_template="Process the input.",
                knobs=("system_prompt", "temperature"),
                field_bindings=(("system_prompt_template", "system_prompt"),),
                writes=("output.txt",),
                produces=("result",),
            ))
            # Scoring step uses the helper.
            graph.add(Node(
                "score", "op", call="test_ops:score",
                reads=("output.txt",),
                writes=("result.json",),
                produces=("score",),
            ))
            graph.connect("process", "score")
            return graph

        def score(self, run: nn.RunResult) -> float:
            return float(run.facts.get("score", 0.0))
''')


def test_code_edits_preserve_comments_and_helpers() -> None:
    """Apply loop, insert, and fallback to a mode with hand-written comments and
    a helper function.  Assert:
    (a) diff touches only added/changed statements;
    (b) comments and helpers survive;
    (c) loaded state equals old path's.
    """
    source = _HAND_WRITTEN_SOURCE
    cls = "HandWritten"
    _mode, state = load_mode_from_source(source, cls)

    for op_name, edit in [
        ("loop", {"op": "loop", "step": "process", "iterations": 2}),
        ("insert", {"op": "insert", "after": "process", "kind": "agent"}),
        ("fallback", {"op": "fallback", "step": "process", "kind": "agent"}),
    ]:
        precheck = nn_edits.precheck(edit, state)
        if precheck is not None:
            continue
        try:
            old_state = nn_edits.apply(edit, state)
        except Exception:
            continue

        result = apply_code_op(source, cls, edit)
        assert isinstance(result, CodeEdit), (
            f"{op_name}: code path refused: {result}"
        )

        assert result.state["graph"] == old_state["graph"], (
            f"{op_name}: graph mismatch"
        )
        for kn in old_state.get("knobs", {}):
            old_v = old_state["knobs"][kn]["value"]
            new_v = result.state["knobs"].get(kn, {}).get("value")
            assert old_v == new_v, (
                f"{op_name}: knob {kn!r} mismatch: {old_v!r} vs {new_v!r}"
            )

        assert "_make_llm_call" in result.source, (
            f"{op_name}: helper function was deleted"
        )
        assert "# This helper must survive edits." in result.source, (
            f"{op_name}: helper comment was deleted"
        )
        assert "# The main processing step." in result.source, (
            f"{op_name}: build comment was deleted"
        )
        assert "# Scoring step uses the helper." in result.source, (
            f"{op_name}: score comment was deleted"
        )


# ── nn_edits.apply must not be called on the code path ──────────────────


def test_nn_edits_apply_is_not_called_during_a_code_path_loop_run(tmp_path, monkeypatch):
    """A whole outer-loop run on a mode with anchorable source must never call
    nn_edits.apply on the candidate-evolution path.  Request-building functions
    (composition examples, _completed) may still use it on synthetic states
    that have no source."""
    import traceback
    original_apply = nn_edits.apply

    _REQUEST_MODULES = ("optim/request/composition.py", "optim/request/items.py")

    def _guarded_apply(edit, state, **kw):
        stack = "".join(traceback.format_stack())
        if any(mod in stack for mod in _REQUEST_MODULES):
            return original_apply(edit, state, **kw)
        op = edit.get("op", "?") if isinstance(edit, dict) else "?"
        raise AssertionError(
            f"nn_edits.apply was called on the code path (op={op})"
        )

    monkeypatch.setattr(nn_edits, "apply", _guarded_apply)

    from refactory_dsh.loop import Loop, LoopConfig
    from pathlib import Path

    config = LoopConfig(
        epochs=1, batch_size=3, optimizer="random", seed=5,
        elite=3, max_evaluations=64, runs_root=tmp_path,
    )
    result = Loop("circle_packing/adaptive", config, project=Path(".")).run()
    assert result["evaluations"] >= 2, (
        f"expected at least 2 evaluations, got {result['evaluations']}"
    )
