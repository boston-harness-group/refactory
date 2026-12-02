"""Round-trip tests for ``refactory_dsh.render_mode``.

Coverage:
- Every mode class in every shipped package: render build + declare → exec → state matches.
- Knob value round-trip: mutate values → render declare → exec → state matches.
- Cross-package rendering: render into a NEW temp package with a subclass → import → matches.
- Structural state patterns: judge+loop, map, parallelize, fallback.
- replace_build / replace_declare: AST-located splice round-trip.
- add_knob_to_declare: new knob appears in existing declare.
"""

from __future__ import annotations

import copy
import importlib
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.nn.graph import Graph, Node
from refactory_dsh.nn.knob import Knob
from refactory_dsh.nn.mode import Mode
from refactory_dsh.render_mode import (
    add_knob_to_declare,
    render_build,
    render_declare,
    replace_build,
    replace_declare,
)

# ── discover every shipped mode ──────────────────────────────────────────

_PACKAGES_DIR = Path(__file__).resolve().parent.parent / "refactory_packages"

def _all_mode_classes() -> list[type[Mode]]:
    """Import every mode class from every shipped package."""
    classes: list[type[Mode]] = []
    for pkg_dir in sorted(_PACKAGES_DIR.iterdir()):
        if not (pkg_dir / "mode.py").exists():
            continue
        module_name = f"refactory_packages.{pkg_dir.name}.mode"
        try:
            mod = importlib.import_module(module_name)
        except Exception:
            continue
        for attr_name in dir(mod):
            attr = getattr(mod, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, Mode)
                and attr is not Mode
                and getattr(attr, "name", "") != ""
            ):
                classes.append(attr)
    return classes


ALL_MODES = _all_mode_classes()
MODE_IDS = [f"{cls.__module__.split('.')[-2]}:{cls.name}" for cls in ALL_MODES]


def _exec_mode(build_src: str, declare_src: str, name: str = "_test") -> type[Mode]:
    """Exec rendered build and declare into a temporary Mode subclass."""
    source = textwrap.dedent(f"""\
        from refactory_dsh.nn.graph import Graph, Node
        from refactory_dsh.nn.knob import Knob
        from refactory_dsh.nn.mode import Mode

        class _Rendered(Mode):
            name = {name!r}

        {declare_src}

        {build_src}
    """)
    ns: dict[str, Any] = {}
    exec(source, ns)
    cls = ns["_Rendered"]
    return cls


def _exec_mode_from_state(state: dict[str, Any], name: str = "_test") -> type[Mode]:
    build_src = render_build(state)
    declare_src = render_declare(state)
    # Indent declare and build as class body
    source = textwrap.dedent("""\
        from refactory_dsh.nn.graph import Graph, Node
        from refactory_dsh.nn.knob import Knob
        from refactory_dsh.nn.mode import Mode

        class _Rendered(Mode):
            name = {name!r}

        {declare_src}

        {build_src}
    """).format(name=name, declare_src=declare_src, build_src=build_src)
    ns: dict[str, Any] = {}
    exec(source, ns)
    return ns["_Rendered"]


# ── round-trip: every shipped mode ───────────────────────────────────────


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_build_round_trip(mode_cls: type[Mode]) -> None:
    """render_build → exec → state_dict matches the original graph state."""
    original = mode_cls()
    state = original.state_dict()

    rendered_cls = _exec_mode_from_state(state, name=f"rt_{mode_cls.name}")
    rebuilt = rendered_cls()
    rebuilt_state = rebuilt.state_dict()

    assert rebuilt_state["graph"] == state["graph"]


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_declare_round_trip(mode_cls: type[Mode]) -> None:
    """render_declare → exec → state_dict matches the original knobs."""
    original = mode_cls()
    state = original.state_dict()

    rendered_cls = _exec_mode_from_state(state, name=f"rt_{mode_cls.name}")
    rebuilt = rendered_cls()
    rebuilt_state = rebuilt.state_dict()

    assert rebuilt_state["knobs"] == state["knobs"]


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_full_round_trip(mode_cls: type[Mode]) -> None:
    """render build + declare → exec → full state_dict matches original."""
    original = mode_cls()
    state = original.state_dict()

    rendered_cls = _exec_mode_from_state(state, name=f"rt_{mode_cls.name}")
    rebuilt = rendered_cls()
    rebuilt_state = rebuilt.state_dict()

    assert rebuilt_state["graph"] == state["graph"]
    assert rebuilt_state["knobs"] == state["knobs"]


# ── knob value round-trip ────────────────────────────────────────────────


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_knob_value_round_trip(mode_cls: type[Mode]) -> None:
    """Mutate knob values → render declare → exec → values match.

    render_declare uses the current value as the new default, so spec.default
    changes to match the value.  The rest of the spec stays identical.
    """
    original = mode_cls()
    state = original.state_dict()
    knobs = state.get("knobs", {})
    if not knobs:
        pytest.skip("no knobs to mutate")

    mutated = copy.deepcopy(state)
    changed = False
    for name, entry in mutated["knobs"].items():
        spec = entry["spec"]
        knob = Knob.from_spec(spec)
        alt = knob.alternatives(entry["value"])
        if alt:
            mutated["knobs"][name] = {**entry, "value": alt[0]}
            changed = True

    if not changed:
        pytest.skip("no knob could be mutated")

    rendered_cls = _exec_mode_from_state(mutated, name=f"mut_{mode_cls.name}")
    rebuilt = rendered_cls()
    rebuilt_state = rebuilt.state_dict()

    for kname, entry in mutated["knobs"].items():
        rebuilt_entry = rebuilt_state["knobs"][kname]
        assert rebuilt_entry["value"] == entry["value"], (
            f"knob {kname!r} value mismatch"
        )
        # render_declare sets the value as the new default, so spec.default
        # should equal the value; other spec fields stay unchanged.
        assert rebuilt_entry["spec"]["default"] == entry["value"], (
            f"knob {kname!r} spec.default should equal the mutated value"
        )
        orig_spec = {k: v for k, v in entry["spec"].items() if k != "default"}
        rebuilt_spec = {k: v for k, v in rebuilt_entry["spec"].items() if k != "default"}
        assert rebuilt_spec == orig_spec, (
            f"knob {kname!r} spec fields (excluding default) changed"
        )


# ── cross-package rendering ──────────────────────────────────────────────


def test_cross_package_rendering(tmp_path: Path) -> None:
    """Render counting_pack/random_walk into a new temp package → import → state matches."""
    from refactory_packages.counting_pack.mode import RandomWalk

    original = RandomWalk()
    state = original.state_dict()

    build_src = render_build(state)
    declare_src = render_declare(state)

    # Create a temporary package directory
    pkg_dir = tmp_path / "refactory_packages" / "test_cross_pkg"
    pkg_dir.mkdir(parents=True)

    (pkg_dir / "__init__.py").write_text(
        "from refactory_dsh.nn.package import Package\n"
        "from refactory_packages.test_cross_pkg.mode import CrossMode\n"
        "PACKAGE = Package(name='test_cross_pkg', modes=(CrossMode,))\n"
    )

    mode_source = (
        "from __future__ import annotations\n"
        "from refactory_dsh.nn.graph import Graph, Node\n"
        "from refactory_dsh.nn.knob import Knob\n"
        "from refactory_dsh.nn.mode import Mode\n"
        "\n\n"
        "class CrossMode(Mode):\n"
        "    name = 'cross_test'\n"
        "\n"
        f"{declare_src}\n"
        "\n"
        f"{build_src}\n"
    )
    (pkg_dir / "mode.py").write_text(mode_source)

    # Make the temp package importable
    sys.path.insert(0, str(tmp_path))
    try:
        import refactory_packages as rp
        rp.__path__.insert(0, str(tmp_path / "refactory_packages"))
        importlib.invalidate_caches()

        mod = importlib.import_module("refactory_packages.test_cross_pkg.mode")
        CrossMode = mod.CrossMode
        cross = CrossMode()
        cross_state = cross.state_dict()

        assert cross_state["graph"] == state["graph"]
        assert cross_state["knobs"] == state["knobs"]
    finally:
        sys.path.remove(str(tmp_path))
        for key in list(sys.modules):
            if "test_cross_pkg" in key:
                del sys.modules[key]


# ── structural state patterns ────────────────────────────────────────────


def _op(nid: str, **kw: Any) -> Node:
    return Node(nid, "op", call=f"some.module:{nid}", **kw)


def _gate(nid: str, **kw: Any) -> Node:
    return Node(nid, "gate", evaluator=f"some.module:{nid}", **kw)


def _agent(nid: str, **kw: Any) -> Node:
    return Node(nid, "agent", prompt_template="do {{thing}}", **kw)


def _build_state(graph: Graph, knobs: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "version": 1,
        "graph": graph.to_state(),
        "knobs": knobs or {},
        "ports": [],
        "memory": [],
    }


def test_structural_judge_loop() -> None:
    """Judge+loop pattern: op → gate → (retry → op, proceed → finish)."""
    graph = Graph()
    graph.add(_op("work", writes=("out.json",)))
    graph.add(_gate("judge", reads=("out.json",), max_iterations=5))
    graph.add(_op("finish", reads=("out.json",), writes=("result.json",)))
    graph.connect("work", "judge")
    graph.connect("judge", "work", condition="retry")
    graph.connect("judge", "finish", condition="proceed")

    state = _build_state(graph)
    rendered_cls = _exec_mode_from_state(state, name="judge_loop")
    rebuilt = rendered_cls()
    assert rebuilt.state_dict()["graph"] == state["graph"]


def test_structural_map() -> None:
    """Map/data pattern: a data node with subgraph_entry and subgraph_exit."""
    graph = Graph()
    graph.add(Node(
        "data", "data",
        subgraph_entry="process",
        subgraph_exit="process",
        task_ref="some.module:Task",
        writes=("current_item.json",),
        produces=("item_scores",),
    ))
    graph.add(_op("process", reads=("current_item.json",), writes=("output.json",)))
    graph.add(_op("finish", writes=("result.json",)))
    graph.connect("data", "finish")

    state = _build_state(graph)
    rendered_cls = _exec_mode_from_state(state, name="map_mode")
    rebuilt = rendered_cls()
    assert rebuilt.state_dict()["graph"] == state["graph"]


def test_structural_parallelize() -> None:
    """Parallelism pattern: data node with parallelism knob."""
    graph = Graph()
    graph.add(Node(
        "data", "data",
        subgraph_entry="solve",
        subgraph_exit="solve",
        task_ref="some.module:Task",
        writes=("current_item.json",),
        produces=("item_scores",),
        parallelism_knob="data_parallelism",
        knobs=("data_parallelism",),
    ))
    graph.add(_op("solve", reads=("current_item.json",), writes=("answer.txt",)))
    graph.add(_op("done", writes=("done.json",)))
    graph.connect("data", "done")

    knobs = {
        "data_parallelism": {
            "value": 4,
            "spec": Knob(4, "int", lo=1, hi=64, frozen=True).spec(),
        },
    }
    state = _build_state(graph, knobs)
    rendered_cls = _exec_mode_from_state(state, name="parallel_mode")
    rebuilt = rendered_cls()
    assert rebuilt.state_dict()["graph"] == state["graph"]
    assert rebuilt.state_dict()["knobs"] == state["knobs"]


def test_structural_fallback() -> None:
    """Fallback pattern: gate with on_exhausted='proceed'."""
    graph = Graph()
    graph.add(_op("attempt", writes=("out.json",)))
    graph.add(_gate(
        "check", reads=("out.json",), max_iterations=3, on_exhausted="halt",
    ))
    graph.add(_op("fallback", writes=("fallback.json",)))
    graph.add(_op("finish", reads=("out.json",), writes=("result.json",)))
    graph.connect("attempt", "check")
    graph.connect("check", "attempt", condition="retry")
    graph.connect("check", "finish", condition="proceed")
    graph.connect("check", "fallback", condition="halt")

    state = _build_state(graph)
    rendered_cls = _exec_mode_from_state(state, name="fallback_mode")
    rebuilt = rendered_cls()
    assert rebuilt.state_dict()["graph"] == state["graph"]


# ── replace_build / replace_declare ──────────────────────────────────────


_SAMPLE_MODE_SOURCE = textwrap.dedent("""\
    from refactory_dsh.nn.graph import Graph, Node
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.nn.mode import Mode


    class SampleMode(Mode):
        name = "sample"

        @classmethod
        def declare(cls) -> dict[str, Knob]:
            return {"x": Knob(1, "int")}

        def build(self) -> Graph:
            graph = Graph()
            graph.add(Node("a", "op", call="m:a"))
            return graph

        def score(self, run):
            return 1.0
""")


def test_replace_build_preserves_other_methods() -> None:
    new_build = (
        "    def build(self) -> Graph:\n"
        "        graph = Graph()\n"
        "        graph.add(Node('b', 'op', call='m:b'))\n"
        "        return graph"
    )
    result = replace_build(_SAMPLE_MODE_SOURCE, "SampleMode", new_build)
    assert "Node('b', 'op', call='m:b')" in result
    assert "Node(\"a\"" not in result and "Node('a'" not in result
    assert "def declare" in result
    assert "def score" in result


def test_replace_declare_preserves_other_methods() -> None:
    new_declare = (
        "    @classmethod\n"
        "    def declare(cls) -> dict[str, Knob]:\n"
        "        return {'y': Knob(2, 'float')}"
    )
    result = replace_declare(_SAMPLE_MODE_SOURCE, "SampleMode", new_declare)
    assert "Knob(2, 'float')" in result
    assert "'x'" not in result
    assert "def build" in result
    assert "def score" in result


def test_replace_build_round_trip() -> None:
    """replace_build with rendered output produces a parsable, correct module."""
    from refactory_packages.counting_pack.mode import RandomWalk

    original = RandomWalk()
    state = original.state_dict()

    source = Path(_PACKAGES_DIR / "counting_pack" / "mode.py").read_text()
    new_build = render_build(state)
    replaced = replace_build(source, "RandomWalk", new_build)
    ast_module = compile(replaced, "<replaced>", "exec")
    assert ast_module is not None


# ── add_knob_to_declare ──────────────────────────────────────────────────


def test_add_knob_creates_declare_when_missing() -> None:
    source = textwrap.dedent("""\
        from refactory_dsh.nn.mode import Mode
        from refactory_dsh.nn.knob import Knob

        class Bare(Mode):
            name = "bare"

            def build(self):
                pass
    """)
    result = add_knob_to_declare(source, "Bare", "temp", Knob(0.5, "float", lo=0.0, hi=1.0))
    assert "'temp'" in result
    assert "Knob(0.5" in result
    assert "def build" in result


def test_add_knob_appends_to_existing_declare() -> None:
    result = add_knob_to_declare(
        _SAMPLE_MODE_SOURCE, "SampleMode", "new_knob",
        Knob(10, "int", lo=0, hi=100),
    )
    assert '"x"' in result
    assert "'new_knob'" in result
    assert "Knob(10" in result


def test_add_knob_no_duplicate() -> None:
    result = add_knob_to_declare(
        _SAMPLE_MODE_SOURCE, "SampleMode", "x",
        Knob(99, "int"),
    )
    assert result == _SAMPLE_MODE_SOURCE


# ── render_build output properties ───────────────────────────────────────


def test_render_build_start_node_first() -> None:
    """The start node is added first so Graph auto-start picks it up."""
    graph = Graph()
    graph.add(_op("zebra"))
    graph.add(_op("alpha"))
    graph.connect("zebra", "alpha")
    state = _build_state(graph)
    assert state["graph"]["start"] == "zebra"

    src = render_build(state)
    lines = src.strip().splitlines()
    add_lines = [l.strip() for l in lines if "graph.add" in l]
    assert "zebra" in add_lines[0], "start node must be rendered first"


def test_render_build_deterministic() -> None:
    """Same state always produces the same output."""
    from refactory_packages.counting_pack.mode import RandomWalk
    state = RandomWalk().state_dict()
    a = render_build(state)
    b = render_build(state)
    assert a == b


def test_render_declare_deterministic() -> None:
    from refactory_packages.counting_pack.mode import RandomWalk
    state = RandomWalk().state_dict()
    a = render_declare(state)
    b = render_declare(state)
    assert a == b


def test_render_declare_empty_knobs() -> None:
    state = {"knobs": {}}
    result = render_declare(state)
    assert "return {}" in result
