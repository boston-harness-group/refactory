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

import ast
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


def _all_mode_classes() -> list[type[Mode]]:
    """Discover every mode class via the registry, so new packages are covered."""
    from refactory_dsh import registry

    classes: list[type[Mode]] = []
    seen: set[str] = set()
    for _name, pkg in sorted(registry.discover().items()):
        for mode_cls in pkg.modes:
            key = f"{mode_cls.__module__}.{mode_cls.__name__}"
            if key not in seen:
                seen.add(key)
                classes.append(mode_cls)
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


def test_replace_declare_no_decorator_stacking() -> None:
    """After 3 replacements, there is exactly one @classmethod."""
    source = _SAMPLE_MODE_SOURCE
    for i in range(3):
        new_declare = render_declare({
            "knobs": {
                "x": {"value": i, "spec": Knob(i, "int").spec()},
            }
        })
        source = replace_declare(source, "SampleMode", new_declare)
    count = source.count("@classmethod")
    assert count == 1, f"expected 1 @classmethod, got {count}"
    code = compile(source, "<stacking_test>", "exec")
    ns: dict[str, Any] = {}
    exec(code, ns)
    inst = ns["SampleMode"]()
    assert inst.state_dict()["knobs"]["x"]["value"] == 2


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


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_replace_build_round_trip(mode_cls: type[Mode]) -> None:
    """replace_build/replace_declare → exec → instantiate → state matches."""
    mod_file = Path(sys.modules[mode_cls.__module__].__file__)
    source = mod_file.read_text()
    original = mode_cls()
    state = original.state_dict()

    replaced = source
    new_build = render_build(state)
    try:
        replaced = replace_build(replaced, mode_cls.__name__, new_build)
    except ValueError:
        pass

    new_declare = render_declare(state)
    try:
        replaced = replace_declare(replaced, mode_cls.__name__, new_declare)
    except ValueError:
        pass

    if replaced == source:
        pytest.skip("no build or declare method in source")

    compile(replaced, str(mod_file), "exec")

    module = sys.modules[mode_cls.__module__]
    ns = dict(vars(module))
    ns.update({"Graph": Graph, "Node": Node, "Knob": Knob})
    tree = ast.parse(replaced)
    cls_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == mode_cls.__name__:
            cls_node = node
            break
    assert cls_node is not None
    cls_source = ast.get_source_segment(replaced, cls_node)
    exec(compile(cls_source, str(mod_file), "exec"), ns)
    rebuilt_cls = ns[mode_cls.__name__]
    rebuilt = rebuilt_cls()
    rebuilt_state = rebuilt.state_dict()

    assert rebuilt_state["graph"] == state["graph"], "graph mismatch after splice"
    assert rebuilt_state["knobs"] == state["knobs"], "knobs mismatch after splice"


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


def test_add_knob_name_in_description_not_duplicate() -> None:
    """A knob name appearing only inside a description string is not a duplicate."""
    source = textwrap.dedent("""\
        from refactory_dsh.nn.knob import Knob
        from refactory_dsh.nn.mode import Mode

        class MyMode(Mode):
            name = "my"

            @classmethod
            def declare(cls) -> dict[str, Knob]:
                return {"alpha": Knob(1, "int", description="controls alpha")}
    """)
    result = add_knob_to_declare(source, "MyMode", "alpha_rate", Knob(0.5, "float"))
    assert "'alpha_rate'" in result


def test_add_knob_and_remove_knob_around_a_dict_comprehension() -> None:
    """A declare() that builds its dict with a comprehension (ordinary harness code) takes
    a new knob around it, and gives one up by a filter around it: the comprehension
    still builds the rest. (It used to be refused, which left such harnesses unsearchable
    once edits became code.)"""
    from refactory_dsh.render_mode import remove_knob_around_return

    source = textwrap.dedent("""\
        from refactory_dsh.nn.knob import Knob
        from refactory_dsh.nn.mode import Mode

        class MyMode(Mode):
            name = "my"

            @classmethod
            def declare(cls) -> dict[str, Knob]:
                return {k: Knob(0, "int") for k in ("a", "b")}
    """)
    added = add_knob_to_declare(source, "MyMode", "new", Knob(1, "int"))
    namespace: dict[str, Any] = {}
    exec(compile(added, "<mode>", "exec"), namespace)  # noqa: S102 - the test's own source
    knobs = namespace["MyMode"].declare()
    assert sorted(knobs) == ["a", "b", "new"] and knobs["new"].default == 1
    removed = remove_knob_around_return(source, "MyMode", "a")
    namespace = {}
    exec(compile(removed, "<mode>", "exec"), namespace)  # noqa: S102
    assert sorted(namespace["MyMode"].declare()) == ["b"]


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


# ── flow order ──────────────────────────────────────────────────────────


def _extract_node_ids(src: str) -> list[str]:
    """Extract node ids from rendered build source, in order."""
    import re
    ids: list[str] = []
    for m in re.finditer(r"graph\.add\(Node\(\s*['\"]([^'\"]+)['\"]", src):
        ids.append(m.group(1))
    return ids


def test_render_build_flow_order_chain() -> None:
    """Nodes follow the graph's flow, not alphabetical order."""
    graph = Graph()
    graph.add(_op("zebra", writes=("z.json",)))
    graph.add(_op("middle", reads=("z.json",), writes=("m.json",)))
    graph.add(_op("alpha", reads=("m.json",), writes=("a.json",)))
    graph.connect("zebra", "middle")
    graph.connect("middle", "alpha")

    src = render_build(_build_state(graph))
    assert _extract_node_ids(src) == ["zebra", "middle", "alpha"]


def test_render_build_flow_order_gate_loop() -> None:
    """Gate reloop: work → gate → (retry→work, proceed→finish)."""
    graph = Graph()
    graph.add(_op("work", writes=("out.json",)))
    graph.add(_gate("check", reads=("out.json",), max_iterations=5))
    graph.add(_op("done", reads=("out.json",), writes=("result.json",)))
    graph.connect("work", "check")
    graph.connect("check", "work", condition="retry")
    graph.connect("check", "done", condition="proceed")

    src = render_build(_build_state(graph))
    assert _extract_node_ids(src) == ["work", "check", "done"]


def test_render_build_flow_order_data_subgraph() -> None:
    """Data-node subgraph is emitted entry → exit before the continuation."""
    graph = Graph()
    graph.add(_op("prepare", writes=("ready.json",)))
    graph.add(Node(
        "loop", "data", subgraph_entry="inner_a", subgraph_exit="inner_b",
        task_ref="some.module:Task", writes=("item.json",),
    ))
    graph.add(_op("inner_a", reads=("item.json",), writes=("x.json",)))
    graph.add(_op("inner_b", reads=("x.json",), writes=("y.json",)))
    graph.add(_op("wrapup", writes=("done.json",)))
    graph.connect("prepare", "loop")
    graph.connect("loop", "wrapup")
    graph.connect("inner_a", "inner_b")

    src = render_build(_build_state(graph))
    assert _extract_node_ids(src) == [
        "prepare", "loop", "inner_a", "inner_b", "wrapup",
    ]


def test_render_build_flow_order_fork() -> None:
    """Fork targets are emitted before the join."""
    graph = Graph()
    graph.add(_op("start_node", writes=("s.json",)))
    graph.add(Node(
        "split", "fork", targets=("branch_b", "branch_a"),
    ))
    graph.add(_op("branch_a", reads=("s.json",), writes=("a.json",)))
    graph.add(_op("branch_b", reads=("s.json",), writes=("b.json",)))
    graph.add(Node(
        "merge", "join", sources=("branch_a", "branch_b"),
    ))
    graph.add(_op("end_node", reads=("a.json", "b.json"), writes=("done.json",)))
    graph.connect("start_node", "split")
    graph.connect("split", "merge")
    graph.connect("merge", "end_node")

    src = render_build(_build_state(graph))
    ids = _extract_node_ids(src)
    assert ids[0] == "start_node"
    assert ids[1] == "split"
    assert ids.index("branch_b") < ids.index("merge")
    assert ids.index("branch_a") < ids.index("merge")
    assert ids.index("merge") < ids.index("end_node")


def test_render_build_edges_follow_flow_order() -> None:
    """Edges are emitted in the same flow order as their source nodes."""
    graph = Graph()
    graph.add(_op("zebra", writes=("z.json",)))
    graph.add(_op("alpha", reads=("z.json",), writes=("a.json",)))
    graph.connect("zebra", "alpha")

    src = render_build(_build_state(graph))
    connect_lines = [l.strip() for l in src.splitlines() if "graph.connect" in l]
    assert len(connect_lines) == 1
    assert "'zebra'" in connect_lines[0]


# ── line length ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_render_build_line_length(mode_cls: type[Mode]) -> None:
    """No rendered line exceeds 100 characters."""
    state = mode_cls().state_dict()
    src = render_build(state)
    for i, line in enumerate(src.splitlines(), 1):
        assert len(line) <= 100, (
            f"line {i} is {len(line)} chars: {line[:100]}..."
        )


# ── wrapped strings ────────────────────────────────────────────────────


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_wrapped_strings_equal_originals(mode_cls: type[Mode]) -> None:
    """Wrapped string literals evaluate to the same value as the originals."""
    state = mode_cls().state_dict()
    graph = Graph.from_state(state["graph"])

    rendered_cls = _exec_mode_from_state(state, name=f"ws_{mode_cls.name}")
    rebuilt_graph = Graph.from_state(rendered_cls().state_dict()["graph"])

    for node_id in graph.nodes:
        orig = graph.nodes[node_id]
        rebuilt = rebuilt_graph.nodes[node_id]
        for field in ("prompt_template", "notes", "system_prompt_template"):
            assert getattr(rebuilt, field) == getattr(orig, field), (
                f"node {node_id!r} field {field!r} differs after wrapping"
            )


# ── declare line length ───────────────────────────────────────────────────


@pytest.mark.parametrize("mode_cls", ALL_MODES, ids=MODE_IDS)
def test_render_declare_line_length(mode_cls: type[Mode]) -> None:
    """No rendered declare line exceeds 100 characters."""
    state = mode_cls().state_dict()
    src = render_declare(state)
    for i, line in enumerate(src.splitlines(), 1):
        assert len(line) <= 100, (
            f"line {i} is {len(line)} chars: {line[:100]}..."
        )


# ── defaults parameter ───────────────────────────────────────────────────


def test_render_declare_defaults_values() -> None:
    """defaults='values' uses the current value as the Knob default."""
    state = {
        "knobs": {
            "lr": {
                "value": 0.01,
                "spec": {"default": 0.1, "kind": "float"},
            }
        }
    }
    src = render_declare(state, defaults="values")
    assert "0.01" in src
    assert "0.1" not in src


def test_render_declare_defaults_original() -> None:
    """defaults='original' keeps spec.default as the Knob default."""
    state = {
        "knobs": {
            "lr": {
                "value": 0.01,
                "spec": {"default": 0.1, "kind": "float"},
            }
        }
    }
    src_values = render_declare(state, defaults="values")
    src_original = render_declare(state, defaults="original")
    assert "Knob(0.01" in src_values
    assert "Knob(0.1" in src_original

    source = textwrap.dedent("""\
        from refactory_dsh.nn.graph import Graph, Node
        from refactory_dsh.nn.knob import Knob
        from refactory_dsh.nn.mode import Mode

        class _Test(Mode):
            name = '_test_orig'

        {declare}

            def build(self) -> Graph:
                return Graph()
    """).format(declare=src_original)
    ns: dict[str, Any] = {}
    exec(source, ns)
    inst = ns["_Test"]()
    assert inst.state_dict()["knobs"]["lr"]["spec"]["default"] == 0.1


def test_render_declare_defaults_invalid() -> None:
    with pytest.raises(ValueError, match="defaults must be"):
        render_declare({"knobs": {}}, defaults="bogus")


# ── float('inf') and float('nan') ────────────────────────────────────────


def test_render_value_inf_nan() -> None:
    """float('inf'), float('-inf') and float('nan') render as valid Python."""
    from refactory_dsh.render_mode import _render_value

    for val, expected in [
        (float("inf"), "float('inf')"),
        (float("-inf"), "float('-inf')"),
        (float("nan"), "float('nan')"),
    ]:
        rendered = _render_value(val)
        assert rendered == expected
        evaled = eval(rendered)
        if val != val:
            assert evaled != evaled
        else:
            assert evaled == val


def test_inf_knob_round_trip() -> None:
    """A knob with inf default renders and execs without NameError."""
    state = {
        "knobs": {
            "budget": {
                "value": float("inf"),
                "spec": {"default": float("inf"), "kind": "float"},
            }
        }
    }
    src = render_declare(state)
    assert "float('inf')" in src
    source = textwrap.dedent("""\
        from refactory_dsh.nn.graph import Graph, Node
        from refactory_dsh.nn.knob import Knob
        from refactory_dsh.nn.mode import Mode

        class _InfMode(Mode):
            name = '_inf_test'

        {declare}

            def build(self) -> Graph:
                return Graph()
    """).format(declare=src)
    ns: dict[str, Any] = {}
    exec(source, ns)
    inst = ns["_InfMode"]()
    assert inst.state_dict()["knobs"]["budget"]["value"] == float("inf")


# ── empty start ──────────────────────────────────────────────────────────


def test_empty_start_preserved() -> None:
    """An empty start does not come back as the first node."""
    graph = Graph()
    graph.add(_op("alpha"))
    graph.add(_op("beta"))
    graph.connect("alpha", "beta")
    state = _build_state(graph)
    state["graph"]["start"] = ""

    rendered_cls = _exec_mode_from_state(state, name="empty_start")
    rebuilt = rendered_cls()
    assert rebuilt.state_dict()["graph"]["start"] == ""


# ── all-fields synthetic round-trip ──────────────────────────────────────


def test_all_fields_synthetic_round_trip() -> None:
    """A state using every Node, Graph and Knob field round-trips exactly."""

    class AllFields(Mode):
        name = "all_fields"

        @classmethod
        def declare(cls) -> dict[str, Knob]:
            return {
                "k1": Knob(
                    42, "int", lo=0, hi=100, frozen=True,
                    description="a test knob",
                ),
                "k2": Knob(
                    "solve carefully", "str",
                    values=("solve carefully", "solve quickly"),
                    required=True,
                    description="strategy",
                ),
            }

        def build(self) -> Graph:
            graph = Graph()
            graph.add(Node(
                "op1", "op",
                call="some.module:func",
                knobs=("k1",),
                reads=("in.json",),
                required_reads=("in.json",),
                writes=("out.json",),
                produces=("score",),
                notes="op notes",
                blocking=False,
                score_effect="none",
                code="print(1)",
                inputs=("prev_score",),
                knob_outputs={"out.json": ("k1",), "score": ()},
                sealed_script=True,
                renames={"reads": {"old.json": "in.json"}},
            ))
            graph.add(Node(
                "agent1", "agent",
                prompt_template="solve {{task}}",
                system_prompt_template="you are a solver",
                role="worker",
                tools=("tool_a", "tool_b"),
                knobs=("k2",),
                reads=("out.json",),
                writes=("answer.txt",),
                produces=("solution",),
                notes="agent notes",
                resource_role="work",
                feedback_keys=("prev_answer",),
                timeout_s=120,
                retry={"on": ["timeout"], "times": 1, "timeout_factor": 2},
                outputs_only=True,
                workspace={"kind": "scratch"},
                route={"model": "fast"},
                tool_policy="none",
                keeps_tool_markup=True,
                field_bindings=(("prompt_template", "k2"),),
            ))
            graph.add(Node(
                "gate1", "gate",
                evaluator="some.module:judge",
                gate_kind="fn",
                knobs=("k1",),
                reads=("answer.txt",),
                writes=("verdict.json",),
                max_iterations=5,
                on_exhausted="halt",
                notes="gate notes",
            ))
            graph.add(Node(
                "fork1", "fork",
                targets=("branch_a", "branch_b"),
                optional_targets=("branch_b",),
            ))
            graph.add(Node(
                "branch_a", "op", call="some.module:a",
                writes=("a.json",),
            ))
            graph.add(Node(
                "branch_b", "op", call="some.module:b",
                writes=("b.json",),
            ))
            graph.add(Node(
                "join1", "join",
                sources=("branch_a", "branch_b"),
            ))
            graph.add(Node(
                "data1", "data",
                subgraph_entry="inner",
                subgraph_exit="inner",
                task_ref="some.module:Task",
                source_path="/data/items.jsonl",
                source_format="jsonl",
                inline_items=({"id": 1, "text": "hello"},),
                limit=10,
                parallelism_knob="k1",
                knobs=("k1",),
                writes=("current.json",),
                produces=("item_scores",),
            ))
            graph.add(Node(
                "inner", "op", call="some.module:inner",
                reads=("current.json",), writes=("result.json",),
            ))
            graph.connect("op1", "agent1")
            graph.connect("agent1", "gate1")
            graph.connect("gate1", "agent1", condition="retry")
            graph.connect("gate1", "fork1", condition="proceed")
            graph.connect("fork1", "join1")
            graph.connect("join1", "data1")
            return graph

    original = AllFields()
    state = original.state_dict()

    rendered_cls = _exec_mode_from_state(state, name="all_fields")
    rebuilt = rendered_cls()
    rebuilt_state = rebuilt.state_dict()

    assert rebuilt_state["graph"] == state["graph"]
    assert rebuilt_state["knobs"] == state["knobs"]

    for node_id in state["graph"]["nodes"]:
        orig_node = state["graph"]["nodes"][node_id]
        rebuilt_node = rebuilt_state["graph"]["nodes"][node_id]
        for field_name in orig_node:
            assert rebuilt_node[field_name] == orig_node[field_name], (
                f"node {node_id!r} field {field_name!r} differs"
            )


# ── parse_source: a patched text parses only from its first changed statement ──

_SPLICE_BASE = textwrap.dedent('''\
    """Doc."""
    import os

    PROMPT = "a\\u2028b \\x0c c"  # a line separator and a form feed in a string


    class A:
        def build(self):
            graph = 1
            return graph


    @staticmethod
    def helper():
        return 2


    x = 1; y = 2
    class B:
        def build(self):
            graph = 2
            return graph
    ''').replace("\\u2028", "\u2028").replace("\\x0c", "\x0c")


def _fresh_parse_cache() -> None:
    from refactory_dsh import render_mode

    render_mode.parse_source.cache_clear()
    render_mode._RECENT_PARSES.clear()


@pytest.mark.parametrize("old, new, reused", [
    # A line added in a class: the statements before it come from the earlier parse.
    ("        graph = 1\n", "        graph = 1\n        graph.x = 3\n", 3),
    # A line added in the last class, behind ``x = 1; y = 2`` (no cut between those two).
    ("        graph = 2\n", "        graph = 2\n        graph.y = 4\n", 7),
    # A change to ``y``, which shares its line with ``x``: cut before ``x``.
    ("x = 1; y = 2\n", "x = 1; y = 3\n", 5),
    # A changed decorated function: cut at its ``@``.
    ("    return 2\n", "    return 22\n", 4),
    # A new top-level statement after a class.
    ("@staticmethod\n", "z = 9\n@staticmethod\n", 4),
    # Lines deleted across statements.
    ("x = 1; y = 2\nclass B:\n", "class B:\n", 5),
])
def test_a_patched_text_parses_as_a_fresh_parse(old, new, reused) -> None:
    from refactory_dsh.render_mode import _reparse_tail, parse_source

    assert _SPLICE_BASE.count(old) == 1
    patched = _SPLICE_BASE.replace(old, new)
    _fresh_parse_cache()
    base_tree = parse_source(_SPLICE_BASE)
    spliced = _reparse_tail(patched)
    assert spliced is not None
    assert ast.dump(spliced, include_attributes=True) == ast.dump(
        ast.parse(patched), include_attributes=True)
    # The statements before the change are the earlier tree's own.
    assert spliced.body[:reused] == base_tree.body[:reused]
    assert spliced.body[reused] is not base_tree.body[reused]
    assert ast.dump(parse_source(patched), include_attributes=True) == ast.dump(
        ast.parse(patched), include_attributes=True)


@pytest.mark.parametrize("base, patched", [
    # A decorator written ``@(`` with its name on the next line: no cut at the name.
    ("import os\n\n@(\n    staticmethod)\ndef f():\n    return 1\n",
     "import os\n\n@(\n    staticmethod)\ndef f():\n    return 2\n"),
    # A lone backslash joins the next line: no cut after it.
    ("x = 1\n\\\nclass B:\n    pass\n", "x = 1\n\\\nclass B:\n    z = 1\n"),
    ("x = 1 \\\n\nclass B:\n    pass\n", "x = 1 \\\n\nclass B:\n    z = 1\n"),
    # ``\r`` ends lines for the parser too: always a whole parse.
    ("x = 1\r\nclass B:\r\n    pass\r\n", "x = 1\r\nclass B:\r\n    z = 1\r\n"),
])
def test_a_text_that_cannot_be_cut_parses_whole(base, patched) -> None:
    from refactory_dsh.render_mode import _reparse_tail, parse_source

    _fresh_parse_cache()
    parse_source(base)
    spliced = _reparse_tail(patched)
    if spliced is not None:
        assert ast.dump(spliced, include_attributes=True) == ast.dump(
            ast.parse(patched), include_attributes=True)
    assert ast.dump(parse_source(patched), include_attributes=True) == ast.dump(
        ast.parse(patched), include_attributes=True)


def test_a_patch_that_breaks_the_code_raises_what_a_whole_parse_raises() -> None:
    from refactory_dsh.render_mode import parse_source

    _fresh_parse_cache()
    parse_source(_SPLICE_BASE)
    broken = _SPLICE_BASE.replace("graph = 2\n", "graph = (2\n")
    with pytest.raises(SyntaxError) as whole:
        ast.parse(broken)
    with pytest.raises(SyntaxError) as kept:
        parse_source(broken)
    assert (kept.value.msg, kept.value.lineno, kept.value.offset) == (
        whole.value.msg, whole.value.lineno, whole.value.offset)
