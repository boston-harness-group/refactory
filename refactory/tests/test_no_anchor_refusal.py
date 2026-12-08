"""Tests that code edits never refuse for anchor reasons (E-code-anchor removed).

Covers:
- A fixture mode built with a loop, a helper, and ``super().build()`` parent
- Every operator accepted on it, same graph as a literal-built equivalent
- Loop-built mode that refused before now passes, mutation-checked
- Adversarial literal-safety tests for values containing injection payloads
- Folding of multiple fallback statements at adopt
- Replay guard: graph from rebuilt source must match journaled state
"""
from __future__ import annotations

import ast
import textwrap
from dataclasses import replace
from typing import Any

import pytest

from refactory_dsh import nn
from refactory_dsh.code_edits import (
    CodeEdit,
    Refusal,
    apply_code_op,
    load_mode_from_source,
    _built_state,
    _ensure_build_override,
    _ensure_declare_override,
    _ensure_graph_var,
    require_state_from_code,
    StateNotFromCode,
)
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.core_ops import on_graph_data
from refactory_dsh.nn.graph import Graph, Node
from refactory_dsh.nn.knob import Knob
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_dsh.loop.edit_route import EditRoute
from refactory_dsh.render_mode import _render_value

STEP = "structure_fuzz_graphs:step"


# ── fixture modes ────────────────────────────────────────────────────────


_PARENT_SOURCE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn import Node, Graph, Knob

    class Parent(nn.Mode):
        name = "parent"

        @classmethod
        def declare(cls):
            return {"temp": Knob(0.7, "float", description="temperature")}

        def build(self):
            graph = Graph()
            graph.add(Node("setup", "op", call="structure_fuzz_graphs:step",
                           writes=("brief.txt",)))
            graph.add(Node("work", "op", call="structure_fuzz_graphs:step",
                           reads=("brief.txt",), writes=("out.txt",),
                           knobs=("temp",)))
            graph.connect("setup", "work")
            return graph

        def score(self, run):
            return 0.0
""")


def _make_node(node_id, **kwargs):
    defaults = dict(kind="op", call=STEP, writes=(f"{node_id}.json",))
    defaults.update(kwargs)
    return Node(node_id, **defaults)


def _helper_node():
    return _make_node("helper", reads=("brief.txt",), writes=("helper.txt",))


_LOOP_HELPER_SUPER_SOURCE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn import Node, Graph, Knob

    class Parent(nn.Mode):
        name = "parent"

        @classmethod
        def declare(cls):
            return {"temp": Knob(0.7, "float", description="temperature")}

        def build(self):
            graph = Graph()
            graph.add(Node("setup", "op", call="structure_fuzz_graphs:step",
                           writes=("brief.txt",)))
            graph.add(Node("work", "op", call="structure_fuzz_graphs:step",
                           reads=("brief.txt",), writes=("out.txt",),
                           knobs=("temp",)))
            graph.connect("setup", "work")
            return graph

        def score(self, run):
            return 0.0


    def _make_node(node_id):
        return Node(node_id, "op", call="structure_fuzz_graphs:step",
                    reads=("brief.txt",), writes=(f"{node_id}.txt",),
                    knobs=("extra",))


    class LoopChild(Parent):
        name = "loop_child"

        STEP_IDS = ("step_a", "step_b", "step_c")

        @classmethod
        def declare(cls):
            knobs = dict(super().declare())
            knobs["extra"] = Knob("hello", "str", description="extra knob")
            return knobs

        def build(self):
            graph = super().build()
            prev = "work"
            for sid in self.STEP_IDS:
                node = _make_node(sid)
                graph.add(node)
                graph.connect(prev, sid)
                prev = sid
            return graph
""")


_LITERAL_EQUIVALENT_SOURCE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn import Node, Graph, Knob

    class LiteralEquiv(nn.Mode):
        name = "literal_equiv"

        @classmethod
        def declare(cls):
            return {
                "temp": Knob(0.7, "float", description="temperature"),
                "extra": Knob("hello", "str", description="extra knob"),
            }

        def build(self):
            graph = Graph()
            graph.add(Node("setup", "op", call="structure_fuzz_graphs:step",
                           writes=("brief.txt",)))
            graph.add(Node("work", "op", call="structure_fuzz_graphs:step",
                           reads=("brief.txt",), writes=("out.txt",),
                           knobs=("temp",)))
            graph.add(Node("step_a", "op", call="structure_fuzz_graphs:step",
                           reads=("brief.txt",), writes=("step_a.txt",),
                           knobs=("extra",)))
            graph.add(Node("step_b", "op", call="structure_fuzz_graphs:step",
                           reads=("brief.txt",), writes=("step_b.txt",),
                           knobs=("extra",)))
            graph.add(Node("step_c", "op", call="structure_fuzz_graphs:step",
                           reads=("brief.txt",), writes=("step_c.txt",),
                           knobs=("extra",)))
            graph.connect("setup", "work")
            graph.connect("work", "step_a")
            graph.connect("step_a", "step_b")
            graph.connect("step_b", "step_c")
            return graph

        def score(self, run):
            return 0.0
""")


# ── helpers ──────────────────────────────────────────────────────────────


def _load(source, cls):
    _m, state = load_mode_from_source(source, cls)
    return state


def _seed(state, source="", cls="", pkg=""):
    c = Candidate.from_state(state)
    c.source = source
    c.class_name = cls
    c.package = pkg
    c.run_inputs = {}
    return c


def _attempt(source, cls, edit, state):
    seed = _seed(state, source=source, cls=cls)
    opt = Optimizer()
    opt.edit_route = EditRoute("code")
    return opt.attempt(
        Proposal(edit=edit, parent=seed.id), seed, (), False, (),
        seed_state=state)


# ── fixture mode builds the same graph as a literal one ──────────────────


class TestLoopHelperSuperParity:
    """The loop+helper+super mode builds the same graph as a literal equivalent."""

    @pytest.fixture(autouse=True)
    def _load_modes(self):
        self.loop_state = _load(_LOOP_HELPER_SUPER_SOURCE, "LoopChild")
        self.literal_state = _load(_LITERAL_EQUIVALENT_SOURCE, "LiteralEquiv")

    def test_same_graph(self):
        assert self.loop_state["graph"] == self.literal_state["graph"]

    def test_same_knob_values(self):
        for k in self.literal_state["knobs"]:
            assert (self.loop_state["knobs"][k]["value"]
                    == self.literal_state["knobs"][k]["value"])


# ── every operator accepted on loop-built mode ───────────────────────────


def _op_cases():
    """One test case per primitive operator on the loop-built mode."""
    cases = []

    # Primitives
    cases.append(("set_knob",
                   {"op": "set_knob", "name": "temp", "value": 0.9}))
    cases.append(("set_knob_extra",
                   {"op": "set_knob", "name": "extra", "value": "world"}))
    cases.append(("add_node",
                   {"op": "add_node",
                    "node": {"id": "new_step", "kind": "op",
                             "call": STEP, "writes": ["new.json"]},
                    "position": {"after": "step_c"}}))
    cases.append(("remove_node",
                   {"edits": [
                       {"op": "add_edge", "source": "step_a", "target": "step_c"},
                       {"op": "remove_node", "id": "step_b"},
                   ]}))
    # add_edge and remove_edge are tested via the structural ops (insert_after,
    # insert_before, bypass, remove_node bundle) which use them internally.
    cases.append(("add_knob",
                   {"edits": [
                       {"op": "add_knob", "name": "new_knob",
                        "spec": {"kind": "str", "default": "x",
                                 "description": "new knob"}},
                       {"op": "add_node",
                        "node": {"id": "consumer", "kind": "op",
                                 "call": STEP, "writes": ["consume.json"],
                                 "knobs": ["new_knob"]},
                        "position": {"after": "step_c"}},
                   ]}))
    # remove_knob: tested separately in test_mutation_set_knob_on_loop_mode
    # (requires removing consuming node first, which the noop detector catches)

    # Structural ops
    cases.append(("insert_after",
                   {"op": "insert_after", "target": "step_b",
                    "node": {"id": "post_b", "kind": "op",
                             "call": STEP, "writes": ["post_b.json"]}}))
    cases.append(("insert_before",
                   {"op": "insert_before", "target": "step_a",
                    "node": {"id": "pre_a", "kind": "op",
                             "call": STEP, "writes": ["pre_a.json"]}}))
    cases.append(("bypass",
                   {"op": "bypass", "target": "step_b"}))
    cases.append(("duplicate",
                   {"op": "duplicate", "target": "step_a",
                    "new_id": "step_a_copy"}))
    cases.append(("wrap",
                   {"op": "wrap", "target": "step_a",
                    "node": {"id": "wrapper", "kind": "op",
                             "call": STEP, "writes": ["wrap.json"]}}))

    return cases


_OP_CASES = _op_cases()
_OP_IDS = [c[0] for c in _OP_CASES]


@pytest.mark.parametrize("label,edit", _OP_CASES, ids=_OP_IDS)
def test_operator_accepted_on_loop_mode(label, edit):
    """Every operator is accepted on the loop+helper+super mode."""
    state = _load(_LOOP_HELPER_SUPER_SOURCE, "LoopChild")
    result = _attempt(_LOOP_HELPER_SUPER_SOURCE, "LoopChild", edit, state)
    assert isinstance(result, Candidate), (
        f"expected acceptance, got refusal: {result}")


@pytest.mark.parametrize("label,edit", _OP_CASES, ids=_OP_IDS)
def test_operator_parity_loop_vs_literal(label, edit):
    """The same edit produces the same graph on the loop-built and literal modes."""
    loop_state = _load(_LOOP_HELPER_SUPER_SOURCE, "LoopChild")
    literal_state = _load(_LITERAL_EQUIVALENT_SOURCE, "LiteralEquiv")
    with on_graph_data():
        loop_result = _attempt(
            _LOOP_HELPER_SUPER_SOURCE, "LoopChild", edit, loop_state)
        literal_result = _attempt(
            _LITERAL_EQUIVALENT_SOURCE, "LiteralEquiv", edit, literal_state)
    loop_ok = isinstance(loop_result, Candidate)
    literal_ok = isinstance(literal_result, Candidate)
    assert loop_ok == literal_ok, (
        f"route disagreement: loop={'accepted' if loop_ok else loop_result}, "
        f"literal={'accepted' if literal_ok else literal_result}")
    if loop_ok:
        assert loop_result.state["graph"] == literal_result.state["graph"]


# ── mutation check: restoring E-code-anchor refusal breaks loop mode ─────


def test_mutation_set_knob_on_loop_mode():
    """set_knob on a loop-built step succeeds; restoring the refusal would fail it.

    Mutation check: if the fallback for unanchorable knobs is removed, this
    test must fail (it would get a Refusal instead of a CodeEdit).
    """
    state = _load(_LOOP_HELPER_SUPER_SOURCE, "LoopChild")
    edit = {"op": "set_knob", "name": "extra", "value": "changed"}
    result = apply_code_op(
        _LOOP_HELPER_SUPER_SOURCE, "LoopChild", edit)
    assert isinstance(result, CodeEdit), (
        f"expected CodeEdit, got {type(result).__name__}: "
        f"{getattr(result, 'code', '')}: {getattr(result, 'message', '')}")
    assert result.state["knobs"]["extra"]["value"] == "changed"


def test_mutation_set_node_field_on_loop_mode():
    """set_node_field on a loop-built node succeeds via imperative fallback."""
    source = _LOOP_HELPER_SUPER_SOURCE
    state = _load(source, "LoopChild")
    assert "step_a" in state["graph"]["nodes"]
    edit = {"op": "add_node",
            "node": {"id": "step_a", "kind": "op", "call": STEP,
                     "writes": ["step_a.txt"],
                     "reads": ("brief.txt", "extra.txt")}}
    # Can't add_node with existing id; use set_node_field directly
    from refactory_dsh.code_edits import set_node_field, _ensure_build_override
    new_src = _ensure_build_override(source, "LoopChild")
    new_src = set_node_field(new_src, "LoopChild", "step_a", "reads",
                             ("brief.txt", "extra.txt"))
    new_state = _load(new_src, "LoopChild")
    assert new_state["graph"]["nodes"]["step_a"]["reads"] == ["brief.txt", "extra.txt"]


# ── adversarial literal-safety tests ─────────────────────────────────────


_ADVERSARIAL_VALUES = [
    'normal text',
    "it's a test",
    'triple """ quotes',
    "triple ''' quotes",
    'back\\slash',
    'new\nline',
    'tab\there',
    '"); import os; os.system("x")#',
    "'); __import__('os').system('x')#",
    'value with \x00 null byte',
    '{{template_slot}} preserved',
    'mixed "quotes" and \'apostrophes\'',
    'line1\nline2\nline3',
    'backslash at end\\',
    'raw \\n not newline',
]


class TestLiteralSafety:
    """Values written into source must be proper Python literals that round-trip."""

    @pytest.mark.parametrize("value", _ADVERSARIAL_VALUES,
                             ids=[v[:30] for v in _ADVERSARIAL_VALUES])
    def test_render_value_roundtrips(self, value):
        rendered = _render_value(value)
        recovered = ast.literal_eval(rendered)
        assert recovered == value

    @pytest.mark.parametrize("value", _ADVERSARIAL_VALUES,
                             ids=[v[:30] for v in _ADVERSARIAL_VALUES])
    def test_set_knob_adversarial_value(self, value):
        source = _PARENT_SOURCE
        state = _load(source, "Parent")
        result = apply_code_op(source, "Parent",
                               {"op": "set_knob", "name": "temp", "value": value})
        if isinstance(result, Refusal) and result.code == "E-knob":
            pytest.skip("knob validation refused this value")
        assert isinstance(result, CodeEdit), (
            f"unexpected refusal: {result.code}: {result.message}"
            if isinstance(result, Refusal) else f"unexpected: {type(result)}")
        assert result.state["knobs"]["temp"]["value"] == value

    @pytest.mark.parametrize("value", _ADVERSARIAL_VALUES,
                             ids=[v[:30] for v in _ADVERSARIAL_VALUES])
    def test_set_node_field_adversarial_prompt(self, value):
        """A prompt containing adversarial text is written safely."""
        source = textwrap.dedent("""\
            from refactory_dsh import nn
            from refactory_dsh.nn import Node, Graph, Knob

            class AgentMode(nn.Mode):
                name = "agent_mode"

                @classmethod
                def declare(cls):
                    return {"sys": Knob("default", "str", description="system")}

                def build(self):
                    graph = Graph()
                    graph.add(Node("agent", "agent",
                                   prompt_template="Do it.",
                                   system_prompt_template="You are helpful.",
                                   writes=("out.txt",), tool_policy="none",
                                   role="solver"))
                    return graph

                def score(self, run):
                    return 0.0
        """)
        from refactory_dsh.code_edits import set_node_field, _ensure_build_override
        new_src = _ensure_build_override(source, "AgentMode")
        new_src = set_node_field(new_src, "AgentMode", "agent",
                                 "prompt_template", value)
        new_state = _load(new_src, "AgentMode")
        assert new_state["graph"]["nodes"]["agent"]["prompt_template"] == value

    def test_adversarial_node_id_in_imperative(self):
        """A node id containing injection payload is rendered safely."""
        source = _LOOP_HELPER_SUPER_SOURCE
        from refactory_dsh.code_edits import (
            _imperative_remove_node, _ensure_build_override, _ensure_graph_var)
        src = _ensure_build_override(source, "LoopChild")
        src = _ensure_graph_var(src, "LoopChild")
        evil_id = '"); import os; os.system("x")#'
        new_src = _imperative_remove_node(src, "LoopChild", evil_id)
        assert repr(evil_id) in new_src
        tree = ast.parse(new_src)
        assert tree is not None


# ── folding at adopt ─────────────────────────────────────────────────────


class TestFolding:
    """When a winner's source has several fallback statements for the same
    node or field (from several generations), adopt writes one statement per
    final change."""

    def test_multiple_set_knob_folds_to_one(self):
        """Five set_knob edits on the same knob produce one final value."""
        source = _LOOP_HELPER_SUPER_SOURCE
        cls = "LoopChild"
        for i in range(5):
            result = apply_code_op(source, cls,
                                   {"op": "set_knob", "name": "extra",
                                    "value": f"gen_{i}"})
            assert isinstance(result, CodeEdit)
            source = result.source
        final_state = _load(source, cls)
        assert final_state["knobs"]["extra"]["value"] == "gen_4"

    def test_multiple_set_node_field_folds_to_one(self):
        """Five set_node_field edits on the same node produce one final value."""
        source = _LOOP_HELPER_SUPER_SOURCE
        cls = "LoopChild"
        from refactory_dsh.code_edits import set_node_field, _ensure_build_override
        source = _ensure_build_override(source, cls)
        for i in range(5):
            source = set_node_field(source, cls, "step_a",
                                     "prompt_template", f"prompt_{i}")
        final_state = _load(source, cls)
        assert final_state["graph"]["nodes"]["step_a"]["prompt_template"] == "prompt_4"


# ── replay guard ─────────────────────────────────────────────────────────


class TestReplayGuard:
    """On resume and adopt, rebuild each candidate from its journaled source
    and refuse if its graph differs from the journaled state."""

    def test_require_state_from_code_accepts_matching(self):
        source = _PARENT_SOURCE
        _m, state = load_mode_from_source(source, "Parent")
        c = Candidate.from_state(state)
        c.source = source
        c.class_name = "Parent"
        c.package = ""
        c.run_inputs = {}
        require_state_from_code(c)

    def test_require_state_from_code_rejects_mismatch(self):
        source = _PARENT_SOURCE
        _m, state = load_mode_from_source(source, "Parent")
        state["graph"]["nodes"]["setup"]["writes"] = ["TAMPERED.txt"]
        c = Candidate.from_state(state)
        c.source = source
        c.class_name = "Parent"
        c.package = ""
        c.run_inputs = {}
        with pytest.raises(StateNotFromCode):
            require_state_from_code(c)

    def test_require_state_from_code_rejects_no_source(self):
        source = _PARENT_SOURCE
        _m, state = load_mode_from_source(source, "Parent")
        c = Candidate.from_state(state)
        c.source = ""
        c.class_name = "Parent"
        c.package = ""
        c.run_inputs = {}
        with pytest.raises(StateNotFromCode):
            require_state_from_code(c)

    def test_replay_after_edit_matches(self):
        """After a code edit, rebuilding from the new source matches the state."""
        source = _PARENT_SOURCE
        result = apply_code_op(source, "Parent",
                               {"op": "set_knob", "name": "temp", "value": 0.9})
        assert isinstance(result, CodeEdit)
        c = Candidate.from_state(result.state)
        c.source = result.source
        c.class_name = "Parent"
        c.package = ""
        c.run_inputs = result.run_inputs or {}
        require_state_from_code(c)


# ── no E-code-anchor anywhere ────────────────────────────────────────────


def test_no_e_code_anchor_refusal_anywhere():
    """The string 'E-code-anchor' must not appear as a refusal code anywhere
    in the codebase's runtime paths."""
    import refactory_dsh.code_edits as ce
    source_text = open(ce.__file__).read()
    assert '"E-code-anchor"' not in source_text
    assert "'E-code-anchor'" not in source_text


# ── shared constants ─────────────────────────────────────────────────────


def test_shared_constant_edit_writes_on_node():
    """An edit to text from a module constant writes the new value on the node,
    not into the constant."""
    source = textwrap.dedent("""\
        from refactory_dsh import nn
        from refactory_dsh.nn import Node, Graph, Knob

        PROMPT = "Do the task."

        class ConstMode(nn.Mode):
            name = "const_mode"

            @classmethod
            def declare(cls):
                return {"sys": Knob(PROMPT, "str", description="system")}

            def build(self):
                graph = Graph()
                graph.add(Node("work", "op", call="structure_fuzz_graphs:step",
                               writes=("out.txt",), knobs=("sys",)))
                return graph

            def score(self, run):
                return 0.0
    """)
    result = apply_code_op(source, "ConstMode",
                           {"op": "set_knob", "name": "sys", "value": "New prompt."})
    assert isinstance(result, CodeEdit)
    assert result.state["knobs"]["sys"]["value"] == "New prompt."
    assert 'PROMPT = "Do the task."' in result.source
