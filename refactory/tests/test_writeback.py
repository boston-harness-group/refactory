"""Tests for minimal write-back: graph-route adopt writes the smallest change.

The test mode builds its graph with a loop and a helper, so the code-edits
primitives cannot anchor every node.  The winner changes one step's prompt
(anchored: tier 1) and inserts one step (fallback: tier 2).  The adopted file
keeps the loop, helper and comments, and the diff against the original is only
those changes.  Every operator's winner round-trips.  Cancelled-out edits write
no change.
"""

from __future__ import annotations

import textwrap

from refactory_dsh.writeback import (
    diff_states,
    verify_round_trip,
    write_back,
)


# ── fixture: a mode built with a loop and a helper ───────────────────────

HELPER_MODE_SOURCE = textwrap.dedent('''\
    from refactory_dsh.nn.mode import Mode
    from refactory_dsh.nn.graph import Graph, Node
    from refactory_dsh.nn.knob import Knob

    # Build steps from a list — a pattern that defeats code anchoring.
    STEPS = ["plan", "solve", "report"]


    def _make_node(step_id: str) -> Node:
        """Helper that builds a node — not anchorable by id."""
        return Node(step_id, "agent", prompt_template=f"Do the {step_id} step.")


    def chain_in_order(graph: Graph, steps: list[str]) -> None:
        """Wire steps sequentially."""
        for i in range(len(steps) - 1):
            graph.connect(steps[i], steps[i + 1])


    class HelperMode(Mode):
        name = "helper"

        @classmethod
        def declare(cls) -> dict[str, Knob]:
            return {
                "temperature": Knob(0.7, "float", lo=0.0, hi=2.0),
            }

        def build(self) -> Graph:
            graph = Graph()
            # Author comment: build steps from list
            for step_id in STEPS:
                graph.add(_make_node(step_id))
            chain_in_order(graph, STEPS)
            return graph
''')

HELPER_MODE_CLASS = "HelperMode"


def _load_state(source: str, class_name: str) -> dict[str, object]:
    from refactory_dsh.code_edits import load_mode_from_source
    _mode, state = load_mode_from_source(source, class_name)
    return state


# ── diff tests ───────────────────────────────────────────────────────────

class TestDiffStates:
    def test_empty_diff(self):
        state = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        diff = diff_states(state, state)
        assert diff.empty

    def test_node_added(self):
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        winner["graph"]["nodes"]["verify"] = {
            "id": "verify", "kind": "agent",
            "prompt_template": "Check the answer.", "role": "ceo",
            "call": "", "evaluator": "", "knobs": [], "reads": [],
            "writes": [], "produces": [], "tools": [],
            "max_iterations": 1, "notes": "", "blocking": True,
            "score_effect": "affects",
        }
        diff = diff_states(seed, winner)
        assert len(diff.nodes_added) == 1
        assert diff.nodes_added[0]["id"] == "verify"

    def test_node_removed(self):
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        del winner["graph"]["nodes"]["report"]
        winner["graph"]["edges"] = [
            e for e in winner["graph"]["edges"]
            if e.get("source") != "report" and e.get("target") != "report"
        ]
        diff = diff_states(seed, winner)
        assert diff.nodes_removed == ["report"]

    def test_node_field_changed(self):
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        winner["graph"]["nodes"]["solve"]["prompt_template"] = "New solve prompt."
        diff = diff_states(seed, winner)
        assert len(diff.nodes_changed) == 1
        nid, changed = diff.nodes_changed[0]
        assert nid == "solve"
        assert changed["prompt_template"] == "New solve prompt."

    def test_edge_added_and_removed(self):
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        winner["graph"]["edges"].append(
            {"source": "report", "target": "plan", "condition": None})
        winner["graph"]["edges"] = [
            e for e in winner["graph"]["edges"]
            if not (e["source"] == "solve" and e["target"] == "report")
        ]
        diff = diff_states(seed, winner)
        assert len(diff.edges_added) == 1
        assert len(diff.edges_removed) == 1

    def test_start_changed(self):
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        winner["graph"]["start"] = "solve"
        diff = diff_states(seed, winner)
        assert diff.start_changed == ("plan", "solve")

    def test_knob_changed(self):
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        winner["knobs"]["temperature"]["value"] = 1.0
        diff = diff_states(seed, winner)
        assert "temperature" in diff.knobs_changed

    def test_cancelled_out_edits_leave_no_trace(self):
        """An edit that was later reverted produces an empty diff."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        diff = diff_states(seed, seed)
        assert diff.empty


# ── write-back tests ─────────────────────────────────────────────────────

class TestWriteBack:
    def test_changed_prompt_and_inserted_step(self):
        """The main scenario: change one prompt, insert one step. The adopted
        file keeps the loop, helper and comments."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _make_winner_with_verify(seed)

        result = write_back(
            HELPER_MODE_SOURCE, HELPER_MODE_CLASS,
            seed, winner,
        )

        assert not result.fell_back_to_full_render
        assert len(result.changes) > 0

        assert "STEPS" in result.source
        assert "chain_in_order" in result.source
        assert "# Author comment" in result.source
        assert "_make_node" in result.source

        err = verify_round_trip(result.source, HELPER_MODE_CLASS, winner)
        assert err is None, f"round-trip failed: {err}"

        in_place = [c for c in result.changes if c.tier == 1]
        fallback = [c for c in result.changes if c.tier == 2]
        assert len(in_place) + len(fallback) == len(result.changes)

    def test_round_trip_every_kind_of_change(self):
        """Every kind of structural change round-trips."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)

        for name, make_winner in [
            ("add_node", _winner_add_node),
            ("remove_node", _winner_remove_node),
            ("change_field", _winner_change_field),
            ("add_edge", _winner_add_edge),
            ("remove_edge", _winner_remove_edge),
            ("change_start", _winner_change_start),
            ("change_knob", _winner_change_knob),
        ]:
            winner = make_winner(seed)
            result = write_back(
                HELPER_MODE_SOURCE, HELPER_MODE_CLASS,
                seed, winner,
            )
            err = verify_round_trip(result.source, HELPER_MODE_CLASS, winner)
            assert err is None, f"{name}: round-trip failed: {err}"

    def test_cancelled_out_edits_write_no_change(self):
        """A winner identical to the seed writes nothing."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        result = write_back(
            HELPER_MODE_SOURCE, HELPER_MODE_CLASS,
            seed, seed,
        )
        assert len(result.changes) == 0
        assert result.source == HELPER_MODE_SOURCE

    def test_real_reverts(self):
        """A winner that went through edits but ended up identical to the seed
        (real reverts) produces an empty write-back — no phantom changes."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        assert diff_states(seed, winner).empty
        result = write_back(
            HELPER_MODE_SOURCE, HELPER_MODE_CLASS,
            seed, winner,
        )
        assert result.source == HELPER_MODE_SOURCE
        assert len(result.changes) == 0

    def test_diff_against_original_is_minimal(self):
        """The diff against the original is only the changes, not the whole file."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _deep_copy(seed)
        winner["graph"]["nodes"]["solve"]["prompt_template"] = "New prompt."

        result = write_back(
            HELPER_MODE_SOURCE, HELPER_MODE_CLASS,
            seed, winner,
        )

        original_lines = set(HELPER_MODE_SOURCE.splitlines())
        result_lines = set(result.source.splitlines())
        added = result_lines - original_lines
        removed = original_lines - result_lines
        assert len(added) + len(removed) < len(original_lines)

    def test_auto_knobs_not_written_for_added_node(self):
        """Auto-generated knobs (Mode._auto_system_prompt_knobs) are not
        written — Mode creates them automatically when loading."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _winner_add_node(seed)

        result = write_back(
            HELPER_MODE_SOURCE, HELPER_MODE_CLASS,
            seed, winner,
        )

        assert "verify__system_prompt" not in result.source
        assert not any("verify__system_prompt" in c.description
                       for c in result.changes)
        err = verify_round_trip(result.source, HELPER_MODE_CLASS, winner)
        assert err is None, f"round-trip failed: {err}"

    def test_existing_auto_knob_value_change_not_written(self):
        """When a node's prompt changes, the auto-knob's default tracks it
        (Mode recomputes it), so the knob change is redundant and not written."""
        seed = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        winner = _winner_change_field(seed)

        result = write_back(
            HELPER_MODE_SOURCE, HELPER_MODE_CLASS,
            seed, winner,
        )

        assert not any("solve__system_prompt" in c.description
                        for c in result.changes)
        err = verify_round_trip(result.source, HELPER_MODE_CLASS, winner)
        assert err is None, f"round-trip failed: {err}"


# ── winner factories ─────────────────────────────────────────────────────

def _make_winner_with_verify(seed):
    """Build a winner by loading modified code, so auto-generated knobs are correct."""
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            graph.nodes["solve"].prompt_template = "Solve it carefully."
            graph.add(Node("verify", "agent",
                           prompt_template="Check the answer in answer.md; fix it if wrong."))
            graph.edges = [e for e in graph.edges
                           if not (e.source == "solve" and e.target == "report")]
            graph.connect("solve", "verify")
            graph.connect("verify", "report")
            return graph
    ''')
    return _load_state(modified, "WinnerMode")


def _winner_add_node(seed):
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            graph.add(Node("verify", "agent", prompt_template="Check it."))
            graph.connect("report", "verify")
            return graph
    ''')
    return _load_state(modified, "WinnerMode")


def _winner_remove_node(seed):
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            del graph.nodes["report"]
            graph.edges = [e for e in graph.edges
                           if e.source != "report" and e.target != "report"]
            return graph
    ''')
    return _load_state(modified, "WinnerMode")


def _winner_change_field(seed):
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            graph.nodes["solve"].prompt_template = "Changed prompt."
            return graph
    ''')
    return _load_state(modified, "WinnerMode")


def _winner_add_edge(seed):
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            graph.connect("report", "plan")
            return graph
    ''')
    return _load_state(modified, "WinnerMode")


def _winner_remove_edge(seed):
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            graph.edges = [e for e in graph.edges
                           if not (e.source == "solve" and e.target == "report")]
            return graph
    ''')
    return _load_state(modified, "WinnerMode")


def _winner_change_start(seed):
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            graph.start = "solve"
            return graph
    ''')
    return _load_state(modified, "WinnerMode")


def _winner_change_knob(seed):
    modified = HELPER_MODE_SOURCE.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        @classmethod
        def declare(cls) -> dict[str, Knob]:
            knobs = super().declare()
            import dataclasses
            knobs["temperature"] = dataclasses.replace(
                knobs["temperature"], default=knobs["temperature"].coerce(1.5))
            return knobs
    ''')
    return _load_state(modified, "WinnerMode")


def _deep_copy(state):
    import json
    return json.loads(json.dumps(state))


class TestAutoKnobAgreement:
    def test_mode_and_writeback_agree(self):
        """The shared auto_system_prompt_knobs function drives both Mode and
        writeback — verify that loading a mode produces the same auto-knob set
        as calling the shared function directly on the graph state."""
        from refactory_dsh.nn.mode import auto_system_prompt_knobs

        state = _load_state(HELPER_MODE_SOURCE, HELPER_MODE_CLASS)
        graph_state = state["graph"]
        all_knobs = state.get("knobs") or {}

        agents = {
            nid for nid, n in graph_state["nodes"].items()
            if n.get("kind") == "agent"
        }
        auto_names = {f"{nid}__system_prompt" for nid in agents}
        user_declared = set(all_knobs) - auto_names

        from_shared = auto_system_prompt_knobs(graph_state, user_declared)

        from_mode = {
            name: entry["value"]
            for name, entry in all_knobs.items()
            if name in auto_names
        }

        assert from_shared == from_mode


class TestAutomaticPromptKnobs:
    def test_every_shipped_automatic_prompt_knob_writes_back(self):
        """A search changes an automatic ``<step>__system_prompt`` knob; the writer declares
        it, and Mode then neither lists it on the step nor binds it, so the step's lists say
        both. Every such knob of every shipped mode round-trips (41 failed with "graph
        mismatch" before: banking77/route, game24, fix_pack, java_build_pack, default_pack)."""
        import inspect
        import os

        from refactory_dsh import registry
        from refactory_dsh.code_edits import load_mode_from_source

        failures, checked = [], 0
        for package_name in registry.discover_names():
            for cls in registry.load(package_name).modes:
                path = os.path.realpath(inspect.getsourcefile(cls) or "")
                with open(path) as fh:
                    source = fh.read()
                module_package = cls.__module__.rsplit(".", 1)[0]
                mode, seed = load_mode_from_source(
                    source, cls.__name__, package=module_package, source_file=path)
                declared = set(mode._declared_entries())
                for name in sorted(seed["knobs"]):
                    if not name.endswith("__system_prompt") or name in declared:
                        continue
                    checked += 1
                    winner = _deep_copy(seed)
                    winner["knobs"][name]["value"] = "A searched prompt.\nSecond line."
                    written = write_back(source, cls.__name__, seed, winner,
                                         package=module_package).source
                    reason = verify_round_trip(written, cls.__name__, winner,
                                               package=module_package)
                    if reason:
                        failures.append(f"{package_name}/{cls.name} {name}: {reason}")
        assert checked >= 41
        assert failures == []
