#!/usr/bin/env python3
"""Offline comparison of graph-route and code-route edit results.

No model calls.  Given run directories (journals on disk), for each winner on
each route report:

  - round-trip success (does the written code rebuild the winner's graph?)
  - diff size against the original mode.py (lines changed)
  - in-place vs fallback count
  - for code-route runs: edits refused (E-code-anchor)

Usage::

    python -m refactory.scripts.compare_edit_routes <run_dir> [<run_dir> ...]

Without run directories, runs on the test fixtures in test_writeback.py and
reports what real run directories it would need.
"""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path
from typing import Any


def _journal_entries(run_root: Path) -> list[dict[str, Any]]:
    path = run_root / "journal.jsonl"
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            entries.append(loaded)
    return entries


def _seed_candidate(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in entries:
        if entry.get("event") == "candidate" and isinstance(entry.get("state"), dict):
            return entry
    return None


def _diff_line_count(original: str, modified: str) -> int:
    orig_lines = original.splitlines(keepends=True)
    mod_lines = modified.splitlines(keepends=True)
    diff = list(difflib.unified_diff(orig_lines, mod_lines))
    return sum(1 for line in diff if line.startswith("+") or line.startswith("-")) - 2


def _count_refusals(entries: list[dict[str, Any]]) -> int:
    count = 0
    for entry in entries:
        if entry.get("event") == "attempt" and entry.get("refused"):
            code = entry.get("code", "")
            if "anchor" in str(code).lower():
                count += 1
    return count


def analyze_run(run_root: Path) -> dict[str, Any]:
    """Analyze a single run directory."""
    from refactory_dsh.adopt import _seed_candidate as adopt_seed, best, _journal_entries as adopt_entries
    from refactory_dsh.writeback import diff_states, verify_round_trip, write_back

    entries = adopt_entries(run_root)
    seed = adopt_seed(entries)
    if seed is None:
        return {"error": "no seed candidate found"}

    seed_state = seed["state"]
    seed_source = seed.get("source", "")
    seed_class = seed.get("class_name", "")

    try:
        winner = best(run_root)
    except Exception as exc:
        return {"error": f"cannot find winner: {exc}"}

    winner_state = winner["state"]
    winner_source = winner.get("source", "")

    result: dict[str, Any] = {
        "run": str(run_root),
        "candidate": winner.get("candidate", "?"),
        "has_seed_source": bool(seed_source),
        "has_winner_source": bool(winner_source),
    }

    if seed_source and seed_class:
        try:
            wb = write_back(
                seed_source, seed_class, seed_state, winner_state,
                package=seed.get("package", ""),
            )
            rt_err = verify_round_trip(
                wb.source, seed_class, winner_state,
                package=seed.get("package", ""),
            )
            result["writeback"] = {
                "round_trip": rt_err is None,
                "round_trip_error": rt_err,
                "diff_lines": _diff_line_count(seed_source, wb.source),
                "in_place": sum(1 for c in wb.changes if c.tier == 1),
                "fallback": sum(1 for c in wb.changes if c.tier == 2),
                "changes": [
                    {"description": c.description, "tier": c.tier}
                    for c in wb.changes
                ],
            }
        except Exception as exc:
            result["writeback"] = {"error": str(exc)}

    if winner_source:
        from refactory_dsh.render_mode import render_build, render_declare
        full_render = render_build(winner_state) + "\n\n" + render_declare(winner_state)
        if seed_source:
            result["full_render_diff_lines"] = _diff_line_count(
                seed_source, seed_source + "\n" + full_render)

    result["code_anchor_refusals"] = _count_refusals(entries)

    return result


def analyze_fixture():
    """Run the comparison on the test fixtures (no real journals needed)."""
    import textwrap

    from refactory_dsh.code_edits import load_mode_from_source
    from refactory_dsh.nn.graph import Graph, Node
    from refactory_dsh.nn.knob import Knob
    from refactory_dsh.render_mode import render_build, render_declare
    from refactory_dsh.writeback import diff_states, verify_round_trip, write_back

    source = textwrap.dedent('''\
        from refactory_dsh.nn.mode import Mode
        from refactory_dsh.nn.graph import Graph, Node
        from refactory_dsh.nn.knob import Knob

        STEPS = ["plan", "solve", "report"]

        def _make_node(step_id: str) -> Node:
            """Helper that builds a node."""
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

    _mode, seed_state = load_mode_from_source(source, "HelperMode")

    winner_source = source.rstrip() + textwrap.dedent('''

    class WinnerMode(HelperMode):
        name = "winner"

        def build(self) -> Graph:
            graph = super().build()
            graph.nodes["solve"].prompt_template = "Solve it carefully."
            graph.add(Node("verify", "agent",
                           prompt_template="Check the answer; fix it if wrong."))
            graph.edges = [e for e in graph.edges
                           if not (e.source == "solve" and e.target == "report")]
            graph.connect("solve", "verify")
            graph.connect("verify", "report")
            return graph
    ''')
    _mode, winner_state = load_mode_from_source(winner_source, "WinnerMode")

    wb = write_back(source, "HelperMode", seed_state, winner_state)
    rt_err = verify_round_trip(wb.source, "HelperMode", winner_state)
    diff_lines = _diff_line_count(source, wb.source)

    full_build = render_build(winner_state)
    full_declare = render_declare(winner_state)
    full_rendered = (
        'from refactory_dsh.nn.mode import Mode\n'
        'from refactory_dsh.nn.graph import Graph, Node\n'
        'from refactory_dsh.nn.knob import Knob\n\n\n'
        'class HelperMode(Mode):\n'
        '    name = "helper"\n\n'
        f'{full_declare}\n\n'
        f'{full_build}\n'
    )
    full_diff_lines = _diff_line_count(source, full_rendered)

    print("=" * 72)
    print("Comparison on test fixture (loop+helper-built mode)")
    print("=" * 72)
    print()
    print(f"Seed: HelperMode with {len(seed_state['graph']['nodes'])} nodes")
    print(f"Winner: +1 node (verify), 1 changed prompt, 2 edge changes")
    print()
    print("--- Minimal write-back ---")
    print(f"  Round-trip:    {'PASS' if rt_err is None else f'FAIL: {rt_err}'}")
    print(f"  Lines changed: {diff_lines}")
    print(f"  In-place:      {sum(1 for c in wb.changes if c.tier == 1)}")
    print(f"  Fallback:      {sum(1 for c in wb.changes if c.tier == 2)}")
    print(f"  Preserves loop/helper/comments: "
          f"{'yes' if 'STEPS' in wb.source and 'chain_in_order' in wb.source else 'no'}")
    print()
    print("--- Full re-render (today's graph-route adopt) ---")
    print(f"  Lines changed: {full_diff_lines}")
    print(f"  Preserves loop/helper/comments: no")
    print()
    print("--- Changes applied ---")
    for c in wb.changes:
        print(f"  tier {c.tier}: {c.description}")
    print()
    print("To run on real journals, pass run directories as arguments:")
    print("  python -m refactory.scripts.compare_edit_routes /path/to/run1 /path/to/run2")
    print()


def main() -> None:
    args = sys.argv[1:]
    if not args:
        analyze_fixture()
        return

    results = []
    for path_str in args:
        run_root = Path(path_str)
        if not run_root.is_dir():
            print(f"WARNING: {run_root} is not a directory, skipping")
            continue
        result = analyze_run(run_root)
        results.append(result)

    print("=" * 72)
    print(f"Edit route comparison: {len(results)} run(s)")
    print("=" * 72)
    for r in results:
        print()
        print(f"Run: {r.get('run', '?')}")
        print(f"  Winner: candidate {r.get('candidate', '?')}")
        if "error" in r:
            print(f"  Error: {r['error']}")
            continue
        wb = r.get("writeback", {})
        if "error" in wb:
            print(f"  Write-back error: {wb['error']}")
        elif wb:
            print(f"  Write-back round-trip: {'PASS' if wb['round_trip'] else 'FAIL'}")
            if not wb["round_trip"]:
                print(f"    Error: {wb['round_trip_error']}")
            print(f"  Write-back diff lines: {wb['diff_lines']}")
            print(f"  In-place: {wb['in_place']}, Fallback: {wb['fallback']}")
        full = r.get("full_render_diff_lines")
        if full is not None:
            print(f"  Full render diff lines: {full}")
        print(f"  Code-anchor refusals: {r.get('code_anchor_refusals', 0)}")


if __name__ == "__main__":
    main()
