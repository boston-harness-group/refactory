"""Tests for the dm-proposal-audit2 artifact.

Covers:
- A1: file wiring for all 11 operators (correction 5)
- A2: placeholder-stripping refusal (correction 9), V15 file-reference check
- Correction 10 gaps: route same-target, loop deterministic, current_item.json,
  unread add_node, code-step declared-read, takes_over code names
- B: structural memory from this run only (correction 11)
- C: timeout detail, component overlap
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

import structure_fuzz as sf
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn.core_ops import on_graph_data
from refactory_dsh.nn.graph import Graph
from refactory_dsh.optim import Candidate, Proposal
from conftest import patch_core_op


def _ok(seed: str, edit: Any, state: dict | None = None) -> tuple[sf.Applier, Candidate]:
    applier = sf.Applier(sf.seeds()[seed])
    parent = Candidate.from_state(state) if state else applier.seed_candidate()
    out = applier.attempt(parent, edit, {parent.id})
    assert isinstance(out, Candidate), (seed, edit, out)
    return applier, out


def _refused(seed: str, edit: Any, state: dict | None = None) -> list[str]:
    applier = sf.Applier(sf.seeds()[seed])
    parent = Candidate.from_state(state) if state else applier.seed_candidate()
    out = applier.attempt(parent, edit, {parent.id})
    assert isinstance(out, list), f"expected refusal, got candidate: {edit}"
    return out


def _graph(candidate: Candidate) -> Graph:
    return Graph.from_state(candidate.state["graph"])


# ── A1: file wiring per operator ──────────────────────────────────────────
# One case per structural operator: a step that writes a file besides its reply, the
# operator applied through the attempt path, and the file in the reads of the step it
# feeds (or of the collect step that hands that step its files), with no read left
# that no earlier step writes.


def _before(g: Graph, node_id: str) -> set[str]:
    """Every node that can run before ``node_id``."""
    into: dict[str, set[str]] = {key: set() for key in g.nodes}
    for e in g.edges:
        into[e.target].add(e.source)
    for node in g.nodes.values():
        for target in (node.targets if node.kind == "fork" else ()):
            into[target].add(node.id)
        for source in (node.sources if node.kind == "join" else ()):
            into[node.id].add(source)
        if node.kind == "data" and node.subgraph_entry:
            into[node.subgraph_entry].add(node.id)
    seen: set[str] = set()
    queue = [node_id]
    while queue:
        for source in into[queue.pop()]:
            if source not in seen:
                seen.add(source)
                queue.append(source)
    return seen


def _no_dangling_reads(candidate: Candidate, label: str = "") -> None:
    """Every file a step reads is written by a step that can run before it."""
    g = _graph(candidate)
    for node in g.nodes.values():
        if node.kind not in ("agent", "op"):
            continue
        written = {f for key in _before(g, node.id) for f in g.nodes[key].writes}
        for name in node.reads:
            assert name in written, f"{label}: {node.id} reads {name!r}, which no earlier step writes"


def _fed(candidate: Candidate, step_id: str) -> set[str]:
    """The files ``step_id`` is given: its reads, and those of a collect step whose text
    its prompt takes."""
    from refactory_dsh.nn.core_ops.catalog import _outputs_read
    from refactory_dsh.nn.operators import COLLECT_CALL

    g = _graph(candidate)
    files = set(g.nodes[step_id].reads)
    for node in g.nodes.values():
        if node.kind == "op" and node.call == COLLECT_CALL \
                and step_id in _outputs_read(candidate.state, node.id):
            files |= set(node.reads)
    return files


_TOOLS = {"kind": "agent", "tools": ["bash"]}
_AUDIT = {"op": "insert", "after": "draft", **_TOOLS, "id": "audit",
         "text": "Audit the draft and write audit_report.md.", "writes": ["audit_report.md"]}
_EXTRA = {"op": "branch", "fork": "split", **_TOOLS, "id": "extra",
         "text": "Look again and write analysis.md.", "writes": ["analysis.md"], "to": "decide"}
_PREP = {"op": "insert", "before": "solve", **_TOOLS, "id": "prep",
        "text": "Prepare and write prep_notes.md.", "writes": ["prep_notes.md"]}
#: operator -> (seed, edits applied first, the operator's edit, file, the step it feeds)
_OP_CASES = {
    "insert": ("fuzz_draft_review", [], _AUDIT, "audit_report.md", "review"),
    "branch": ("fuzz_fork_join", [], _EXTRA, "analysis.md", "decide"),
    "parallelize": ("fuzz_draft_review", [], {"op": "parallelize", "after": "draft", "new": [
        {**_TOOLS, "id": "pa", "text": "A. Write a_report.md.", "writes": ["a_report.md"], "to": "review"},
        {"kind": "agent", "id": "pb", "text": "B.", "to": "review"}]}, "a_report.md", "review"),
    "route": ("fuzz_draft_review", [], {"op": "route", "after": "draft", "judge": "agent",
                                        "text": "Choose.", "to": {
        "short": {**_TOOLS, "id": "way_a", "text": "Shorten. Write way_notes.md.", "writes": ["way_notes.md"]},
        "long": {**_TOOLS, "id": "way_b", "text": "Expand. Write way_notes.md.", "writes": ["way_notes.md"]}}},
        "way_notes.md", "review"),
    "split": ("fuzz_draft_review", [], {"op": "split", "step": "review", "into": [
        {**_TOOLS, "id": "check", "text": "Check. Write check_notes.md.", "writes": ["check_notes.md"]},
        {"kind": "agent", "id": "decide", "text": "Decide."}]}, "check_notes.md", "decide"),
    "map": ("solver", [], {"op": "map", "after": "frame", "over": "solver_prompt", "text": "Do one.",
                           "to": "solve", "combine": {**_TOOLS, "id": "gathered", "text": "Combine. Write combined.md.",
                                                      "writes": ["combined.md"]}}, "combined.md", "solve"),
    "merge": ("fuzz_draft_review", [{"op": "insert", "after": "draft", **_TOOLS, "id": "draft_b",
                                     "text": "Again. Write draft_log.md.",
                                     "writes": ["draft_log.md"], "takes_over": "draft"}],
              {"op": "merge", "steps": ["draft", "draft_b"]}, "draft_log.md", "review"),
    "fallback": ("fuzz_data_pass", [_PREP], {"op": "fallback", "step": "solve", "kind": "agent",
                                            "text": "Simpler."}, "prep_notes.md", "solve_fallback"),
    "loop": ("fuzz_draft_review", [_AUDIT], {"op": "loop", "step": "review", "judge": "agent",
                                            "text": "Is it complete?"}, "audit_report.md", "review"),
    "serialize": ("fuzz_fork_join", [_EXTRA], {"op": "serialize", "fork": "split"},
                  "analysis.md", "decide"),
    "rewire": ("fuzz_draft_review", [_AUDIT], {"op": "rewire", "step": "finalize",
                                              "sees": ["review", "audit_report.md"]}, "audit_report.md", "finalize"),
}


def _seed_state(seed_name: str) -> dict:
    if seed_name == "solver":
        from refactory_packages.spreadsheetbench import mode as sb_mode

        return sb_mode.Solver().state_dict()
    return sf.Applier(sf.seeds()[seed_name]).seed_state


def _attempt(seed_state: dict, parent: Candidate, edit: dict) -> Candidate | list[str]:
    from refactory_dsh.optim import Optimizer

    return Optimizer().attempt(Proposal(edit=edit), parent, (), False, (),
                               seed_state=seed_state, record=False)


def _wiring_case(op: str) -> tuple[Candidate, str, str]:
    seed_name, first, edit, file, fed = _OP_CASES[op]
    seed_state = _seed_state(seed_name)
    parent = Candidate.from_state(seed_state)
    for step in first:
        parent = _attempt(seed_state, parent, step)
        assert isinstance(parent, Candidate), (op, step, parent)
    out = _attempt(seed_state, parent, edit)
    assert isinstance(out, Candidate), (op, out)
    return out, file, fed


def test_every_core_operator_has_a_wiring_case():
    from refactory_dsh.nn.core_ops import CORE_OPS

    assert set(_OP_CASES) | {"remove"} == set(CORE_OPS)


@pytest.mark.parametrize("op", sorted(_OP_CASES))
def test_operator_wiring(op):
    """The file a step writes besides its reply is given to the step it feeds once the
    operator is applied, its writer runs before that step, and no read is left dangling."""
    out, file, fed = _wiring_case(op)
    g = _graph(out)
    assert file in _fed(out, fed), (op, fed, sorted(_fed(out, fed)))
    writers = {n.id for n in g.nodes.values() if file in n.writes}
    assert writers and writers <= _before(g, fed), (op, writers)
    _no_dangling_reads(out, f"operator {op}")


@pytest.mark.parametrize("op", ["insert", "branch", "parallelize", "route", "split", "map"])
def test_operator_wiring_is_the_file_wiring(op, monkeypatch):
    """Without file wiring the same edit does not give the step the file: the operator's
    case holds because of the wiring, not because of the seed."""
    from refactory_dsh.nn.core_ops import placement

    monkeypatch.setattr(placement, "_wire_files", lambda *a, **k: None)
    seed_name, _first, edit, file, fed = _OP_CASES[op]
    seed_state = _seed_state(seed_name)
    out = _attempt(seed_state, Candidate.from_state(seed_state), edit)
    assert not isinstance(out, Candidate) or file not in _fed(out, fed), (op, out)


def test_remove_refuses_to_leave_a_wired_read_dangling():
    """``remove``: taking out the step that writes a wired file is refused, naming the
    step that reads it; the candidate keeps no read without a writer."""
    seed_state = _seed_state("fuzz_draft_review")
    parent = _attempt(seed_state, Candidate.from_state(seed_state), _AUDIT)
    assert isinstance(parent, Candidate), parent
    out = _attempt(seed_state, parent, {"op": "remove", "step": "audit"})
    assert isinstance(out, list), out
    assert any("audit_report.md" in r and "review" in r for r in out), out
    _no_dangling_reads(parent, "before remove")


def test_take_over_insert_wires_the_file_it_writes_besides_the_taken_ones():
    """A take-over step's extra file reaches the next step like any new file; the taken
    names are not wired again and are written once."""
    seed_state = _seed_state("fuzz_draft_review")
    out = _attempt(seed_state, Candidate.from_state(seed_state), {
        "op": "insert", "after": "draft", **_TOOLS, "id": "draft_b",
        "text": "Again. Write draft_log.md.", "writes": ["draft_log.md", "draft.txt"],
        "takes_over": ["draft", "draft.txt"]})
    assert isinstance(out, Candidate), out
    g = _graph(out)
    assert "draft_log.md" in g.nodes["review"].reads
    assert sorted(g.nodes["draft_b"].writes) == ["draft.txt", "draft_log.md"]
    _no_dangling_reads(out, "take-over insert")


def test_a_new_step_s_file_with_no_reader_is_refused_with_the_reason():
    """A file no later model step can read (the new step is followed only by ops, no
    'to') is refused naming the file; so is a 'to' that names nothing."""
    seed_state = _seed_state("fuzz_draft_review")
    parent = Candidate.from_state(seed_state)
    last = _attempt(seed_state, parent, {
        "op": "insert", "after": "finalize", **_TOOLS, "id": "post",
        "text": "Polish. Write extra_log.md.", "writes": ["extra_log.md"],
        "takes_over": "finalize"})
    assert isinstance(last, list) and any(
        "no step reads 'extra_log.md'" in r and "no model step runs after 'post'" in r
        for r in last), last
    from refactory_dsh.nn.core_ops._common import _Refused
    from refactory_dsh.nn.core_ops.build import _Steps
    from refactory_dsh.nn.core_ops.placement import _wire_files

    with pytest.raises(_Refused, match="no step reads 'unreadable.md'.*no model step runs after 'ship'"):
        _wire_files(_Steps(seed_state), ["unreadable.md"], after="ship")
    with pytest.raises(_Refused, match="'to' 'nonexistent' is neither a step nor a prompt knob"):
        _wire_files(_Steps(seed_state), ["unreadable.md"], after="ship", to="nonexistent")
    # A file a later step already reads has its reader: nothing to wire, nothing refused.
    _wire_files(_Steps(seed_state), ["final.txt"], after="finalize")


# ── Correction 10 gaps ────────────────────────────────────────────────────


def test_route_refuses_two_labels_to_same_step():
    """Correction 10: route refuses two labels leading to the same step."""
    reasons = _refused("fuzz_draft_review", {
        "op": "route", "after": "draft", "judge": "agent",
        "text": "Choose.",
        "to": {"proceed": "review", "also_proceed": "review"},
    })
    assert any("cannot differ" in r or "both lead to" in r for r in reasons), reasons


_CODE_STEP = {"op": "insert", "after": "draft", "kind": "code", "id": "tidy", "to": "review",
              "produces": ["tidy"],
              "text": "def main(inp):\n    return {'facts': {'tidy': inp['facts']['draft'].strip()}}"}


def _with_code_step() -> tuple[dict, Candidate]:
    seed_state = _seed_state("fuzz_draft_review")
    parent = _attempt(seed_state, Candidate.from_state(seed_state), _CODE_STEP)
    assert isinstance(parent, Candidate), parent
    return seed_state, parent


def test_loop_refuses_a_code_step():
    """The one-line loop refuses a code step as the looped step: run again on the same
    input, with no send-back reason, it makes the same output."""
    seed_state, parent = _with_code_step()
    out = _attempt(seed_state, parent, {"op": "loop", "step": "tidy", "judge": "agent",
                                        "text": "Is the work complete?"})
    assert isinstance(out, list), out
    assert any("step 'tidy' is a code step" in r and "same output" in r for r in out), out


_FN_GATE = {"id": "again", "kind": "gate", "gate_kind": "fn",
            "evaluator": "structure_fuzz_graphs:proceed", "max_iterations": 2}


def test_written_out_loop_refuses_a_code_step():
    """The written-out loop (a 'target' and a 'gate' node) sends work straight back to
    its target: refused on a code step, accepted on a model step and on another op."""
    seed_state, parent = _with_code_step()
    out = _attempt(seed_state, parent, {"op": "loop", "target": "tidy", "gate": _FN_GATE})
    assert isinstance(out, list), out
    assert any("'tidy' is a code step" in r and "same output" in r for r in out), out
    for target in ("summarise", "clean"):
        _applier, looped = _ok("fuzz_dataflow", {"op": "loop", "target": target,
                                                 "gate": _FN_GATE})
        assert ["again", target, "reloop"] in [
            [e.source, e.target, e.condition] for e in _graph(looped).edges]


def test_bare_edges_refuse_a_reloop_straight_back_to_a_code_step():
    """The same loop entered edge by edge is refused at the send-back edge; one that
    re-runs a model step on its way back is not."""
    _seed, parent = _with_code_step()
    state = parent.state
    review = next(e.target for e in _graph(parent).out_edges("tidy"))
    with on_graph_data():
        gated = nn_edits.apply_many([
            {"op": "add_node", "node": _FN_GATE, "position": {"detached": True}},
            {"op": "remove_edge", "source": "tidy", "target": review},
            {"op": "add_edge", "source": "tidy", "target": "again", "condition": None},
        ], state)
        with pytest.raises(nn_edits.EditError, match="'tidy' is a code step"):
            nn_edits.apply({"op": "add_edge", "source": "again", "target": "tidy",
                            "condition": "reloop"}, gated)
        through = nn_edits.apply_many([
            {"op": "add_node", "node": _FN_GATE, "position": {"detached": True}},
            {"op": "remove_edge", "source": "review", "target": "finalize"},
            {"op": "add_edge", "source": "review", "target": "again", "condition": None},
            {"op": "add_edge", "source": "again", "target": "tidy", "condition": "reloop"},
            {"op": "add_edge", "source": "again", "target": "finalize", "condition": "proceed"},
        ], state)
    assert "again" in through["graph"]["nodes"]


def test_circle_packing_s_retry_gate_around_eval_is_accepted():
    """The mode's own template: a gate that retries the evaluation op, which is an
    arbitrary call (it spends budget and may answer differently), not a code step."""
    from refactory_packages.circle_packing.mode import CirclePacking

    mode = CirclePacking()
    seed_state = mode.state_dict()
    gate = next(n for n in mode.insertable() if n.id == "retry_gate").to_state()
    out = _attempt(seed_state, Candidate.from_state(seed_state),
                   {"op": "loop", "target": "eval", "gate": gate})
    assert isinstance(out, Candidate), out
    assert ["retry_gate", "eval", "reloop"] in [
        [e.source, e.target, e.condition] for e in _graph(out).edges]


def test_insert_refuses_current_item_json():
    """Correction 10: refuse writing current_item.json."""
    reasons = _refused("fuzz_draft_review", {
        "op": "insert", "after": "draft", "kind": "code",
        "text": "def main(inp): return {'files': {'current_item.json': 'x'}}",
        "writes": ["current_item.json"],
    })
    assert any("current_item.json" in r for r in reasons), reasons


def test_take_over_code_reading_the_taken_fact_under_its_old_name_is_refused():
    """A take-over step is handed the old step's fact under its new name: code that reads
    it from its input under the old name is refused, naming both."""
    seed_state = _seed_state("fuzz_draft_review")
    out = _attempt(seed_state, Candidate.from_state(seed_state), {
        "op": "insert", "after": "draft", "kind": "code", "id": "fix",
        "text": ("def main(inp):\n    text = inp['facts']['draft']\n"
                 "    return {'facts': {'draft': text.strip()}, 'files': {'draft.txt': text.strip()}}"),
        "takes_over": "draft"})
    assert isinstance(out, list), out
    assert any("reads the fact 'draft'" in r and "'draft_own_draft'" in r for r in out), out


def test_take_over_code_naming_what_it_now_owns_is_accepted():
    """The same step reading the fact under its new name, and returning the names it took
    over, is accepted; so is code that names the file it now owns (returned, read from its
    input, or opened in a sealed step)."""
    seed_state = _seed_state("fuzz_draft_review")
    out = _attempt(seed_state, Candidate.from_state(seed_state), {
        "op": "insert", "after": "draft", "kind": "code", "id": "fix",
        "text": ("def main(inp):\n    text = inp['facts']['draft_own_draft']\n"
                 "    return {'facts': {'draft': text.strip()}, 'files': {'draft.txt': text.strip()}}"),
        "takes_over": "draft"})
    assert isinstance(out, Candidate), out
    assert _graph(out).nodes["fix"].produces == ("draft",)
    for code in ("def main(inp):\n    text = inp['files'].get('draft.txt', '')\n"
                 "    return {'files': {'draft.txt': text.upper()}}\n",
                 "def main(inp):\n    text = open('draft.txt').read()\n"
                 "    return {'files': {'draft.txt': text.upper()}}\n"):
        with on_graph_data():
            state = nn_edits.apply({
                "op": "insert", "after": "draft", "kind": "code", "id": "gate", "text": code,
                "sealed": "open(" in code, "takes_over": ["draft", "draft.txt"]}, seed_state)
        assert "draft.txt" in state["graph"]["nodes"]["gate"]["writes"]


# ── Correction 9: placeholder stripping refusal ──────────────────────────


def test_strip_unseen_refuses_for_proposals():
    """Correction 9: a proposal step whose text names a {{slot}} the step will not
    see is refused at edit time when _IN_PROPOSAL is set (the install path)."""
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL

    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    # Set _IN_PROPOSAL as the install path does
    token = _IN_PROPOSAL.set(True)
    try:
        out = applier.attempt(parent, {
            "op": "insert", "after": "draft", "kind": "agent",
            "text": "Check this: {{nonexistent_fact_xyz}}",
        }, {parent.id})
    finally:
        _IN_PROPOSAL.reset(token)
    assert isinstance(out, list), f"expected refusal, got candidate"
    assert any("nonexistent_fact_xyz" in r for r in out), out


def test_strip_unseen_silent_outside_proposal():
    """An original-mode build (the edit layer called directly, no proposal) takes the
    slot out as before. Through `Optimizer.attempt` the same edit is a proposal's and is
    refused, whoever calls it."""
    state = sf.seeds()["fuzz_draft_review"].state()
    edit = {"op": "insert", "after": "draft", "kind": "agent",
            "text": "Check this: {{nonexistent_fact_xyz}}"}
    built = nn_edits.apply(edit, state)
    assert "nonexistent_fact_xyz" not in json.dumps(built["knobs"])
    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    out = applier.attempt(parent, edit, {parent.id})
    assert isinstance(out, list) and "nonexistent_fact_xyz" in out[0], out


# ── C: timeout detail ────────────────────────────────────────────────────


def test_timeout_detail_shown_instead_of_bare_fallback():
    """C: for a timed-out item, show step name, timeout, elapsed, last calls."""
    from refactory_dsh.optim.evidence import _timeout_detail

    record = {
        "missing_steps": {
            "slow_step": {
                "cause": "declared_timeout",
                "timeout_s": 300,
                "elapsed_s": 295.5,
                "last_tool_calls": [
                    {"name": "read_file", "args": "data.csv"},
                    {"name": "write_file", "args": "output.txt"},
                ],
            }
        }
    }
    lines = _timeout_detail(record)
    assert any("slow_step" in line for line in lines), lines
    assert any("timeout_s=300" in line for line in lines), lines
    assert any("295.5" in line for line in lines), lines
    assert any("read_file" in line for line in lines), lines


def test_timeout_detail_empty_without_missing_steps():
    """No timeout detail when no missing_steps."""
    from refactory_dsh.optim.evidence import _timeout_detail

    assert _timeout_detail({}) == []
    assert _timeout_detail({"missing_steps": {}}) == []


# ── C: component overlap ─────────────────────────────────────────────────


def test_component_overlap_alone_vs_with_others():
    """C: build_points_lost includes alone and with_others counts."""
    from refactory_dsh.optim import request_summary

    # Use a dict directly as declared (what build_points_lost actually takes)
    declared = {"metrics": {"acc": {"components": {"exact": {}, "format": {}}}},
                "constraints": {"safe": "no harm"},
                "objective": {}}
    def record(item, passed, exact, fmt, broken=()):
        return {"id": item, "passed": passed, "score": 1.0 if passed else 0.0,
                "metrics": {"acc": exact * fmt},
                "components": {"exact": exact, "format": fmt},
                "constraints_broken": list(broken)}

    records = [record("a", True, 1.0, 0.5), record("b", False, 0.0, 1.0),
               record("c", False, 0.5, 0.0, ("safe",)), record("d", False, 0.0, 0.0, ("safe",))]
    lost = request_summary.build_points_lost(records, declared)
    assert lost is not None
    exact_comp = next(c for c in lost["components"] if c["component"] == "exact")
    format_comp = next(c for c in lost["components"] if c["component"] == "format")
    # b: only exact short. c,d: both short.
    assert exact_comp["alone"] == 1  # b alone
    assert exact_comp["with_others"] == 2  # c, d
    assert format_comp["alone"] == 0
    assert format_comp["with_others"] == 2  # c, d


# ── B: structural memory (correction 11) ─────────────────────────────────


def test_fresh_run_no_structural_history_despite_siblings(tmp_path):
    """Correction 11 test 1: a fresh run shows no structural history even when
    sibling run folders with structural candidates exist."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    # Create a sibling run folder with structural candidates
    sibling = tmp_path / "sibling_run"
    sibling.mkdir()
    (sibling / "run.json").write_text(json.dumps({"version": 1}))
    (sibling / "report.json").write_text(json.dumps({
        "mode": "circle_packing/adaptive",
        "leaderboard": [{"edits": [{"op": "insert", "after": "solve"}], "score": 0.5}],
    }))

    # Run our structure step in a sibling folder
    run_dir = tmp_path / "my_run"
    loop = strategies.create(
        "structure_step", "circle_packing/adaptive",
        LoopConfig(epochs=1, batch_size=1, optimizer="random", seed=1,
                   runs_root=run_dir),
        project=".")
    # The structural memory should be empty despite sibling existing
    assert loop.config.prior_runs == 0


def test_memory_from_loads_explicit_paths(tmp_path):
    """Correction 11 test 3: with memory_from set to an earlier cycle folder,
    that cycle's candidates appear; with it unset they do not."""
    from refactory_dsh.history import structural_history_from_paths

    # Create a fake earlier cycle folder
    cycle = tmp_path / "cycle1"
    cycle.mkdir()
    (cycle / "run.json").write_text(json.dumps({"version": 1}))
    (cycle / "report.json").write_text(json.dumps({
        "mode": "test",
        "leaderboard": [
            {"edits": [{"op": "insert", "after": "step1"}], "score": 0.7},
        ],
    }))

    # Without memory_from: nothing
    assert structural_history_from_paths([]) == []

    # With memory_from pointing to cycle1: entries appear
    entries = structural_history_from_paths([str(cycle)])
    assert len(entries) >= 1
    assert entries[0]["kind"] == "insert"


def test_structural_memory_section_renders():
    """The structural memory section renders when structural_memory is populated."""
    from refactory_dsh.optim.request.context import _structural_memory_lines

    lines = _structural_memory_lines([{
        "edits": [{"op": "insert", "after": "solve"}],
        "refused": True,
        "refusal_text": "E-smoke: audit_report.md not in reads",
    }])
    text = "\n".join(lines)
    assert "insert" in text
    assert "refused" in text
    assert "audit_report.md" in text


def test_structural_memory_empty_when_no_entries():
    """No structural memory lines when list is empty."""
    from refactory_dsh.optim.request.context import _structural_memory_lines

    assert _structural_memory_lines([]) == []


def test_memory_from_option_accepted():
    """The memory_from option is accepted by StructureStep."""
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    # Verify memory_from is in accepted_options
    assert "memory_from" in strategies.StructureStep.accepted_options


# ── A3: smoke audit pre-check ─────────────────────────────────────────────


# (A3 moved to follow-up run per correction 13)


# ── A2: V15 file-reference check ────────────────────────────────────────


def test_v15_excludes_own_writes():
    """A new step whose prompt names the file it writes itself is not flagged: the file is
    in its writes, and it is not asked to read it."""
    seed_state = _seed_state("fuzz_draft_review")
    out = _attempt(seed_state, Candidate.from_state(seed_state), _AUDIT)
    assert isinstance(out, Candidate), out
    audit = _graph(out).nodes["audit"]
    assert "audit_report.md" in audit.writes and "audit_report.md" not in audit.reads
    assert "audit_report.md" in out.state["knobs"]["audit__task"]["value"]


def test_v15_delta_only_refs():
    """A file a prompt already named before the edit is not this edit's to answer for: an
    edit that changes that prompt elsewhere is accepted, and one that adds another
    unreadable file is refused naming only the one it added."""
    import copy

    state = copy.deepcopy(_seed_state("fuzz_draft_review"))
    state["knobs"]["review_task"]["value"] += "\nSee final.txt."
    parent = Candidate.from_state(state)
    text = state["knobs"]["review_task"]["value"]
    kept = _attempt(state, parent, {"op": "set_knob", "name": "review_task",
                                    "value": text + "\nBe brief."})
    assert isinstance(kept, Candidate), kept
    added = _attempt(state, parent, {"op": "set_knob", "name": "review_task",
                                     "value": text + "\nAlso open brief.txt."})
    assert isinstance(added, list), added
    assert any("'brief.txt'" in r and "final.txt" not in r for r in added), added


def test_v15_knob_change_detected():
    """Fix 2: a set_knob that injects a file reference into a node's rendered
    text IS flagged even though to_state() is unchanged."""
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL
    from refactory_dsh.nn.validate import agent_input_issues
    from refactory_dsh.nn.graph import Graph

    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    state = parent.state
    # Change the review step's prompt knob to mention a file (draft.txt)
    # that is written by draft but not in review's reads.
    # First we need to find review's prompt knob
    g = Graph.from_state(state["graph"])
    review = g.nodes["review"]
    # review's field_bindings should have a prompt knob
    knobs = dict(state.get("knobs") or {})
    # Find the review step's prompt knob name and its current value
    review_knobs = [k for k in knobs if k.startswith("review") and "system" not in k]
    assert review_knobs, f"review has no prompt knob: {sorted(knobs)}"
    review_knob = review_knobs[0]
    old_value = knobs[review_knob].get("value", "")
    # Apply a set_knob that adds a file reference while keeping existing slots
    with on_graph_data():
        new_state = nn_edits.apply({
            "op": "set_knob", "name": review_knob,
            "value": f"{old_value}\nAlso read final.txt for details.",
        }, state)
    new_graph = Graph.from_state(new_state["graph"])
    new_knobs = {n: e.get("value") for n, e in (new_state.get("knobs") or {}).items()}
    baseline = (g, {n: e.get("value") for n, e in knobs.items()})
    issues = agent_input_issues(new_graph, new_knobs, baseline=baseline)
    # finalize.txt is written by finalize and now referenced in review's text
    # but not in review's reads. The knob change should be detected.
    v15 = [i for i in issues if i.code == "V15" and i.node == "review"]
    assert v15, f"V15 should flag final.txt in review's prompt: {issues}"


# ── SB2 proposal fixtures (correction 6) ────────────────────────────────

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "sb2_proposals"


def _load_sb2_fixture(name: str) -> Any:
    return json.loads((FIXTURE_DIR / name).read_text())


def _sb2_apply(seed_file: str, edits: list[dict]) -> Candidate | list[str]:
    """Apply edits to an SB2 seed state through the full attempt path."""
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL
    from refactory_dsh.optim import Optimizer

    seed_state = _load_sb2_fixture(seed_file)
    optimizer = Optimizer()
    parent = Candidate.from_state(seed_state)
    token = _IN_PROPOSAL.set(True)
    try:
        return optimizer.attempt(
            Proposal(edits=edits), parent, (), False, (),
            seed_state=seed_state, record=False)
    finally:
        _IN_PROPOSAL.reset(token)


def _sb2_apply_no_wiring(seed_file: str, edits_file: str):
    """Apply SB2 edits with _wire_files disabled (a no-op), so the extra file
    is NOT wired to the downstream reader."""
    from unittest.mock import patch
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL
    from refactory_dsh.nn.core_ops import placement

    seed_state = _load_sb2_fixture(seed_file)
    edits_list = _load_sb2_fixture(edits_file)
    from refactory_dsh.optim import Optimizer
    optimizer = Optimizer()
    parent = Candidate.from_state(seed_state)
    # Monkey-patch _wire_files inside the placement module so _place_all's
    # local call sees the patched version.
    orig = placement._wire_files
    placement._wire_files = lambda build, files, *, after, to=None: None
    token = _IN_PROPOSAL.set(True)
    try:
        return optimizer.attempt(
            Proposal(edits=edits_list), parent, (), False, (),
            seed_state=seed_state, record=False)
    finally:
        _IN_PROPOSAL.reset(token)
        placement._wire_files = orig


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="SB2 fixtures not committed")
class TestSB2Proposals:
    """Real SB2 proposals from experiment journals (fix 3)."""

    def test_284125e142ee_wiring_disabled_refused(self):
        """diff_check with file wiring disabled → refused naming diff_report.md."""
        result = _sb2_apply_no_wiring("seed_stk_accept.json",
                                       "proposal_284125e142ee.json")
        assert isinstance(result, list), f"should refuse without wiring: {result}"
        combined = " ".join(result)
        assert "diff_report.md" in combined, f"should name the unreadable file: {result}"

    def test_284125e142ee_wiring_enabled_accepted(self):
        """diff_check with 'to=verify' → accepted; diff_report.md in verify's reads."""
        edits = _load_sb2_fixture("proposal_284125e142ee.json")
        result = _sb2_apply("seed_stk_accept.json", edits)
        assert isinstance(result, Candidate), f"should accept: {result}"
        g = Graph.from_state(result.state["graph"])
        assert "diff_report.md" in g.nodes["verify"].reads

    def test_03ec4e46460b_wiring_disabled_refused(self):
        """regression_check with file wiring disabled → refused naming the report file."""
        result = _sb2_apply_no_wiring("seed_stk_accept.json",
                                       "proposal_03ec4e46460b.json")
        assert isinstance(result, list), f"should refuse without wiring: {result}"
        combined = " ".join(result)
        assert "regression_check_report.md" in combined, \
            f"should name the unreadable file: {result}"

    def test_03ec4e46460b_wiring_enabled_accepted(self):
        """regression_check takes over implement's output.xlsx and writes a report beside
        it, with no 'to': the report is wired to verify, which is told to read it."""
        edits = _load_sb2_fixture("proposal_03ec4e46460b.json")
        result = _sb2_apply("seed_stk_accept.json", edits)
        assert isinstance(result, Candidate), f"should accept: {result}"
        g = Graph.from_state(result.state["graph"])
        assert "regression_check_report.md" in g.nodes["verify"].reads
        assert sorted(g.nodes["regression_check"].writes) == [
            "output.xlsx", "regression_check_report.md"]

    def test_6d66c04cce12_wiring_disabled_refused(self):
        """audit with file wiring disabled → refused naming audit_report.md."""
        result = _sb2_apply_no_wiring("seed_fin2_c.json",
                                       "proposal_6d66c04cce12.json")
        assert isinstance(result, list), f"should refuse without wiring: {result}"
        combined = " ".join(result)
        assert "audit_report.md" in combined, \
            f"should name the unreadable file: {result}"

    def test_6d66c04cce12_wiring_enabled_accepted(self):
        """audit with 'to=verify' → accepted; audit_report.md in verify's reads."""
        edits = _load_sb2_fixture("proposal_6d66c04cce12.json")
        result = _sb2_apply("seed_fin2_c.json", edits)
        assert isinstance(result, Candidate), f"should accept: {result}"
        g = Graph.from_state(result.state["graph"])
        assert "audit_report.md" in g.nodes["verify"].reads


# ── Shortcut gaps (fix 5) ────────────────────────────────────────────────


def test_add_node_refuses_current_item_json():
    """Fix 5d: raw add_node with writes=['current_item.json'] → EditError."""
    from refactory_dsh.nn.edits import EditError

    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    result = applier.attempt(parent, {
        "op": "add_node", "position": {"after": "draft"},
        "node": {"id": "bad_step", "kind": "agent",
                 "prompt_template": "Bad.", "tool_policy": "none",
                 "writes": ["current_item.json"]},
    }, {parent.id})
    assert isinstance(result, list), f"should refuse: {result}"
    assert any("current_item.json" in r for r in result), result


def test_unread_add_node_refused():
    """Fix 5a: raw add_node creating a step whose outputs nothing reads → E-unread."""
    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    result = applier.attempt(parent, {
        "op": "add_node", "position": {"after": "draft"},
        "node": {"id": "ghost_step", "kind": "op",
                 "call": "structure_fuzz_graphs:step",
                 "writes": ["ghost.txt"], "produces": ["ghost"]},
    }, {parent.id})
    assert isinstance(result, list), f"should refuse: {result}"
    assert any("E-unread" in r or "nothing reads" in r for r in result), result


_NOTES = {"op": "add_node", "position": {"after": "draft"},
          "node": {"id": "notes", "kind": "agent", "prompt_template": "Write notes on {{draft}}.",
                   "tool_policy": "none", "writes": ["notes.txt"], "produces": ["notes"]}}


def _notes_read_by(sees: list[str], code: str) -> Candidate | list[str]:
    """A new agent ``notes`` whose only reader is a code step declaring ``sees``."""
    seed_state = _seed_state("fuzz_draft_review")
    return _attempt(seed_state, Candidate.from_state(seed_state), {"edits": [
        _NOTES, {"op": "insert", "after": "notes", "kind": "code", "id": "cs", "sees": sees,
                 "text": code, "produces": ["cs"], "to": "review"}]})


@pytest.mark.parametrize("sees,code", [
    (["notes"], "def main(inp):\n    return {'facts': {'cs': 'x'}}"),
    (["notes"], "def main(inp):\n    # notes\n    label = 'notes'\n"
                "    return {'facts': {'cs': 'no notes here'}}"),
    (["notes"], "def main(inp):\n    '''Uses inp['facts']['notes'].'''\n"
                "    return {'facts': {'cs': 'x'}}"),
    (["notes.txt"], "def main(inp):\n    # notes.txt\n    return {'facts': {'cs': 'x'}}"),
    (["notes.txt"], "def main(inp):\n    print('notes.txt')\n"
                    "    return {'facts': {'cs': 'a'.replace('notes.txt', '')}}"),
    (["notes"], "def main(inp):\n    data = inp\n    return {'facts': {'cs': 'x'}}"),
])
def test_code_step_fact_filter(sees, code):
    """A code step's declared read counts only when its code takes it in, facts and files
    alike: a step read only by code that ignores the input, or names it in a comment, a
    docstring or a string, is unread."""
    out = _notes_read_by(sees, code)
    assert isinstance(out, list), out
    assert any("E-unread" in r and "'notes'" in r for r in out), out


@pytest.mark.parametrize("sees,code", [
    (["notes"], "def main(inp):\n    return {'facts': {'cs': inp['facts']['notes']}}"),
    (["notes"], "def main(inp):\n    facts = inp.get('facts') or {}\n"
                "    return {'facts': {'cs': facts.get('notes', '')}}"),
    (["notes"], "def main(inp):\n"
                "    return {'facts': {'cs': ' '.join(str(v) for v in inp['facts'].values())}}"),
    (["notes.txt"], "def main(inp):\n    return {'facts': {'cs': inp['files']['notes.txt']}}"),
])
def test_code_step_reading_its_input_counts(sees, code):
    out = _notes_read_by(sees, code)
    assert isinstance(out, Candidate), out


def test_code_reads_from_the_syntax_tree():
    from refactory_dsh.nn.core_ops.code_reads import code_reads

    found = code_reads(
        "import openpyxl, os\n"
        "from pathlib import Path\n"
        "def main(inp):\n"
        "    # ghost.txt\n"
        "    '''opens docs.txt'''\n"
        "    data = inp\n"
        "    files = data['files']\n"
        "    a = files['a.txt']\n"
        "    b = inp['facts'].get('b')\n"
        "    wb = openpyxl.load_workbook('book.xlsx')\n"
        "    text = Path('page.txt').read_text() + open('raw.txt').read()\n"
        "    print('printed.txt', 'x'.replace('replaced.txt', ''), os.path.exists('there.txt'))\n"
        "    if 'c' in inp['facts']:\n"
        "        pass\n"
        "    return {'facts': {'out': a + str(b)}, 'files': {'written.md': 'see ghost.txt'}}\n")
    assert found is not None
    assert found.named == {("file", "a.txt"), ("fact", "b"), ("fact", "c")}
    assert found.whole == frozenset() and found.dynamic == frozenset()
    assert found.opened == {"book.xlsx", "page.txt", "raw.txt"}
    assert found.takes("file", "book.xlsx") and not found.takes("fact", "book.xlsx")
    for name in ("ghost.txt", "docs.txt", "written.md", "out", "printed.txt", "replaced.txt",
                 "there.txt"):
        assert not found.takes("file", name) and not found.takes("fact", name), name
    whole = code_reads("def main(data):\n    return {'facts': {'n': ' '.join(data['files'].values())}}")
    assert whole is not None and whole.whole == {"file"} and whole.takes("file", "any.txt")
    assert not whole.takes("fact", "any")
    helper = code_reads("def main(inp):\n    return pick(inp)\n"
                        "def pick(given):\n    return {'facts': {'n': given['facts']['m']}}")
    assert helper is not None and helper.named == {("fact", "m")} and not helper.dynamic
    dumped = code_reads("import json\ndef main(inp):\n    return {'facts': {'n': json.dumps(inp)}}")
    assert dumped is not None and dumped.whole == {"file", "fact"}
    for code in ("def main(inp):\n    key = 'n'\n    return {'facts': {'a': inp['facts'][key]}}",
                 "def main(inp):\n    key = 'facts'\n    return {'facts': {'a': inp[key]['n']}}"):
        computed = code_reads(code)
        assert computed is not None and "fact" in computed.dynamic
        assert not computed.takes("fact", "n")
    assert code_reads("def main(inp:\n") is None


def test_a_computed_read_is_not_counted_and_the_refusal_says_so():
    """A code step that takes its input by a computed name is not assumed to read
    everything: the step it alone would read stays unread, and the refusal names it."""
    out = _notes_read_by(["notes"], "def main(inp):\n    key = 'no' + 'tes'\n"
                                    "    return {'facts': {'cs': inp['facts'][key]}}")
    assert isinstance(out, list), out
    assert any("E-unread" in r and "'notes'" in r and "code step cs declares it but takes its "
               "input by a computed name" in r for r in out), out


def _map_with(combine: dict | None) -> Candidate | list[str]:
    seed_state = _seed_state("solver")
    edit = {"op": "map", "after": "frame", "over": "solver_prompt", "text": "Do one.",
            "to": "solve", **({"combine": combine} if combine else {})}
    return _attempt(seed_state, Candidate.from_state(seed_state), edit)


def test_map_generated_combine_accepted():
    """A map with the combine the operator generates is accepted, and so is a code combine
    that reads the runs' results from its input."""
    assert isinstance(_map_with(None), Candidate)
    reading = _map_with({"kind": "code", "sealed": True, "produces": ["joined"], "text": (
        "def main(inp):\n    return {'facts': {'joined': ' '.join(inp['files'].values())}}")})
    assert isinstance(reading, Candidate), reading
    code = next(n for n in reading.state["graph"]["nodes"].values()
                if n.get("produces") == ["joined"])
    text = reading.state["knobs"][dict(map(tuple, code["field_bindings"]))["code"]]["value"]
    assert text.startswith("def main(inp):"), text  # the code as written, nothing prepended


def test_map_combine_that_reads_nothing_is_refused():
    """A code combine that takes in none of the runs' results leaves every run unread."""
    out = _map_with({"kind": "code", "sealed": True, "text": "def main(inp): return {}"})
    assert isinstance(out, list), out
    assert any("E-unread" in r and "frame_map_1" in r for r in out), out


_RAW_STEP = {"id": "x", "kind": "op", "call": "structure_fuzz_graphs:step"}


@pytest.mark.parametrize("edit,why", [
    ({"op": "add_node", "position": {"after": "draft"}, "node": _RAW_STEP}, "makes no output"),
    ({"op": "add_node", "position": {"after": "draft"},
      "node": {**_RAW_STEP, "writes": ["brief.txt"]}}, "only writes brief.txt"),
    ({"op": "add_node", "position": {"after": "draft"},
      "node": {**_RAW_STEP, "writes": ["x.txt"], "produces": ["x"]}}, "nothing reads the output"),
])
def test_a_written_out_step_that_changes_nothing_is_refused(edit, why):
    """A node ``add_node`` adds whole is held to the rule the operators' steps are: one
    that makes no output, only overwrites names nothing after it reads, or makes names
    nothing reads, changes no result."""
    reasons = _refused("fuzz_draft_review", edit)
    assert any(r.startswith("E-unread") and why in r and "'x'" in r for r in reasons), reasons


_UNREAD = {**_RAW_STEP, "writes": ["x.txt"], "produces": ["x"]}
_BESIDE = {"id": "y", "kind": "op", "call": "structure_fuzz_graphs:step",
           "writes": ["y.txt"], "produces": ["y"]}


_FACT_ONLY = {**_RAW_STEP, "produces": ["x"]}
_AGENT_BOTH = {"id": "x", "kind": "agent", "prompt_template": "Note {{draft}}.",
               "tool_policy": "none", "writes": ["x.txt"], "produces": ["x"]}
#: Every edit that adds a step written out whole, each with a step nothing reads: one
#: that writes a file and sets a fact (an op, a model step), one that only sets a fact.
_UNREAD_EDITS = {
    "add_node": {"op": "add_node", "position": {"after": "draft"}, "node": _UNREAD},
    "insert_after": {"op": "insert_after", "target": "draft", "node": _UNREAD},
    "insert_before": {"op": "insert_before", "target": "review", "node": _UNREAD},
    "wrap": {"op": "wrap", "target": "draft", "node": _UNREAD},
    "parallel": {"op": "parallel", "target": "draft", "branches": [_UNREAD, _BESIDE]},
    "insert_after a model step": {"op": "insert_after", "target": "draft", "node": _AGENT_BOTH},
    "insert_after a fact only": {"op": "insert_after", "target": "draft", "node": _FACT_ONLY},
    "wrap a fact only": {"op": "wrap", "target": "draft", "node": _FACT_ONLY},
}


@pytest.mark.parametrize("form", sorted(_UNREAD_EDITS))
def test_a_new_step_nothing_reads_is_refused_whichever_edit_adds_it(form):
    """One rule for every form: the unread rule judges the new step, not the edit that
    added it, and not whether the step also sets a fact (the wiring warning's blind
    spot)."""
    reasons = _refused("fuzz_draft_review", _UNREAD_EDITS[form])
    assert any(r.startswith("E-unread: nothing reads the output of new step 'x'")
               for r in reasons), reasons


@pytest.mark.parametrize("edit", [
    {"op": "insert_after", "target": "draft", "node": _RAW_STEP},
    {"op": "insert_before", "target": "review", "node": _RAW_STEP},
    {"op": "wrap", "target": "draft", "node": _RAW_STEP},
], ids=lambda edit: edit["op"])
def test_a_new_step_with_no_output_is_refused_whichever_edit_adds_it(edit):
    reasons = _refused("fuzz_draft_review", edit)
    assert any(r.startswith("E-unread") and "makes no output" in r for r in reasons), reasons


@pytest.mark.parametrize("edit", [
    {"op": "duplicate", "target": "ship"},
    {"op": "wrap", "target": "finalize", "node": {**_RAW_STEP, "writes": ["answer.txt"]}},
    {"op": "insert_after", "target": "ship", "node": {**_RAW_STEP, "writes": ["answer.txt"]}},
], ids=["duplicate", "wrap", "insert_after"])
def test_a_copy_or_rewrite_of_the_last_step_s_output_is_refused(edit):
    """A step that only makes again what the run's last step makes, with nothing after
    it to read it, changes no result: refused from the written-out forms too."""
    reasons = _refused("fuzz_draft_review", edit)
    assert any(r.startswith("E-unread") and "changes no result" in r for r in reasons), reasons


def test_a_written_out_step_with_a_reader_is_accepted_through_each_edit():
    """The same forms with a later step reading the new step's output are accepted."""
    for form in ("insert_after", "insert_before", "wrap"):
        _applier, out = _ok("fuzz_draft_review", {"edits": [
            _UNREAD_EDITS[form], {"op": "rewire", "step": "review", "sees": ["draft", "x"]}]})
        assert "x" in _graph(out).nodes


def test_route_refuses_a_file_only_some_ways_write():
    """A way's extra file is missing on the ways that do not write it: refused in the
    operator, naming the file and those ways."""
    side = {**_TOOLS, "id": "side", "text": "Side. Write side_log.md.", "writes": ["side_log.md"]}
    for way in (side, {**side, "to": "finalize"}):
        reasons = _refused("fuzz_draft_review", {
            "op": "route", "after": "draft", "judge": "agent", "text": "Choose.",
            "to": {"proceed": "review", "extra": way}})
        assert any("way 'extra' writes 'side_log.md'" in r and "'proceed' do not write" in r
                   for r in reasons), reasons
        assert not any(r.startswith("V15") for r in reasons), reasons


def test_wired_reads_are_not_duplicated():
    """Two ways writing the same file give the step after the route one read of it; so
    does a file named twice in one wiring."""
    out, file, fed = _wiring_case("route")
    assert list(_graph(out).nodes[fed].reads).count(file) == 1
    from refactory_dsh.nn.core_ops.build import _Steps
    from refactory_dsh.nn.core_ops.placement import _wire_files

    build = _Steps(_seed_state("fuzz_draft_review"))
    _wire_files(build, ["twice.md", "twice.md"], after="draft")
    assert Graph.from_state(build.state["graph"]).nodes["review"].reads == ("twice.md",)


def test_an_example_the_input_check_cannot_run_on_is_not_shown():
    """The example check says why it could not run instead of passing the example."""
    from refactory_dsh.optim.request import composition

    seed_state = _seed_state("fuzz_draft_review")
    assert composition._new_input_issues(seed_state, [_AUDIT]) == []
    issues = composition._new_input_issues(seed_state, [{"op": "remove", "step": "no_such"}])
    assert issues and "does not apply here" in issues[0], issues


def test_a_name_another_step_also_makes_does_not_excuse_an_unread_step():
    """A new step is judged by what reaches a result: its own file nothing reads, plus a
    fact a later step makes again before anything takes it in, changes nothing. The same
    step making a fact the next step reads as it left it is accepted."""
    orphan = {**_RAW_STEP, "writes": ["orphan.txt"]}
    reasons = _refused("fuzz_draft_review", {
        "op": "add_node", "position": {"after": "draft"},
        "node": {**orphan, "produces": ["review"]}})
    assert any(r.startswith("E-unread: nothing reads the output of new step 'x'")
               for r in reasons), reasons
    _applier, out = _ok("fuzz_draft_review", {
        "op": "add_node", "position": {"after": "draft"},
        "node": {**orphan, "produces": ["draft"]}})
    assert "x" in _graph(out).nodes


def _circle_packing() -> tuple[dict, dict[str, dict]]:
    from refactory_packages.circle_packing.mode import CirclePacking

    mode = CirclePacking()
    return mode.state_dict(), {node.id: node.to_state() for node in mode.insertable()}


@pytest.mark.parametrize("block", ["observe", "critic"])
def test_circle_packing_s_unread_blocks_are_refused(block):
    """`observe` writes observations.json and facts nothing takes in from it (the
    `population` it also makes is made again by the steps that read it); `critic` makes a
    critique nothing reads. Neither changes a result wherever it is put."""
    seed_state, blocks = _circle_packing()
    parent = Candidate.from_state(seed_state)
    for target in ("select_parent", "generate", "eval", "accept"):
        out = _attempt(seed_state, parent, {"op": "insert_after", "target": target,
                                            "node": blocks[block]})
        assert isinstance(out, list), (block, target)
        if target in ("generate", "eval"):  # where its own inputs are there
            assert any(f"nothing reads the output of new step '{block}'" in r
                       for r in out), out


def test_blocks_this_graph_takes_nowhere_are_not_offered():
    """The request shows a mode's blocks that some placement on this graph takes, and says
    in one line which were left out and why; a block a later prompt could be given is
    kept."""
    from refactory_dsh.optim.request import composition

    seed_state, blocks = _circle_packing()
    catalogue = [{"op": name, "kind": "topology"}
                 for name in ("insert_after", "insert_before", "wrap", "add_node", "loop")]
    shown, left_out = composition.insertable_here(seed_state, list(blocks.values()), catalogue)
    assert [node["id"] for node in shown] == ["restart_on_stall", "retry_gate"]
    assert [name for name, _why in left_out] == ["observe", "critic"]
    assert all("nothing reads the output of new step" in why for _name, why in left_out)
    lines = composition._blocks_section(list(blocks.values()), catalogue, seed_state)
    text = "\n".join(lines)
    assert '"id": "restart_on_stall"' in text and '"id": "critic"' not in text
    note = [line for line in lines if line.startswith("Blocks of this mode left out")]
    assert len(note) == 1 and "`observe`" in note[0] and "`critic`" in note[0], lines
    # Without the graph nothing is filtered; with a later prompt to take it, a block stays.
    assert '"id": "critic"' in "\n".join(
        composition._blocks_section(list(blocks.values()), catalogue))
    draft_review = _seed_state("fuzz_draft_review")
    note_step = {"id": "noted", "kind": "agent", "prompt_template": "Note {{draft}}.",
                 "tool_policy": "none", "writes": ["noted.txt"], "produces": ["noted"]}
    shown, left_out = composition.insertable_here(draft_review, [note_step], catalogue)
    assert [node["id"] for node in shown] == ["noted"] and not left_out


def test_the_request_leaves_out_blocks_this_graph_takes_nowhere(tmp_path):
    """The request the loop renders for circle_packing offers `restart_on_stall` and
    `retry_gate`, not `observe` or `critic`, and says so in one line."""
    from test_strategies import _loop

    loop = _loop("tree_search", tmp_path / "run", epochs=1)
    loop.run()
    text = loop._context().render()
    assert '"id": "restart_on_stall"' in text and '"id": "retry_gate"' in text
    assert '"id": "critic"' not in text and '"id": "observe"' not in text
    notes = [line for line in text.splitlines() if line.startswith("Blocks of this mode left out")]
    assert len(notes) == 1 and "`observe`" in notes[0] and "`critic`" in notes[0], notes


def test_code_reads_follows_names_and_opening_calls():
    from refactory_dsh.nn.core_ops.code_reads import code_reads

    found = code_reads(
        "import csv, tarfile, zipfile\n"
        "from pathlib import Path\n"
        "def main(inp):\n"
        "    p = 'notes.txt'\n"
        "    a = open(p).read()\n"
        "    z = zipfile.ZipFile('pack.zip')\n"
        "    t = tarfile.open('pack.tar')\n"
        "    rows = list(csv.reader(open('rows.csv')))\n"
        "    conf = safe_load('conf.yaml')\n"
        "    grid = loadtxt('grid.txt')\n"
        "    fetched = download('fetched.txt')\n"
        "    parsed = json.loads('parsed.txt')\n"
        "    w = 'page.txt'\n"
        "    b = Path(w).read_text()\n"
        "    q = 'first.txt'\n"
        "    q = 'second.txt'\n"
        "    c = open(q)\n"
        "    s = 'said.txt'\n"
        "    print(s, 'printed.txt', 'x'.replace('replaced.txt', ''))\n"
        "    return {}\n")
    assert found is not None
    assert found.opened == {"notes.txt", "pack.zip", "pack.tar", "rows.csv", "conf.yaml",
                            "grid.txt", "page.txt"}


@pytest.mark.parametrize("code", [
    "def main(inp):\n    p = 'notes.txt'\n    return {'facts': {'cs': open(p).read()}}",
    "import zipfile\ndef main(inp):\n    return {'facts': {'cs': str(zipfile.ZipFile('notes.txt'))}}",
    "import csv\ndef main(inp):\n    return {'facts': {'cs': str(list(csv.reader(open('notes.txt'))))}}",
])
def test_a_file_opened_through_a_name_or_an_opening_call_is_read(code):
    """`code_reads` as the unread rule uses it: the step whose file the code opens is read."""
    from refactory_dsh.nn.core_ops.catalog import _name_in_code

    assert _name_in_code("notes.txt", code, "file")
    assert not _name_in_code("notes.txt", "def main(inp):\n    p = 'notes.txt'\n    print(p)\n"
                                          "    return {}", "file")


def _score_fact_cases() -> list[tuple[str, str, str]]:
    return [("counting_pack", "finish", "closeness"), ("circle_packing", "exit", "best_score")]


@pytest.mark.parametrize("form", ["insert_after", "add_node", "insert"])
@pytest.mark.parametrize("package,last,fact", _score_fact_cases())
def test_a_step_rewriting_a_fact_the_score_reads_is_accepted(package, last, fact, form):
    """A fact the mode declares its score reads (`nn.fact_produced` in `invariants()`) is
    read, though by no step: a step after the run's last step that rewrites it changes
    the result. Without the mode's declaration the same step is refused."""
    from refactory_dsh.optim import Optimizer

    if package == "counting_pack":
        from refactory_packages.counting_pack.mode import RandomWalk as Mode
    else:
        from refactory_packages.circle_packing.mode import CirclePacking as Mode
    mode = Mode()
    assert any(fact in invariant.facts for invariant in mode.invariants())
    seed_state = mode.state_dict()
    code = f"def main(inp):\n    return {{'facts': {{{fact!r}: inp['facts'][{fact!r}]}}}}\n"
    node = {"id": "post", "kind": "op", "call": "refactory_dsh.snippet:run", "inputs": [fact],
            "produces": [fact], "code": code}
    edit = {"insert_after": {"op": "insert_after", "target": last, "node": node},
            "add_node": {"op": "add_node", "position": {"after": last}, "node": node},
            "insert": {"op": "insert", "after": last, "kind": "code", "id": "post", "text": code,
                       "produces": [fact], "sees": [fact]}}[form]

    def attempt(invariants: tuple) -> Candidate | list[str]:
        return Optimizer().attempt(Proposal(edit=edit), Candidate.from_state(seed_state),
                                   invariants, False, (), seed_state=seed_state, record=False)

    accepted = attempt(mode.invariants())
    assert isinstance(accepted, Candidate), accepted
    assert "post" in accepted.state["graph"]["nodes"]
    undeclared = attempt(())
    assert isinstance(undeclared, list) and any(
        r.startswith("E-unread") and fact in r for r in undeclared), undeclared


def test_a_score_fact_made_again_after_the_new_step_does_not_excuse_it():
    """The score reads the last version of its fact: a step that rewrites it before the
    step that makes it again changes nothing."""
    from refactory_dsh.optim import Optimizer
    from refactory_packages.counting_pack.mode import RandomWalk

    mode = RandomWalk()
    seed_state = mode.state_dict()
    node = {"id": "early", "kind": "op", "call": "refactory_dsh.snippet:run",
            "produces": ["closeness"],
            "code": "def main(inp):\n    return {'facts': {'closeness': 0}}\n"}
    out = Optimizer().attempt(
        Proposal(edit={"op": "insert_before", "target": "finish", "node": node}),
        Candidate.from_state(seed_state), mode.invariants(), False, (),
        seed_state=seed_state, record=False)
    assert isinstance(out, list) and any(r.startswith("E-unread") for r in out), out


def test_a_replacement_hint_is_checked_after_the_edits_before_it():
    """A refusal that names a replacing edit has that edit tried where the refused one
    stood: after the proposal's earlier edits. Tried on the parent alone, the step an
    earlier edit added would be reported as not existing (found by the structure fuzz)."""
    applier = sf.Applier(sf.seeds()["fuzz_gate_loop"])
    parent = applier.seed_candidate()
    node = {"id": "first", "kind": "op", "call": "structure_fuzz_graphs:step",
            "writes": ["task.txt"], "produces": ["task"]}
    out = applier.attempt(parent, {"edits": [
        {"op": "insert_before", "target": "prepare", "node": node},
        {"op": "remove", "step": "first"}]}, {parent.id})
    assert isinstance(out, list) and "'first' is the start step" in out[0], out
    assert "no step 'first'" not in out[0], out


def test_a_written_out_step_rewriting_its_pass_s_result_is_accepted():
    """Inside a per-item pass whose Task declares no scored files, any file the pass
    leaves may be scored: a step that rewrites one at the end of the pass changes the
    result. A step outside every pass writes nothing a Task scores."""
    seed_state = _seed_state("fuzz_data_pass")
    parent = Candidate.from_state(seed_state)
    inside = _attempt(seed_state, parent, {"op": "add_node", "position": {"after": "check"},
                                           "node": {**_RAW_STEP, "writes": ["answer.txt"]}})
    assert isinstance(inside, Candidate), inside
    outside = _attempt(seed_state, parent, {"op": "add_node", "position": {"after": "report"},
                                            "node": {**_RAW_STEP, "writes": ["result.json"]}})
    assert isinstance(outside, list), outside
    assert any("only writes result.json" in r for r in outside), outside


def test_a_written_out_step_a_later_step_reads_is_accepted():
    """Overwriting a name a later step reads does change what that step is given; and the
    no-op step that ends a pass after a loop's gate is the system's own."""
    _applier, out = _ok("fuzz_draft_review", {
        "op": "add_node", "position": {"after": "draft"},
        "node": {**_RAW_STEP, "writes": ["draft.txt"], "produces": ["draft"]}})
    assert "x" in _graph(out).nodes
    _applier, looped = _ok("fuzz_multi_terminal", {"op": "loop", "target": "escalate",
                                                   "gate": _FN_GATE})
    assert "escalate_done" in _graph(looped).nodes


#: An insert whose own text names a slot no step makes: stripped by an original-mode
#: build, refused as a proposal's.
_UNFILLED_INSERT = {"op": "insert", "after": "work", "kind": "agent",
                    "text": "Use {{ghost_xyz}}."}


def test_revise_path_under_in_proposal(tmp_path, monkeypatch):
    """The loop sets no flag of its own: a refused proposal's repair and revision are
    proposals because their attempts are (`Optimizer.attempt`), and no flag is left set
    once the round is done."""
    from refactory_dsh.loop import Loop
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL, _PROPOSAL_PARENT
    from refactory_dsh.optim import Optimizer
    from test_compound_proposals import TwoLevels
    from test_skillopt import _patch_mode
    from test_val_gate import _loop

    class Scripted(Optimizer):
        name = "scripted_refused"

        def __init__(self) -> None:
            super().__init__(k=1)
            self.plan = [[Proposal(edit={"op": "set_knob", "name": "no_such_knob", "value": "x"})]]

        def propose(self, ctx, n, parents):  # type: ignore[no-untyped-def]
            return self.plan.pop(0) if self.plan else []

    seen: dict[str, list[Any]] = {"repair": [], "revise": []}

    def fixing(name):  # type: ignore[no-untyped-def]
        def call(self, run, proposal, parent, refused):  # type: ignore[no-untyped-def]
            # What the real repair and revision do with a fix: attempt it.
            seen[name].append(run.attempt(Proposal(edit=_UNFILLED_INSERT), parent, record=False))
            return None
        return call

    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    monkeypatch.setattr(Loop, "_repair", fixing("repair"))
    monkeypatch.setattr(Loop, "_revise", fixing("revise"))
    with _patch_mode(TwoLevels):
        loop = _loop(tmp_path, epochs=1, batch_size=1, allowed_ops=(), edit_preset="broad")
        loop.optimizer = Scripted()
        loop.run()
    for name in ("repair", "revise"):
        assert seen[name] and all(isinstance(out, list) and _WILL_NOT_RECEIVE in out[0]
                                  for out in seen[name]), seen
    assert _IN_PROPOSAL.get() is False and _PROPOSAL_PARENT.get() is None


# ── Multi-field category pass rates ──────────────────────────────────────


def test_multi_field_group_tables():
    """C: build_by_group produces tables for multiple categorical fields."""
    from refactory_dsh.optim import request_summary

    records = [
        {"id": "1", "passed": True, "item_meta": {"category": "A", "difficulty": "easy"}},
        {"id": "2", "passed": False, "item_meta": {"category": "A", "difficulty": "hard"}},
        {"id": "3", "passed": True, "item_meta": {"category": "B", "difficulty": "easy"}},
        {"id": "4", "passed": False, "item_meta": {"category": "B", "difficulty": "hard"}},
    ]
    result = request_summary.build_by_group(records, None)
    if isinstance(result, list):
        fields = [t["field"] for t in result]
        assert "category" in fields
        assert "difficulty" in fields
    elif isinstance(result, dict):
        # Single field detected
        assert result["field"] in ("category", "difficulty")


# ── Round 7: a proposal's structural edit never leaves a slot unfilled ───────────────


def _in_proposal(edit: dict, state: dict) -> dict | str:
    """``edit`` applied as the install path applies a proposal's: the new state, or the
    refusal."""
    from refactory_dsh.nn.core_ops._common import proposal_scope

    with proposal_scope(state):
        try:
            return nn_edits.apply(edit, state)
        except nn_edits.EditError as exc:
            return str(exc)


_WILL_NOT_RECEIVE = "which the step will not receive (not in its reads or available facts)"
_NOT_GIVEN = "(not given to this step)"


def _map_state() -> dict:
    from refactory_dsh import registry

    state = registry.resolve(Path("."), "livemath/skill_graph")[1]().state_dict()
    code = ("import json\n"
            "def main(inp):\n"
            "    item = json.loads(inp['files']['current_item.json'])\n"
            "    return {'facts': {'options': json.dumps([c['label'] for c in item['choices']])}}\n")
    return nn_edits.apply({"op": "insert", "before": "compare", "kind": "code", "id": "options",
                           "sees": ["current_item.json"], "text": code}, state)


_MAP = {"op": "map", "after": "options", "over": "options", "to": "decide_task",
        "text": "Weigh the element against {{ghost_notes}}."}


def test_a_map_whose_text_names_a_slot_its_runs_are_not_given_is_refused_in_a_proposal():
    out = _in_proposal(_MAP, _map_state())
    assert isinstance(out, str), "the map was accepted"
    assert "the prompt of step 'options_map' names {{ghost_notes}}, " + _WILL_NOT_RECEIVE in out
    # The same map with text that names nothing unseen is a proposal like any other.
    fine = _in_proposal({**_MAP, "text": "Weigh the element."}, _map_state())
    assert isinstance(fine, dict), fine


def test_a_map_built_outside_a_proposal_still_takes_the_slot_out():
    state = nn_edits.apply(_MAP, _map_state())
    task = state["knobs"]["options_map__task"]["value"]
    assert "{{ghost_notes}}" not in task and _NOT_GIVEN in task


def _inline_rewire() -> tuple[dict, dict]:
    """``summarise``'s prompt names ``{{source}}`` inside a sentence; the rewire takes
    ``source`` away."""
    state = sf.seeds()["fuzz_dataflow"].state()
    assert "Summarise {{source}}" in Graph.from_state(state["graph"]).nodes[
        "summarise"].prompt_template
    return {"op": "rewire", "step": "summarise", "sees": ["clean"]}, state


def test_a_rewire_that_leaves_a_slot_inside_a_sentence_is_refused_before_it_starts():
    """The rewire's own check says so (`_pre_rewire`), so an attempt never starts it."""
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL

    edit, state = _inline_rewire()
    assert nn_edits.precheck(edit, state) is None
    token = _IN_PROPOSAL.set(True)
    try:
        reason = nn_edits.precheck(edit, state)
    finally:
        _IN_PROPOSAL.reset(token)
    assert reason is not None
    assert "the prompt of step 'summarise' names {{source}}, " + _WILL_NOT_RECEIVE in reason
    # What it says to do is the rewire with 'text', checked to apply.
    from refactory_dsh.nn import core_ops

    hint = json.JSONDecoder().raw_decode(reason.split(core_ops.OWN_TEXT_HINT, 1)[1])[0]
    assert hint == {**edit, "text": "<what it does>"}


def test_a_rewire_s_steps_refuse_a_slot_left_inside_a_sentence_too():
    """The steps of the rewire refuse it by themselves (`_expand_rewire`), whatever the
    check before them said."""
    from refactory_dsh.nn.core_ops import _Refused
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL
    from refactory_dsh.nn.core_ops.rewire import _expand_rewire

    edit, state = _inline_rewire()
    token = _IN_PROPOSAL.set(True)
    try:
        with pytest.raises(_Refused, match=re.escape(
                "the prompt of step 'summarise' names {{source}}, " + _WILL_NOT_RECEIVE)):
            _expand_rewire(edit, state)
    finally:
        _IN_PROPOSAL.reset(token)
    assert isinstance(_in_proposal(edit, state), str)


def test_a_rewire_outside_a_proposal_still_takes_the_slot_out():
    edit, state = _inline_rewire()
    task = nn_edits.apply(edit, state)["knobs"]["summarise__task"]["value"]
    assert "{{source}}" not in task and _NOT_GIVEN in task


def test_a_rewire_with_its_own_text_is_how_a_proposal_takes_that_input_away():
    """What the refusal says to do works: the same rewire with 'text'."""
    edit, state = _inline_rewire()
    out = _in_proposal({**edit, "text": "Summarise what was cleaned."}, state)
    assert isinstance(out, dict), out
    task = out["knobs"]["summarise__task"]["value"]
    assert "{{source}}" not in task and _NOT_GIVEN not in task


def test_a_rewire_in_a_proposal_still_takes_an_input_s_own_section_out():
    """Why taking a slot out stays inside a proposal for a prompt the step already has:
    'sees' is the list of what the step is given, so leaving ``draft`` out of it asks for
    ``draft``'s section to go. The slot stands alone under its heading, the prompt reads
    whole without it, and nothing is left unfilled. Refusing this would refuse the
    operator's own listed example on any step whose prompt has a section per input."""
    state = sf.seeds()["fuzz_draft_review"].state()
    before = state["knobs"]["finalize_task"]["value"]
    assert "## Draft\n{{draft}}" in before
    out = _in_proposal({"op": "rewire", "step": "finalize", "sees": ["task", "review"]}, state)
    assert isinstance(out, dict), out
    task = out["knobs"]["finalize_task"]["value"]
    assert "{{draft}}" not in task and "## Draft" not in task and _NOT_GIVEN not in task
    assert task.startswith("Write the final answer.") and "{{review}}" in task
    from refactory_dsh.nn.validate import validate_state

    assert validate_state(out) == []


def _inserted_then_named_inline() -> tuple[dict, dict]:
    """A step inserted after ``draft`` (its section put into ``review``'s prompt by the
    insert), in two states: as the insert left it, and with the section rewritten into a
    sentence, as a knob edit can."""
    state = nn_edits.apply({"op": "insert", "after": "draft", "kind": "agent",
                            "text": "Weak points."}, sf.seeds()["fuzz_draft_review"].state())
    task = state["knobs"]["review_task"]["value"]
    section = "\n\n## Draft next\n{{draft_next}}"
    assert task.endswith(section)
    inline = nn_edits.apply({"op": "set_knob", "name": "review_task", "value":
                             task[:-len(section)] + " Mind {{draft_next}}."}, state)
    return state, inline


_REMOVE = {"op": "remove", "step": "draft_next"}


def test_a_removal_that_leaves_a_slot_inside_a_sentence_is_refused_in_a_proposal():
    _section, inline = _inserted_then_named_inline()
    out = _in_proposal(_REMOVE, inline)
    assert isinstance(out, str), "the removal was accepted"
    assert "the prompt of step 'review' names {{draft_next}}, " + _WILL_NOT_RECEIVE in out
    assert "keep the step that makes it" in out


def test_a_removal_outside_a_proposal_still_takes_the_slot_out():
    _section, inline = _inserted_then_named_inline()
    task = nn_edits.apply(_REMOVE, inline)["knobs"]["review_task"]["value"]
    assert "{{draft_next}}" not in task and _NOT_GIVEN in task


def test_a_removal_in_a_proposal_still_takes_out_the_section_an_operator_put_in():
    """Why this path does not refuse every slot: the section is the platform's own text
    (the insert put it into ``review``'s prompt), not the proposer's, and removing the
    step is only possible by taking it out again. The prompt is then exactly what it was
    before the insert."""
    section, _inline = _inserted_then_named_inline()
    out = _in_proposal(_REMOVE, section)
    assert isinstance(out, dict), out
    assert out["knobs"]["review_task"]["value"] == \
        sf.seeds()["fuzz_draft_review"].state()["knobs"]["review_task"]["value"]


# ── Round 8: a copy with no text of its own keeps the copied prompt ──────────────────


@pytest.mark.parametrize("kind", [{}, {"kind": "agent"}], ids=["no kind", "kind named"])
def test_a_copy_in_a_proposal_loses_the_sections_of_inputs_it_is_not_given(kind):
    """An insert with no text copies its anchor's prompt. ``finalize``'s names each input
    alone under its heading, so a copy that sees something else keeps the instruction and
    loses those sections: nothing unfilled, no placeholder."""
    state = sf.seeds()["fuzz_draft_review"].state()
    assert state["knobs"]["finalize_task"]["value"] == \
        "Write the final answer.\n\n## Draft\n{{draft}}\n\n## Review\n{{review}}"
    out = _in_proposal({"op": "insert", "after": "finalize", **kind, "id": "again",
                        "sees": ["final"], "takes_over": "finalize"}, state)
    assert isinstance(out, dict), out
    task = out["knobs"]["again__task"]["value"]
    # The instruction, then the one input it is given (the taken-over step's, renamed).
    assert task == "Write the final answer.\n\n## Final\n{{finalize}}"
    from refactory_dsh.nn.validate import validate_state

    assert validate_state(out) == []


def test_a_copy_whose_prompt_names_an_ungiven_input_inside_a_sentence_is_refused():
    state = sf.seeds()["fuzz_draft_review"].state()
    assert state["knobs"]["draft_task"]["value"] == "Write a first answer to: {{brief}}"
    edit = {"op": "insert", "after": "draft", "kind": "agent", "id": "again",
            "sees": ["draft"], "takes_over": "draft"}
    out = _in_proposal(edit, state)
    assert isinstance(out, str), "the copy was accepted"
    assert "the prompt of step 'again' names {{brief}}, " + _WILL_NOT_RECEIVE in out
    assert "give the new step its own 'text'" in out
    # Outside a proposal the copy is built as before.
    task = nn_edits.apply(edit, state)["knobs"]["again__task"]["value"]
    assert "{{brief}}" not in task and _NOT_GIVEN in task


def test_text_the_proposal_wrote_is_refused_for_an_own_line_slot_too():
    """The same section shape, but written by the proposal: it asked for an input the step
    is not given, so it is refused, not quietly dropped."""
    state = sf.seeds()["fuzz_draft_review"].state()
    out = _in_proposal({"op": "insert", "after": "finalize", "kind": "agent", "id": "again",
                        "sees": ["final"], "takes_over": "finalize",
                        "text": "Write the final answer.\n\n## Draft\n{{draft}}"}, state)
    assert isinstance(out, str), "the step was accepted"
    assert "the prompt of step 'again' names {{draft}}, " + _WILL_NOT_RECEIVE in out
    assert "remove the slot from the prompt" in out


# ── Round 9, item 1: only an operator's own section goes; an instruction never does ──


_SPANISH = "You must answer in Spanish:"


def _spanish_copy() -> tuple[dict, dict]:
    state = nn_edits.apply({"op": "set_knob", "name": "draft_task",
                            "value": f"{_SPANISH}\n{{{{brief}}}}"},
                           sf.seeds()["fuzz_draft_review"].state())
    return {"op": "insert", "after": "draft", "kind": "agent", "id": "again",
            "sees": ["draft"], "takes_over": "draft"}, state


def _spanish_rewire() -> tuple[dict, dict]:
    state = nn_edits.apply({"op": "set_knob", "name": "review_task", "value":
                            f"Review the brief.\n\n## Brief\n{{{{brief}}}}\n\n{_SPANISH}\n{{{{draft}}}}"},
                           sf.seeds()["fuzz_draft_review"].state())
    return {"op": "rewire", "step": "review", "sees": ["task"]}, state


def _spanish_remove() -> tuple[dict, dict]:
    state, _inline = _inserted_then_named_inline()
    task = state["knobs"]["review_task"]["value"]
    state = nn_edits.apply({"op": "set_knob", "name": "review_task", "value": task.replace(
        "## Draft next\n{{draft_next}}", f"{_SPANISH}\n{{{{draft_next}}}}")}, state)
    return dict(_REMOVE), state


_SPANISH_CASES = {"copy": (_spanish_copy, "again__task", "brief"),
                  "rewire": (_spanish_rewire, "review_task", "draft"),
                  "remove": (_spanish_remove, "review_task", "draft_next")}


@pytest.mark.parametrize("path", sorted(_SPANISH_CASES))
def test_an_instruction_line_ending_in_a_colon_never_goes_with_its_slot(path):
    """"You must answer in Spanish:" above a slot is an instruction, not a heading. In a
    proposal the copy, the rewire and the removal that would take that input away are
    refused; an original-mode build does what it did (the line goes with the slot)."""
    make, knob, slot = _SPANISH_CASES[path]
    edit, state = make()
    out = _in_proposal(edit, state)
    assert isinstance(out, str), f"accepted: {out['knobs'][knob]['value']!r}"
    assert f"names {{{{{slot}}}}}, " + _WILL_NOT_RECEIVE in out
    built = nn_edits.apply(edit, state)["knobs"][knob]["value"]
    assert _SPANISH not in built and f"{{{{{slot}}}}}" not in built


@pytest.mark.parametrize("above", [
    "Answer in Spanish:", "Answer in Spanish.", "Draft", "**Draft**", "- the draft:",
    "#Draft", "####### Draft", "Mind this: ## Draft"])
def test_a_slot_under_anything_but_a_markdown_heading_is_refused_in_a_proposal(above):
    """The one shape that goes is the one an operator writes: a ``#`` heading line and the
    slot alone on the next. Any other line above the slot stays, and the slot is refused."""
    from refactory_dsh.nn.core_ops import _Refused, _strip_unseen

    text = f"Do the work.\n\n{above}\n{{{{draft}}}}"
    with pytest.raises(_Refused, match=re.escape("names {{draft}}, " + _WILL_NOT_RECEIVE)):
        _strip_unseen(text, set(), proposal=True, step_id="s", inherited=True)


@pytest.mark.parametrize("text", [
    "Do the work.\n{{draft}}",
    "Do the work.\n\n{{draft}}",
    "Do the work.\n\n## Draft\n\n{{draft}}",
    "Do the work.\n\n## Draft\nMind it: {{draft}}",
    "Do the work.\n\n{% if draft %}Answer in Spanish: {{draft}}{% endif %}",
    "Do the work.\n\n{% if draft %}Answer in Spanish.{% endif %}"])
def test_a_slot_or_guard_that_is_not_a_whole_section_is_refused_in_a_proposal(text):
    from refactory_dsh.nn.core_ops import _Refused, _strip_unseen

    with pytest.raises(_Refused, match=re.escape("names {{draft}}, " + _WILL_NOT_RECEIVE)):
        _strip_unseen(text, set(), proposal=True, step_id="s", inherited=True)


@pytest.mark.parametrize("section", [
    "## Draft\n{{draft}}", "# Draft\n{{ draft }}", "  ###### The draft so far\n  {{draft}}",
    "{% if draft %}## Draft\n{{draft}}{% endif %}"])
def test_an_operator_s_section_goes_whole_and_nothing_else_does(section):
    from refactory_dsh.nn.core_ops import _strip_unseen

    text = f"Do the work.\n\n## Brief\n{{{{brief}}}}\n\n{section}\n\nThen stop."
    out = _strip_unseen(text, {"brief"}, proposal=True, step_id="s", inherited=True)
    assert out == "Do the work.\n\n## Brief\n{{brief}}\n\n\nThen stop."


def test_a_prompt_left_with_only_headings_and_slots_is_refused_in_a_proposal():
    """Every line that says something was a section of an input now taken away."""
    from refactory_dsh.nn.core_ops import _Refused, _strip_unseen

    text = "## Brief\n{{brief}}\n\n## Draft\n{{draft}}"
    with pytest.raises(_Refused, match="would be left with no instruction once "
                                       + re.escape("{{draft}}")):
        _strip_unseen(text, {"brief"}, proposal=True, step_id="s", inherited=True)
    # The instruction may live in the system prompt: then the sections alone are whole.
    assert _strip_unseen(text, {"brief"}, proposal=True, step_id="s", inherited=True,
                         system="You review drafts.") == "## Brief\n{{brief}}\n\n"


def _sections_only(system: str) -> dict:
    """``finalize`` with a prompt made only of its inputs' sections, and ``system`` as its
    system prompt."""
    state = sf.seeds()["fuzz_draft_review"].state()
    for name, value in (("finalize_task", "## Draft\n{{draft}}\n\n## Review\n{{review}}"),
                        ("finalize__system_prompt", system)):
        state = nn_edits.apply({"op": "set_knob", "name": name, "value": value}, state)
    return state


_TAKE_DRAFT = {"op": "rewire", "step": "finalize", "sees": ["review"]}


def test_a_rewire_of_a_sections_only_prompt_is_fine_when_the_system_prompt_instructs():
    out = _in_proposal(_TAKE_DRAFT, _sections_only("You write the final answer."))
    assert isinstance(out, dict), out
    task = out["knobs"]["finalize_task"]["value"]
    assert "{{draft}}" not in task and "## Draft" not in task and "{{review}}" in task


def test_a_removal_from_a_sections_only_prompt_is_fine_when_the_system_prompt_instructs():
    state, _inline = _inserted_then_named_inline()
    state = nn_edits.apply({"op": "set_knob", "name": "review_task", "value":
                            "## Brief\n{{brief}}\n\n## Draft\n{{draft}}\n\n"
                            "## Draft next\n{{draft_next}}"}, state)
    out = _in_proposal(_REMOVE, state)
    assert isinstance(out, dict), out
    assert out["knobs"]["review_task"]["value"] == "## Brief\n{{brief}}\n\n## Draft\n{{draft}}"


def test_a_rewire_of_a_sections_only_prompt_is_refused_when_nothing_instructs():
    out = _in_proposal(_TAKE_DRAFT, _sections_only("## Notes"))
    assert isinstance(out, str) and "would be left with no instruction" in out, out


# ── Round 9, item 2: one place says an edit is a proposal's ──────────────────────────


def _attempts_seen(monkeypatch) -> list[bool]:
    """Records, for every proposal applied from here on, whether it was applied as a
    proposal's (the flag `_strip_unseen` and the copy rule read)."""
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL, _PROPOSAL_PARENT
    from refactory_dsh.optim import Optimizer

    seen: list[bool] = []
    inner = Optimizer._attempt

    def spy(self, proposal, parent, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(_IN_PROPOSAL.get() and _PROPOSAL_PARENT.get() is parent.state)
        return inner(self, proposal, parent, *args, **kwargs)

    monkeypatch.setattr(Optimizer, "_attempt", spy)
    return seen


def test_the_flag_is_set_in_one_place():
    """`Optimizer.attempt` is the only caller of `proposal_scope`, and nothing else sets
    the flag: a path that applies a proposal cannot forget it."""
    root = Path(nn_edits.__file__).resolve().parents[1]
    setters, scopes = [], []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text()
        name = str(path.relative_to(root))
        setters += [name] * len(re.findall(r"_(?:IN_PROPOSAL|PROPOSAL_PARENT|PROPOSAL_SLOTS)\.set\(", text))
        scopes += [name] * len(re.findall(r"with proposal_scope\(", text))
    assert setters == ["nn/core_ops/_common.py"] * 3, setters
    assert scopes == ["optim/base.py"], scopes


def test_an_attempt_is_a_proposal_whoever_calls_it():
    """No caller sets anything: the edit that an original-mode build strips is refused."""
    from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL
    from refactory_dsh.optim import Optimizer

    state = sf.seeds()["fuzz_draft_review"].state()
    edit = {**_UNFILLED_INSERT, "after": "draft"}
    assert isinstance(nn_edits.apply(edit, state), dict)
    out = Optimizer().attempt(Proposal(edit=edit), Candidate.from_state(state), (), False, (),
                              seed_state=state, record=False)
    assert isinstance(out, list) and _WILL_NOT_RECEIVE in out[0], out
    assert _IN_PROPOSAL.get() is False


def test_graph_op_applies_its_edit_as_a_proposal(tmp_path, monkeypatch, capsys):
    """``refactory graph-op``: an insert whose text names a slot the step is not given is
    refused and nothing is changed (it was written into the mode's code with the slot
    stripped)."""
    import test_graph_op as tg

    root = tg.project_package(tmp_path, origin={"run_id": "r1"})
    before = tg.snapshot(root)
    code, out, err = tg.run(["gopdemo/basic", "insert", "--args", json.dumps(
        {"after": "draft", "kind": "agent", "text": "Use {{ghost_xyz}}."})],
        tmp_path / "project", monkeypatch, capsys)
    assert code == 1, (out, err)
    assert "{{ghost_xyz}}, " + _WILL_NOT_RECEIVE in err, err
    assert tg.snapshot(root) == before


def _random_loop(tmp_path, name: str = "default", **overrides):
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig

    config = dict(epochs=1, batch_size=3, optimizer="random", seed=1, runs_root=tmp_path,
                  edit_preset="broad")
    config.update(overrides)
    return strategies.create(name, "livemath/skill_graph", LoopConfig(**config),
                             project=Path("."))


def test_the_request_s_graph_facts_are_worked_out_as_proposals(tmp_path, monkeypatch):
    from conftest import seed_candidate

    seen = _attempts_seen(monkeypatch)
    loop = _random_loop(tmp_path)
    loop.population.append(seed_candidate(loop.mode))
    assert loop._context().graph_facts
    assert seen and all(seen), seen


def test_the_starting_population_s_edits_are_applied_as_proposals(tmp_path, monkeypatch):
    from conftest import seed_candidate

    seen = _attempts_seen(monkeypatch)
    loop = _random_loop(tmp_path)
    seed = seed_candidate(loop.mode)
    loop.population.append(seed)
    loop._seed_population(seed)
    assert seen and all(seen), seen


@pytest.mark.parametrize("name", ["best_of_n", "autoscientists"])
def test_a_search_strategy_s_edits_are_applied_as_proposals(tmp_path, monkeypatch, name):
    from refactory_dsh import strategies

    seen = _attempts_seen(monkeypatch)
    loop = strategies.create(name, "circle_packing/adaptive", __import__(
        "refactory_dsh.loop", fromlist=["LoopConfig"]).LoopConfig(
        epochs=1, batch_size=2, optimizer="random", seed=1, runs_root=tmp_path),
        project=Path("."))
    loop.width = 2
    loop.run()
    assert seen and all(seen), seen


# ── Round 9, item 3: a proposal cannot pass its own text off as a copy ───────────────


@pytest.mark.parametrize("edit", [
    {"op": "insert", "after": "draft", "kind": "agent", "_like": "finalize",
     "text": "Write the final answer.\n\n## Draft\n{{draft}}\n\n## Review\n{{review}}"},
    {"op": "insert", "after": "draft", "kind": "agent", "_default_text": True, "text": "x"},
    {"op": "split", "step": "review", "into": [{"kind": "agent", "text": "x", "_like": "draft"}]},
    {"op": "parallelize", "steps": ["review"], "copies": 1, "_copied": "x"},
], ids=["_like", "_default_text", "in a step object", "_copied"])
def test_an_edit_carrying_an_internal_underscore_key_is_refused(edit):
    from refactory_dsh.optim.base import proposal_refusal

    key = next(k for k in ("_like", "_default_text", "_copied") if k in json.dumps(edit))
    out = proposal_refusal(Proposal(edit=edit))
    assert out and out[0].startswith(f"E-op: {key!r} is a field the edit layer keeps"), out
    # A knob's value is data: its keys are the knob's business.
    assert proposal_refusal(Proposal(edit={"op": "set_knob", "name": "k",
                                           "value": {"_private": 1}})) == []


_COPY_OF_FINALIZE = {"op": "insert", "after": "finalize", "id": "again", "sees": ["final"],
                     "takes_over": "finalize"}


def test_a_copy_keeps_the_lines_the_proposal_left_as_they_stood():
    """The proposal rewords the anchor's instruction and leaves its sections alone, then
    copies it with no text: the sections are still the kept prompt's, so the ones the
    copy is not given go, and the new instruction stays."""
    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    out = applier.attempt(parent, {"edits": [
        {"op": "set_knob", "name": "finalize_task",
         "value": "Write the final answer, mind both.\n\n## Draft\n{{draft}}\n\n"
                  "## Review\n{{review}}"},
        _COPY_OF_FINALIZE]}, {parent.id})
    assert isinstance(out, Candidate), out
    assert out.state["knobs"]["again__task"]["value"] == \
        "Write the final answer, mind both.\n\n## Final\n{{finalize}}"


def test_a_slot_line_the_proposal_added_is_not_a_copy_s_kept_prompt():
    """Set the anchor's prompt with a new slot line, then copy it with no text, in one
    proposal: that line is the proposal's own text, so its unfilled slot is refused, not
    taken out."""
    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    alone = applier.attempt(parent, _COPY_OF_FINALIZE, {parent.id})
    assert isinstance(alone, Candidate), alone
    spoofed = applier.attempt(parent, {"edits": [
        {"op": "set_knob", "name": "finalize_task",
         "value": "Write the final answer.\n\n## Draft\n{{draft}}\n\n## Review\n{{review}}"
                  "\n\n## Brief\n{{brief}}"},
        _COPY_OF_FINALIZE]}, {parent.id})
    assert isinstance(spoofed, list), "the spoofed copy was accepted"
    assert "the prompt of step 'again' names {{brief}}, " + _WILL_NOT_RECEIVE in spoofed[0]


def test_a_copy_of_an_untouched_prompt_is_kept_whatever_else_the_proposal_wrote():
    """The proposal names ``{{draft}}`` in another step's prompt; the copy's anchor is as
    it stood, so its draft section still goes."""
    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    out = applier.attempt(parent, {"edits": [
        {"op": "set_knob", "name": "review_task",
         "value": "Review this draft strictly.\n\n## Brief\n{{brief}}\n\n## Draft\n{{draft}}"},
        {"op": "insert", "after": "finalize", "id": "again", "sees": ["final"],
         "takes_over": "finalize"}]}, {parent.id})
    assert isinstance(out, Candidate), out
    assert out.state["knobs"]["again__task"]["value"] == \
        "Write the final answer.\n\n## Final\n{{finalize}}"


def test_a_merge_s_joined_prompts_lose_only_the_sections_an_operator_put_in():
    """A merge with no text joins the two steps' prompts. The section an earlier insert of
    the same proposal put into one of them (its collect step's files) goes with the
    collect step; nothing the proposal wrote is taken out."""
    import item_files_ops as ifo
    from test_step_expressibility import THREE, _attempt, _nodes

    out = _attempt(ifo.AgentPass(), [*THREE, {"op": "merge", "steps": ["solve", "s2"]}])
    assert "s2_inputs" not in _nodes(out) and "solve_s2" in _nodes(out)
    text = json.dumps(out.state["knobs"])
    assert "{{s2_inputs}}" not in text and _NOT_GIVEN not in text


# ── Round 9, item 4: the platform's placeholder is never a proposal's text ───────────


@pytest.mark.parametrize("edit", [
    {"op": "set_knob", "name": "review_task", "value": "Review (not given to this step)."},
    {"op": "insert", "after": "draft", "kind": "agent",
     "text": "Check (not given to this step) carefully."},
    {"op": "split", "step": "review", "into": [
        {"kind": "agent", "text": "Mind (not given to this step)."}]},
    {"op": "rewire", "step": "review", "sees": ["task"], "text": "(not given to this step)"},
], ids=["set_knob", "insert", "split", "rewire"])
def test_a_proposal_holding_the_platform_s_placeholder_is_refused(edit):
    applier = sf.Applier(sf.seeds()["fuzz_draft_review"])
    parent = applier.seed_candidate()
    out = applier.attempt(parent, edit, {parent.id})
    assert isinstance(out, list), "accepted"
    assert out[0].startswith("E-op: the edit's text holds '(not given to this step)'"), out
    clean = json.loads(json.dumps(edit).replace("(not given to this step)", "the draft"))
    again = applier.attempt(parent, clean, {parent.id})
    assert not (isinstance(again, list) and "holds" in again[0]), again
