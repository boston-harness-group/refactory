"""The structure-edit invariant harness (`structure_fuzz`): tiers, corpus and mutations.

- **Quick tier** (every run): a few hundred seeded random edits over every seed graph,
  through the outer loop's attempt path; every accepted state lowers, runs on the
  walker to a terminal, and keeps the static invariants.
- **Long tier** (``--run-structure-fuzz-long``): thousands of edits per seed, with
  a spine run beside the walker on a sample of the accepted states. Set
  ``STRUCTURE_FUZZ_EDITS`` and ``STRUCTURE_FUZZ_SEEDS`` to change its size, and
  ``STRUCTURE_FUZZ_REPORT`` to a path for its counts as JSON.
- **Compound proposals** (quick tier every run, and in the long tier): walks where some
  steps are lists of 2-4 mixed edits applied as one candidate (``Fuzzer(compound=...)``);
  every accepted combined state keeps every invariant, and each bundle keeps the
  ``compound`` invariant (applied in order, all edits recorded, a refusal naming the
  edit that failed). ``STRUCTURE_FUZZ_COMPOUND`` sets the long tier's share.
- **Refusal invariants** (quick tier every run, and in the long tier): every refused
  edit is checked against three invariants — ``refusal_raises`` (no crash),
  ``refusal_names`` (every name a refusal asserts exists does exist and every fact
  about it is true in the parent state), and ``refusal_suggestion`` (a suggested
  placement works). The generator draws ``sees``-probe edits from a separate stream
  so the refusal invariants are reached often enough without disturbing the existing
  random walks.
- **Fixed-seed decision record** (every run): one fixed seed's edits regenerated and
  diffed against ``fixtures/structure_fuzz_record.json``. Set
  ``STRUCTURE_FUZZ_REGEN_RECORD=1`` to regenerate the fixture.
- **Regression corpus** (every run): each minimal case the harness ever found
  (``fixtures/structure_fuzz``) replays clean: refused, or accepted and sound.
- **Mutation checks**: each invariant's protection is switched off in turn, and the
  harness must find a violation of that invariant.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import structure_fuzz as sf
from conftest import patch_core_op
from refactory_dsh import seal
from refactory_dsh.nn import edits as edits_mod
from refactory_dsh.nn.operators import MAP_CALL
from refactory_dsh.optim import Candidate
from refactory_dsh.optim import base as base_mod
from test_livemath_blocks import needs_spine

#: Applies operators to graph data as the reference the code route is checked against
#: (`core_ops.on_graph_data`, the ``graph_reference`` marker in conftest).
pytestmark = pytest.mark.graph_reference

# `nn` exports the function `validate`, which shadows the module's name on the package.
validate_mod = importlib.import_module("refactory_dsh.nn.validate")

QUICK_SEED = 20261107
QUICK_EDITS = 300
#: The share of compound proposals in the compound tiers.
COMPOUND_SHARE = 0.5


def _report(stats: sf.Stats) -> str:
    lines = [json.dumps(stats.summary(), indent=1)]
    for finding in stats.findings[:10]:
        lines.append(f"{finding.seed}: {[str(v) for v in finding.violations][:3]}")
        lines.append(f"  edits: {json.dumps(finding.edits, default=str)[:1500]}")
    return "\n".join(lines)


# ── the seeds ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(sf.seeds()))
def test_every_seed_is_sound_before_any_edit(name, tmp_path):
    """The harness starts from graphs that keep every invariant themselves."""
    seed = sf.seeds()[name]
    applier = sf.Applier(seed)
    assert validate_mod.validate_state(applier.seed_state, invariants=applier.invariants) == []
    assert sf.check_state(applier, applier.seed_state, walker=True) == []


def test_the_generator_reaches_every_operation_and_malformed_edits():
    """Every primitive and macro is generated, and some edits are malformed."""
    import random

    ops: set[str] = set()
    malformed = 0
    for name, seed in sorted(sf.seeds().items()):
        generator = sf.EditGenerator(random.Random(f"coverage:{name}"))
        state = seed.state()
        for _ in range(150):
            edit = generator.edit(state)
            if isinstance(edit, dict) and edit.get("op") in edits_mod.names():
                ops.add(edit["op"])
            else:
                malformed += 1
    assert ops == set(edits_mod.enabled("broad"))
    assert malformed > 0


def test_a_fuzz_run_is_determined_by_its_seed():
    first = sf.Fuzzer(7, walker=False).run(120).summary()
    second = sf.Fuzzer(7, walker=False).run(120).summary()
    assert first == second
    assert first["accepted"] > 0 and first["refused"]


# ── the tiers ─────────────────────────────────────────────────────────────


#: The quick tier's walks (12 edits a walk) checked on the walker in shares, so no one
#: test carries the slowest walks together; how many it accepts is checked statically
#: in `test_quick_tier_refusal_invariants_are_checked` (the same walks).
QUICK_SHARES = 4


@pytest.mark.parametrize("share", range(QUICK_SHARES))
def test_quick_tier_every_accepted_edit_is_sound(share):
    stats = sf.Fuzzer(QUICK_SEED, walker=True).run_walks(QUICK_EDITS // 12,
                                                         share=(share, QUICK_SHARES))
    assert stats.walker_runs > 0 and not stats.findings, _report(stats)


#: The core operators' walk: its edits, and the tests its walker checks are shared over.
CORE_EDITS = 1500
CORE_SHARES = 13


#: The static run in halves (even and odd walks): each half reaches every check below
#: on its own, and together they are the whole run.
CORE_HALVES = 2


@pytest.mark.parametrize("half", range(CORE_HALVES))
def test_the_core_operators_own_checks_are_reached_and_sound(half):
    """'takes_over' (taken and refused), a field an operator would ignore, a route that
    loses an input and a 'fallback' outside a pass are drawn and reached, and every edit
    accepted on the way is sound: here statically, and on the walker in the test below."""
    stats = sf.Fuzzer(QUICK_SEED, walker=False).run_walks(CORE_EDITS // 12,
                                                          share=(half, CORE_HALVES))
    assert not stats.findings, _report(stats)
    for path in ("ignored field refused", "lost input refused", "takes_over accepted",
                 "takes_over: target not first", "fallback: outside a pass"):
        assert stats.paths[path] > 0, (path, dict(stats.paths))


#: The walks of the core-operator run checked on the walker: ``CORE_EDITS`` edits at
#: full walk length (12 edits a walk).
CORE_WALKS = CORE_EDITS // 12


@pytest.mark.parametrize("share", range(CORE_SHARES))
def test_every_edit_the_core_operators_walk_accepts_runs_on_the_walker(share):
    """The same walks, every accepted state on the walker: a fixed share of the walks
    each, so the shares together check all of them and none replays another's."""
    stats = sf.Fuzzer(QUICK_SEED, walker=True).run_walks(CORE_WALKS,
                                                         share=(share, CORE_SHARES))
    assert stats.walker_runs > 0 and not stats.findings, _report(stats)


def _map_cases() -> list[tuple[str, dict]]:
    """A map over each step's own output, after it, on every seed."""
    out = []
    for name in sorted(sf.seeds()):
        graph = sf._graph_of(sf.Applier(sf.seeds()[name]).seed_state)
        for step in sorted(n for n, node in graph.nodes.items() if node.kind in ("agent", "op")):
            out.append((name, {"op": "map", "after": step, "over": step, "max": 2}))
    return out


@pytest.mark.parametrize("name, edit", _map_cases(),
                         ids=lambda v: v if isinstance(v, str) else v["after"])
def test_every_map_a_seed_takes_is_sound(name, edit):
    """Each map the edit layer takes keeps every invariant on the walker, and removing it
    by its elements step gives back the seed's graph and knobs."""
    applier = sf.Applier(sf.seeds()[name])
    seed = applier.seed_candidate()
    outcome = applier.attempt(seed, edit, set())
    if isinstance(outcome, list):
        return
    assert sf.check_state(applier, outcome.state, walker=True) == []
    [op] = [n for n in edits_mod._graph(outcome.state).nodes if n not in applier.seed_state[
        "graph"]["nodes"] and edits_mod._graph(outcome.state).nodes[n].call == MAP_CALL]
    removed = applier.attempt(outcome, {"op": "remove", "step": op}, set())
    assert not isinstance(removed, list), removed

    def key(state: dict) -> tuple:
        graph = state["graph"]
        return (graph["nodes"], sorted(json.dumps(e, sort_keys=True) for e in graph["edges"]),
                state.get("knobs"))
    assert key(removed.state) == key(applier.seed_state)


def _fallback_cases() -> list[tuple[str, dict]]:
    """A fallback, agent and code, on every step of each seed with a per-item pass."""
    out = []
    for name in ("fuzz_data_pass", "livemath_skill_graph"):
        graph = sf._graph_of(sf.Applier(sf.seeds()[name]).seed_state)
        for step in sorted(n for n, node in graph.nodes.items()
                           if node.kind in ("agent", "op") and graph.in_data_pass(n)):
            for kind in ("agent", "code") if sf.CODE_NODES else ("agent",):
                out.append((name, {"op": "fallback", "step": step, "kind": kind}))
    return out


@pytest.mark.parametrize("name, edit", _fallback_cases(),
                         ids=lambda v: v if isinstance(v, str) else f"{v['step']}-{v['kind']}")
def test_every_fallback_a_seed_takes_is_sound(name, edit):
    """Each fallback the edit layer takes on a seed with a per-item pass keeps every
    invariant on the walker (the protected grader steps are refused, never broken)."""
    applier = sf.Applier(sf.seeds()[name])
    outcome = applier.attempt(applier.seed_candidate(), edit, set())
    if isinstance(outcome, list):
        assert outcome[0].startswith(("E-protected", "E-precondition")), outcome
        return
    assert sf.check_state(applier, outcome.state, walker=True) == []


def test_the_compound_generator_mixes_every_kind_of_edit():
    """Lists of 2-4 edits, now and then one too many; text edits as values and patches;
    node copies followed by their own prompt knob; structure edits; malformed ones."""
    import random

    sizes: set[int] = set()
    kinds: set[str] = set()
    for name, seed in sorted(sf.seeds().items()):
        generator = sf.EditGenerator(random.Random(f"compound:{name}"))
        state = seed.state()
        for _ in range(120):
            edits = generator.compound(state)["edits"]
            sizes.add(len(edits))
            added: set[str] = set()
            for edit in edits:
                if not isinstance(edit, dict) or edit.get("op") not in edits_mod.names():
                    kinds.add("malformed")
                    continue
                if edit["op"] == "set_knob":
                    kinds.add("patch" if "patch" in edit else "value")
                    if str(edit.get("name")).removesuffix("__system_prompt") in added:
                        kinds.add("new node's prompt knob")
                elif edit["op"] in ("insert_after", "insert_before", "add_node", "wrap"):
                    added.add(str((edit.get("node") or {}).get("id")))
                    kinds.add("structure")
                else:
                    kinds.add("structure")
    assert {2, 3, 4} <= sizes and max(sizes) > base_mod.MAX_EDITS_PER_PROPOSAL
    assert kinds == {"malformed", "patch", "value", "new node's prompt knob", "structure"}, kinds


def test_quick_compound_tier_every_accepted_bundle_is_sound():
    stats = sf.Fuzzer(QUICK_SEED, walker=True, compound=COMPOUND_SHARE).run(QUICK_EDITS)
    summary = stats.summary()["compound"]
    assert summary["accepted"] > 20, _report(stats)
    assert summary["refusals_naming_the_edit"] > 0, _report(stats)
    assert "E-too-many-edits" in summary["refused"], _report(stats)
    assert not stats.findings, _report(stats)


@pytest.mark.structure_fuzz_long
@needs_spine
def test_long_tier_every_accepted_edit_is_sound(tmp_path):
    edits = int(os.environ.get("STRUCTURE_FUZZ_EDITS", "4000"))
    seeds = [int(s) for s in os.environ.get("STRUCTURE_FUZZ_SEEDS", "1,2").split(",")]
    share = float(os.environ.get("STRUCTURE_FUZZ_COMPOUND", str(COMPOUND_SHARE)))
    totals: list[dict] = []
    findings: list[sf.Finding] = []
    for seed in seeds:
        stats = sf.Fuzzer(seed, walker=True, spine_every=12).run(edits)
        totals.append({"seed": seed, **stats.summary()})
        findings += stats.findings
        if share:
            stats = sf.Fuzzer(seed, walker=True, spine_every=12, compound=share).run(edits)
            totals.append({"seed": seed, "compound_share": share, **stats.summary()})
            findings += stats.findings
    report = os.environ.get("STRUCTURE_FUZZ_REPORT")
    if report:
        Path(report).write_text(json.dumps({
            "runs": totals,
            "findings": [{"seed": f.seed, "edits": f.edits, "found": [str(v) for v in f.violations]}
                         for f in findings],
        }, indent=1, default=str))
    assert not findings, json.dumps(totals, indent=1) + "\n" + "\n".join(
        f"{f.seed}: {[str(v) for v in f.violations][:2]} {json.dumps(f.edits, default=str)[:800]}"
        for f in findings[:10])


# ── what the long tier found once (#690): _downstream_ids on ungated cycles ──


def test_downstream_ids_does_not_crash_on_a_graph_with_an_ungated_cycle():
    """A compound proposal may apply edits that produce an ungated cycle as an
    intermediate state.  The edit generator calls ``_downstream_ids`` on that
    state to pick targets for the next edit in the bundle; it must not crash.
    The validator rejects the cycle when the bundle is submitted."""
    from refactory_dsh import nn

    graph = nn.Graph()
    graph.add(nn.Node("a", "op", call=sf.fg.STEP, writes=("a.txt",)))
    graph.add(nn.Node("b", "op", call=sf.fg.STEP, reads=("a.txt",), writes=("b.txt",)))
    graph.add(nn.Node("check", "op", call=sf.fg.STEP, reads=("b.txt",), writes=("c.txt",)))
    graph.connect("a", "b")
    graph.connect("b", "check")
    graph.connect("check", "a")

    result = sf._downstream_ids(graph, "a")
    assert result == {"a", "b", "check"}


def test_graph_error_in_attempt_path_is_a_refusal_not_e_internal():
    """The nightly's fuzz_data_pass sequence [loop, set_knob, wrap, route] makes the
    route operator create a multi-gate cycle.  The route's precondition must catch
    the GraphError as E-precondition, not let it escape as E-internal (#806 B.1)."""
    applier = sf.Applier(sf.seeds()["fuzz_data_pass"])
    edits = [
        {"op": "loop", "step": "read_item",
         "judge": "structure_fuzz_graphs:proceed"},
        {"op": "set_knob", "name": "solve__system_prompt",
         "value": "You are the solve step.\nAlso, edit 0."},
        {"op": "wrap", "target": "read_item_check",
         "node": {"id": "gate1", "kind": "gate", "gate_kind": "user",
                  "evaluator": "", "max_iterations": 2}},
        {"op": "route", "after": "solve", "judge": "agent",
         "to": {"proceed": "check",
                "other": {"kind": "agent", "text": "Check the work so far (3)."},
                "skip": "items"}},
    ]
    states, refusal = applier.replay(edits)
    assert len(states) == 4, f"first three edits must be accepted; got {len(states) - 1}"
    assert refusal is not None, "the route must be refused"
    assert refusal[0].startswith("E-precondition"), (
        f"GraphError must map to E-precondition, not E-internal: {refusal}")


def test_required_read_from_optional_fork_branch_is_refused():
    """An op with required_reads referencing a file produced only by an optional fork
    branch HEAD must be refused by V15.  But a file produced by a node AFTER the head
    in the same branch is guaranteed (the branch continues) and must pass (#806 B.2)."""
    from refactory_dsh import nn
    from refactory_dsh.nn import validate_state

    graph = nn.Graph()
    graph.add(nn.Node("start", "op", call="json:dumps", writes=("a.txt",)))
    graph.add(nn.Node("fork", "fork", targets=("left", "right"),
                      optional_targets=("left",)))
    graph.add(nn.Node("left", "op", call="json:dumps", writes=("left.txt",)))
    graph.add(nn.Node("left2", "op", call="json:dumps",
                      reads=("left.txt",), writes=("left2.txt",)))
    graph.add(nn.Node("right", "op", call="json:dumps", writes=("right.txt",)))
    graph.add(nn.Node("join", "join", sources=("left2", "right")))
    graph.add(nn.Node("reader_head", "op", call="json:dumps",
                      reads=("left.txt",), required_reads=("left.txt",),
                      writes=("head_out.txt",)))
    graph.add(nn.Node("reader_after", "op", call="json:dumps",
                      reads=("left2.txt",), required_reads=("left2.txt",),
                      writes=("after_out.txt",)))
    graph.connect("start", "fork")
    graph.connect("fork", "join")
    graph.connect("left", "left2")
    graph.connect("left2", "join")
    graph.connect("right", "join")
    graph.connect("join", "reader_head")
    graph.connect("reader_head", "reader_after")

    issues = validate_state({"graph": graph.to_state(), "knobs": {}})
    head_issues = [i for i in issues if i.code == "V15" and i.node == "reader_head"]
    after_issues = [i for i in issues if i.code == "V15" and i.node == "reader_after"]
    assert head_issues, f"V15 must refuse the optional HEAD's own writes: {issues}"
    assert not after_issues, (
        f"V15 must NOT refuse writes from a node after the optional head: {after_issues}")


@pytest.mark.xfail(strict=True, reason="follow-up: V15 in-branch read of an optional head's file; same as main")
def test_v15_optional_head_writes_available_in_branch_excluded_at_join():
    """Gap: an optional HEAD's writes reach in-branch nodes in available_inputs
    (the fixpoint does not subtract them inside the branch), but both runtimes
    refuse a missing required read when the head is skipped.  The join-point
    exclusion is correct; the in-branch assertion documents the gap: V15 should
    refuse in-branch reads too, but currently does not."""
    from refactory_dsh import nn
    from refactory_dsh.nn import validate_state

    graph = nn.Graph()
    graph.add(nn.Node("start", "op", call="json:dumps", writes=("a.txt",)))
    graph.add(nn.Node("fork", "fork", targets=("left", "right"),
                      optional_targets=("left",)))
    graph.add(nn.Node("left", "op", call="json:dumps", writes=("left.txt",)))
    graph.add(nn.Node("left2", "op", call="json:dumps",
                      reads=("left.txt",), required_reads=("left.txt",),
                      writes=("left2.txt",)))
    graph.add(nn.Node("right", "op", call="json:dumps", writes=("right.txt",)))
    graph.add(nn.Node("after_join", "op", call="json:dumps",
                      reads=("left.txt",), required_reads=("left.txt",)))
    graph.add(nn.Node("join", "join", sources=("left2", "right")))
    graph.connect("start", "fork")
    graph.connect("fork", "join")
    graph.connect("left", "left2")
    graph.connect("left2", "join")
    graph.connect("right", "join")
    graph.connect("join", "after_join")

    issues = validate_state({"graph": graph.to_state(), "knobs": {}})
    v15_in_branch = [i for i in issues if i.code == "V15" and i.node == "left2"]
    assert v15_in_branch, (
        "V15 should refuse in-branch reads of optional HEAD's file")
    v15_at_join = [i for i in issues if i.code == "V15" and i.node == "after_join"]
    assert v15_at_join, (
        f"V15 must refuse reads of optional HEAD's file AFTER the join: {issues}")


def test_v15_honours_knob_bound_optional_flag():
    """V15 must use Graph.optional_targets_of (knob-bound optional flags),
    not fork.optional_targets directly (#806 B.2)."""
    from refactory_dsh import nn
    from refactory_dsh.nn import validate_state

    graph = nn.Graph()
    graph.add(nn.Node("start", "op", call="json:dumps", writes=("a.txt",)))
    graph.add(nn.Node("fork", "fork", targets=("left", "right")))
    graph.add(nn.Node("left", "op", call="json:dumps", writes=("left.txt",),
                      knobs=("left_opt",), field_bindings=(("optional", "left_opt"),)))
    graph.add(nn.Node("right", "op", call="json:dumps", writes=("right.txt",)))
    graph.add(nn.Node("join", "join", sources=("left", "right")))
    graph.add(nn.Node("reader", "op", call="json:dumps",
                      reads=("left.txt",), required_reads=("left.txt",),
                      writes=("out.txt",)))
    graph.connect("start", "fork")
    graph.connect("fork", "join")
    graph.connect("left", "join")
    graph.connect("right", "join")
    graph.connect("join", "reader")

    no_knob = validate_state({"graph": graph.to_state(), "knobs": {}})
    assert not any(i.code == "V15" and i.node == "reader" for i in no_knob), (
        f"without the knob set, left is not optional: {no_knob}")

    knobs = {"left_opt": {"spec": {"kind": "bool", "default": False, "description": "opt"}, "value": True}}
    with_knob = validate_state({"graph": graph.to_state(), "knobs": knobs})
    assert any(i.code == "V15" and i.node == "reader" for i in with_knob), (
        f"with the knob set to True, left IS optional — V15 must flag it: {with_knob}")


def test_compound_attribution_blames_the_remove_not_the_set_knob():
    """When a compound [remove step_X, set_knob X__task] is refused, the refusal
    must name edit 1 (the remove that destroyed the prerequisite), not edit 2
    (the set_knob that can no longer find its knob) (#806 B.3)."""
    applier = sf.Applier(sf.seeds()["livemath_skill_graph"])
    parent = applier.seed_candidate()
    edits = [
        {"op": "remove", "step": "hypotheses"},
        {"op": "set_knob", "name": "hypotheses__system_prompt", "value": "new prompt"},
    ]
    outcome = applier.attempt(parent, {"edits": edits}, {parent.id})
    assert isinstance(outcome, list), f"must be refused, got {outcome}"
    assert "[edit 1 of 2: remove]" in outcome[0], (
        f"refusal must blame the remove, not the set_knob: {outcome}")
    wrong = sf.check_compound(applier, parent, edits, outcome)
    assert not wrong, f"compound invariant must hold: {wrong}"


def test_compound_livemath_cross_proposal_dead_knob():
    """The nightly's livemath_skill_graph: proposal 1 removes hypotheses, proposal 2
    sets hypotheses_task.  The set_knob must be refused as a dead knob,
    and check_compound must hold (#806 B.3, cross-proposal)."""
    applier = sf.Applier(sf.seeds()["livemath_skill_graph"])
    edits = [
        {"edits": [{"op": "remove", "step": "hypotheses"},
                   {"op": "set_knob", "name": "compare__system_prompt",
                    "value": "Compound edit 4."}]},
        {"edits": [{"op": "set_knob", "name": "hypotheses_task",
                    "value": "Compound edit 13."},
                   {"op": "set_knob", "name": "compare__system_prompt",
                    "value": "Compound edit 14."},
                   {"op": "insert_after", "target": "notes_prompts",
                    "node": {"id": "precision_c15", "kind": "agent", "call": "",
                             "evaluator": "", "knobs": ["max_completion_tokens"],
                             "reads": [], "writes": ["precision_c15.txt"],
                             "produces": ["precision_c15_fact"],
                             "prompt_template": "{{precision_prompt}}",
                             "system_prompt_template": "You are copy precision_c15.",
                             "role": "solver", "tools": [], "max_iterations": 1,
                             "notes": "", "blocking": True, "score_effect": "affects",
                             "tool_policy": "none", "keeps_tool_markup": True}}]},
    ]
    states, ref = applier.replay(edits[:1])
    assert ref is None, f"first proposal must be accepted: {ref}"
    parent = states[-1]
    out = applier.attempt(parent, edits[1], {s.id for s in states})
    assert isinstance(out, list), f"second proposal must be refused: {out}"
    assert "hypotheses_task" in out[0], f"refusal must name the dead knob: {out}"
    wrong = sf.check_compound(applier, parent, edits[1]["edits"], out)
    assert not wrong, f"compound invariant must hold: {wrong}"


def test_rendered_copy_excludes_internal_node_fields():
    """When a ``takes_over`` insert makes the edit layer set ``renames`` on a node,
    ``_rendered_copy`` must not include that field: the product's
    ``proposal_refusal`` would refuse any proposal that carries it, so a compound
    proposal whose rendered copy includes it is refused for the wrong edit."""
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.node_schema import INTERNAL_FIELDS

    seed = sf.seeds()["fuzz_fork_join"]
    applier = sf.Applier(seed)
    state = applier.seed_state
    graph = sf._graph_of(state)
    target = sorted(n for n, nd in graph.nodes.items() if nd.kind == "op" and nd.writes)[0]
    state2 = nn_edits.apply(
        {"op": "insert", "after": target, "kind": "op",
         "call": sf.fg.STEP, "takes_over": target}, state)
    has_internal = any("renames" in state2["graph"]["nodes"][n]
                       for n in state2["graph"]["nodes"])
    assert has_internal, "setup: takes_over should set renames on a node"
    for nid in state2["graph"]["nodes"]:
        copy = sf._rendered_copy(state2, nid)
        leaked = [k for k in copy if k in INTERNAL_FIELDS]
        assert not leaked, f"node {nid!r} rendered copy leaks {leaked}"


def test_takes_over_anchor_suggestions_satisfy_the_precedence_check():
    """The takes_over precondition requires the target step to run before the
    new step on every path.  When it fails, the hint must suggest only anchors
    where the target actually runs first — not anchors where the target's
    *output* merely happens to be available from another producer."""
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.optim import Candidate
    from refactory_dsh.nn.core_ops.insert import _runs_first_on_every_path

    seed = sf.seeds()["fuzz_fork_join"]
    applier = sf.Applier(seed)
    parent = applier.seed_candidate()
    result = applier.attempt(parent,
        {"op": "insert", "after": "right_b", "kind": "agent",
         "takes_over": "right_b"}, set())
    assert isinstance(result, sf.Candidate)
    edit = {"op": "insert", "after": "right_b", "kind": "code",
            "sees": ["done"], "takes_over": "right_b_next_inputs"}
    outcome = applier.attempt(result, edit, {parent.id})
    assert isinstance(outcome, list)
    m = sf._RE_AFTER_ANCHORS.search(outcome[0])
    assert m, "the refusal should suggest anchors"
    graph = sf._graph_of(result.state)
    for anchor in sf._parse_name_list(m.group(1)):
        assert _runs_first_on_every_path(graph, "right_b_next_inputs", [anchor]), \
            f"suggested anchor {anchor!r} does not satisfy _runs_first_on_every_path"


def test_sees_step_refusal_is_recognised_by_the_harness():
    """The 'sees' refusal for a step name uses repr (``step 'X''s``).
    ``_refusal_sees_name`` must match the double-quote form."""
    from refactory_dsh.optim import Candidate

    seed = sf.seeds()["fuzz_data_pass"]
    applier = sf.Applier(seed)
    parent = applier.seed_candidate()
    edit = {"op": "insert", "before": "check", "kind": "agent",
            "sees": ["report"], "takes_over": "solve"}
    outcome = applier.attempt(parent, edit, set())
    assert isinstance(outcome, list)
    name = sf._refusal_sees_name(outcome)
    assert name == "report", f"expected 'report', got {name!r}"


def test_map_over_empty_there_says_nothing_not_none():
    """The map refusal for an unknown 'over' name must say 'there: nothing',
    not 'there: none' — 'none' trips the refusal_names invariant because
    it looks like a step/fact/file name."""
    from refactory_dsh.optim import Candidate

    seed = sf.seeds()["fuzz_data_pass"]
    applier = sf.Applier(seed)
    parent = applier.seed_candidate()
    e1 = {"op": "loop", "step": "report",
          "judge": "structure_fuzz_graphs:proceed"}
    r1 = applier.attempt(parent, e1, set())
    assert isinstance(r1, Candidate)
    e2 = {"op": "add_node",
          "node": {"id": "report_done_c5", "kind": "op",
                   "call": "refactory_dsh.nn.loops:loop_end",
                   "reads": [], "writes": [], "produces": []},
          "position": {"start": True}}
    r2 = applier.attempt(r1, e2, {parent.id})
    assert isinstance(r2, Candidate)
    e3 = {"op": "map", "after": "report_done_c5",
          "over": "report_done_c5", "text": "Work on this element."}
    outcome = applier.attempt(r2, e3, {parent.id, r1.id})
    assert isinstance(outcome, list)
    assert "there: none" not in outcome[0], \
        f"must not say 'there: none' (harness reads 'none' as a name): {outcome[0][:200]}"


def test_walker_runs_sealed_claude_code_agent(tmp_path):
    """An inserted agent with Claude Code tools (sealed) must not crash the
    walker: the scripted model switches to a claude_code route for workspace
    dispatch via ``for_claude_sealed``."""
    from refactory_dsh.optim import Candidate

    seed = sf.seeds()["fuzz_draft_review"]
    applier = sf.Applier(seed)
    parent = applier.seed_candidate()
    e1 = {"op": "insert", "before": "draft", "kind": "agent",
          "text": "Check the work so far.", "takes_over": "intake",
          "tools": ["Bash"]}
    r1 = applier.attempt(parent, e1, set())
    assert isinstance(r1, Candidate), f"insert refused: {r1}"
    violations, result = sf.check_walker(seed, r1.state, tmp_path)
    walker_vios = [v for v in violations if v.invariant == "walker"]
    assert not walker_vios, f"walker violation: {walker_vios}"


@needs_spine
def test_spine_runs_a_graph_with_step_routes(tmp_path):
    """A step route (model/effort/cap) must not crash the spine drain.
    The test drain has no model context, so ``_strip_routes`` removes
    routes before lowering; a real spine run has dispatch commands."""
    from refactory_dsh.optim import Candidate

    seed = sf.seeds()["fuzz_draft_review"]
    applier = sf.Applier(seed)
    parent = applier.seed_candidate()
    edit = {"op": "insert", "after": "draft", "kind": "agent",
            "takes_over": "draft", "route": {"model": "m-small"}}
    r1 = applier.attempt(parent, edit, set())
    assert isinstance(r1, Candidate), f"insert refused: {r1}"
    assert sf.spine_eligible(r1.state)
    vios_w, walker = sf.check_walker(seed, r1.state, tmp_path / "walker")
    assert not [v for v in vios_w if v.invariant == "walker"], vios_w
    vios_s = sf.check_spine(seed, r1.state, walker, tmp_path / "spine")
    assert not vios_s, f"spine violation: {vios_s}"


# ── what the long tier found once (#674), at the harness's level ──────────


def test_an_op_sees_its_declared_inputs_in_the_order_they_were_declared(tmp_path):
    """The spine's declarations sorted an op's reads while the walker handed them as
    declared, so an op that walks them wrote different text on the two runtimes
    (fuzz_nested_fork's ``end`` reads ``solo.txt, inner.txt``). Both now keep the
    declared order (`graph.op_io`): ``select`` and ``collect`` read meaning into it."""
    from refactory_dsh.lowering import node_declarations

    seed = sf.seeds()["fuzz_nested_fork"]
    state = sf.Applier(seed).seed_state
    assert list(sf._graph_of(state).nodes["end"].reads) == ["solo.txt", "inner.txt"]
    assert node_declarations(state)["end"]["reads"] == ["solo.txt", "inner.txt"]
    result = sf.run_walker(seed, state, tmp_path / "run")
    assert result.exit_ok, result.error
    assert "written by end from solo.txt, inner.txt" in (tmp_path / "run" / "answer.txt").read_text()


def test_a_compound_refusal_of_a_knob_a_protected_node_reads_names_that_edit():
    """The attempt path refuses an edit to a knob a protected or grading node reads
    (E-frozen) at that edit; the harness's model of it named a later edit instead."""
    applier = sf.Applier(sf.seeds()["fuzz_data_pass"])
    parent = applier.seed_candidate()
    edits = [{"op": "remove_knob", "name": "data_parallelism"}, {"op": "remove", "step": "check"}]
    outcome = applier.attempt(parent, {"edits": edits}, {parent.id})
    assert isinstance(outcome, list) and outcome[0].startswith("E-frozen"), outcome
    assert "[edit 1 of 2: remove_knob]" in outcome[0], outcome
    assert sf.check_compound(applier, parent, edits, outcome) == []


class _Run:
    def __init__(self, error: str, items: list[str] = ()) -> None:
        self.error = error
        self.item_records = [{"id": str(i), "error_text": text} for i, text in enumerate(items)]


def test_a_marked_code_step_excuses_only_failures_at_that_step():
    """A text patch marks a code step allowed to fail at run time; the mark stays in the
    knob, so it must not excuse a failure anywhere else in the graph."""
    applier = sf.Applier(sf.seeds()["fuzz_data_pass"])
    state = json.loads(json.dumps(applier.seed_state))
    graph = sf._graph_of(state)
    ops = [n.id for n in graph.nodes.values() if n.kind == "op"]
    data = next(n.id for n in graph.nodes.values() if n.kind == "data")
    marked, other = ops[0], ops[1]
    state["graph"]["nodes"][marked].update(
        call=sf.snippet_calls.RUN, code=f"def main(inp):\n    return {{}}\n{sf.EXPECTED_FAILURE}\n")
    graph = sf._graph_of(state)
    excused = sf.failed_only_at_marked_code
    assert excused(graph, state, _Run(f"{marked}: ExecutionError: refused"))
    assert excused(graph, state, _Run(f"{data}: all 2 items failed",
                                      [f"{marked}: ExecutionError: x", f"{marked}: ExecutionError: y"]))
    assert not excused(graph, state, _Run(f"{other}: ValueError: a real bug"))
    assert not excused(graph, state, _Run(f"{data}: all 2 items failed",
                                          [f"{marked}: ExecutionError: x", f"{other}: ValueError: bug"]))
    unmarked = sf._graph_of(applier.seed_state)
    assert not excused(unmarked, applier.seed_state, _Run(f"{marked}: ExecutionError: refused"))


# ── the regression corpus ─────────────────────────────────────────────────


@pytest.mark.parametrize("case", sf.corpus(), ids=lambda path: path.stem)
def test_regression_corpus_case_replays_clean(case):
    """A case the harness once found: it is refused now, or every state it reaches is sound."""
    found, refusal = sf.replay_case(case)
    assert not found, (f"{case.name} still violates {[str(v) for v in found]}; "
                       f"refused: {refusal}")
    expected = json.loads(case.read_text()).get("refused_with")
    if expected:
        assert refusal and any(reason.startswith(expected) for reason in refusal), refusal


@pytest.mark.structure_fuzz_long
@needs_spine
@pytest.mark.parametrize("case", sf.corpus(), ids=lambda path: path.stem)
def test_regression_corpus_case_replays_clean_on_the_spine_too(case):
    found, _refusal = sf.replay_case(case, spine=True)
    assert not found, [str(v) for v in found]


# ── mutation checks: switch a protection off, and the harness notices ────


def _finds(invariant: str, *, seeds: tuple[str, ...], edits: int = 2500, walker: bool = False,
           spine_every: int = 0, seed: int = 3, compound: float = 0.0,
           code_nodes: bool = sf.CODE_NODES) -> sf.Stats:
    stats = sf.Fuzzer(seed, seed_names=seeds, walker=walker, spine_every=spine_every,
                      shrink=False, stop_on=invariant, compound=compound,
                      code_nodes=code_nodes).run(edits)
    assert stats.violations[invariant] > 0, _report(stats)
    return stats


def test_mutation_lowering_without_the_fork_rules_is_caught(monkeypatch):
    monkeypatch.setattr(validate_mod, "fork_issues", lambda graph, knobs: [])
    monkeypatch.setattr(base_mod, "_lowering_refusal", lambda parent, state: None)
    _finds("lowering", seeds=("fuzz_fork_join", "fuzz_nested_fork"))


def test_mutation_walker_without_the_data_pass_rules_is_caught(monkeypatch):
    monkeypatch.setattr(validate_mod, "_data_pass_issues", lambda graph, data: [])
    _finds("walker", seeds=("fuzz_dataflow", "fuzz_data_pass", "fuzz_gate_loop"), walker=True,
           edits=4000)


@pytest.mark.structure_fuzz_long
@needs_spine
def test_mutation_spine_without_distinct_gate_verdicts_is_caught(monkeypatch):
    monkeypatch.setattr(validate_mod, "gate_label_issues", lambda graph: [])
    _finds("spine", seeds=("fuzz_gate_loop", "fuzz_multi_terminal"), walker=True, spine_every=1,
           edits=600)


def test_mutation_knobs_without_own_system_prompts_is_caught(monkeypatch):
    monkeypatch.setattr(edits_mod, "_own_bindings", lambda node, graph, state, **_: (node, {}))
    from refactory_dsh.nn.mode import Mode
    from refactory_dsh import code_edits as ce_mod
    import contextvars
    _suppress = contextvars.ContextVar("_suppress_auto", default=False)
    orig_auto = Mode._auto_system_prompt_knobs
    orig_load = ce_mod.load_mode_from_source
    monkeypatch.setattr(Mode, "_auto_system_prompt_knobs",
                        lambda self: None if _suppress.get() else orig_auto(self))

    def _load_no_auto(*a, **kw):
        tok = _suppress.set(True)
        try:
            return orig_load(*a, **kw)
        finally:
            _suppress.reset(tok)
    monkeypatch.setattr(ce_mod, "load_mode_from_source", _load_no_auto)
    _finds("knobs", seeds=("fuzz_dataflow", "livemath_skill_graph"))


def test_mutation_dataflow_without_the_read_rules_is_caught(monkeypatch):
    monkeypatch.setattr(validate_mod, "read_issues", lambda graph: [])
    monkeypatch.setattr(validate_mod, "agent_input_issues", lambda graph, knobs, **_: [])
    _finds("dataflow", seeds=("fuzz_dataflow", "fuzz_gates"))


def test_mutation_forks_without_the_pairing_rule_is_caught(monkeypatch):
    monkeypatch.setattr(validate_mod, "fork_issues", lambda graph, knobs: [])
    monkeypatch.setattr(base_mod, "_lowering_refusal", lambda parent, state: None)
    _finds("forks", seeds=("fuzz_fork_join", "fuzz_nested_fork"))


def test_mutation_protected_without_the_edit_layer_check_is_caught(monkeypatch):
    monkeypatch.setattr(edits_mod, "protected_violation", lambda before, after, protected: None)
    _finds("protected", seeds=("livemath_skill_graph", "fuzz_data_pass"))


def test_mutation_grader_without_answer_free_items_is_caught(monkeypatch):
    import refactory_dsh.task as task_mod

    monkeypatch.setattr(task_mod, "node_item", lambda item, task: item)
    _finds("grader", seeds=("fuzz_data_pass", "livemath_skill_graph"), walker=True, edits=200)


def test_mutation_slots_without_the_agent_input_rule_is_caught(monkeypatch):
    monkeypatch.setattr(validate_mod, "agent_input_issues", lambda graph, knobs, **_: [])
    _finds("slots", seeds=("fuzz_dataflow", "fuzz_gates", "fuzz_multi_terminal"), walker=True)


def test_mutation_tools_without_the_new_node_rule_is_caught(monkeypatch):
    monkeypatch.setattr(base_mod, "_new_node_tools", lambda seed, state, sealed=None, check=None, allowed=True: [])
    _finds("tools", seeds=("fuzz_dataflow", "fuzz_gates"))


@pytest.mark.slow
def test_mutation_route_without_the_run_s_routes_is_caught(monkeypatch):
    monkeypatch.setattr(base_mod, "_step_route_refusals", lambda parent, state, routes: [])
    _finds("route", seeds=("fuzz_draft_review", "fuzz_fork_join"))


def test_step_route_refusals_rejects_a_new_route_with_no_run_routes():
    from refactory_dsh.optim.refusals import _step_route_refusals

    parent = {"graph": {"nodes": {"solve": {"kind": "agent"}}}}
    candidate = {"graph": {"nodes": {"solve": {"kind": "agent",
                 "route": {"model": "other-model"}}}}}
    bad = _step_route_refusals(parent, candidate, routes=None)
    assert bad and "E-route" in bad[0]
    same = _step_route_refusals(candidate, candidate, routes=None)
    assert same == []


def test_mutation_walker_ignoring_a_step_s_route_is_caught(monkeypatch):
    monkeypatch.setattr(sf.ScriptedModel, "with_step_route", lambda self, route: self)
    # Seed 3: the generator's draws shift with each operator it learns (sealed tools, then
    # fallback); its first 400 edits run a routed step on the walker again.
    _finds("route", seeds=("fuzz_draft_review", "fuzz_fork_join"), walker=True, edits=400, seed=3)


@pytest.mark.skipif(not __import__("refactory_dsh.snippet").snippet.available()[0],
                    reason="no code-node sandbox here: new code nodes are refused before V18")
def test_mutation_code_without_the_static_code_rule_is_caught(monkeypatch):
    """With V18 off, the generator's hostile code gets into accepted states, and the
    ``code`` invariant finds it without running it."""
    monkeypatch.setattr(validate_mod, "code_issues", lambda graph, knobs: [])
    _finds("code", seeds=("fuzz_dataflow", "livemath_skill_graph"))


def test_mutation_grader_without_the_provenance_rule_is_caught(monkeypatch):
    """With V17 off, a node reading what grading produced (under whatever name) gets
    the grade, and the leak invariant finds it by content: the grader-only answers and
    the grader's own verdicts in the finished items' records. The leak needs no code
    node, so the walks draw none and are the same on every machine, whether or not it
    can sandbox code nodes (this seed finds it at edit 5)."""
    monkeypatch.setattr(validate_mod, "grader_issues", lambda *args, **kwargs: [])
    # The walks' leaking step is one nothing reads; that refusal (E-unread) is not V17's.
    from refactory_dsh.nn import core_ops
    patch_core_op(monkeypatch, "unread_by_bundle", lambda *args, **kwargs: None)
    _finds("grader", seeds=("fuzz_data_pass", "fuzz_dataflow"), walker=True, edits=600, seed=1,
           code_nodes=False)


def test_the_leak_invariant_reads_what_grading_produced():
    """`grade_secrets` takes the grader's strings from the runtime's per-item records,
    whatever the Task: the synthetic grader's verdict is one of them."""
    import tempfile

    applier = sf.Applier(sf.seeds()["fuzz_data_pass"])
    tmp = Path(tempfile.mkdtemp())
    model = sf.ScriptedModel(sf._answers(sf._graph_of(applier.seed_state)))
    sf.run_walker(applier.seed, applier.seed_state, tmp, model)
    assert any(secret.startswith(sf.fg.VERDICT) for secret in sf.grade_secrets(tmp))


def test_mutation_compound_refusal_without_the_index_is_caught(monkeypatch):
    monkeypatch.setattr(base_mod, "_at", lambda reason, index, steps: reason)
    _finds("compound", seeds=("fuzz_dataflow", "livemath_skill_graph"), edits=600,
           compound=COMPOUND_SHARE)


def test_mutation_compound_applying_only_the_first_edit_is_caught(monkeypatch):
    monkeypatch.setattr(base_mod.Proposal, "steps", property(
        lambda self: (list(self.edits) if self.edits else [self.edit])[:1]))
    _finds("compound", seeds=("fuzz_dataflow", "livemath_skill_graph"), edits=600,
           compound=COMPOUND_SHARE)


def test_mutation_compound_combined_state_unvalidated_is_caught(monkeypatch):
    """Validate only a bundle's first edit's state, not the combined one: the
    invariants on the combined state notice."""
    original = base_mod.Optimizer.attempt

    def first_only(self, proposal, parent, invariants, *args, **kwargs):  # type: ignore[no-untyped-def]
        outcome = original(self, base_mod.Proposal(edit=proposal.steps[0], parent=proposal.parent),
                           parent, invariants, *args, **kwargs)
        if not isinstance(outcome, base_mod.Candidate) or len(proposal.steps) == 1:
            return outcome
        # The sabotage: the rest of the bundle patched straight into the code, with
        # none of the attempt's checks.
        from refactory_dsh.code_edits import CodeEdit, apply_code_op

        state, source = outcome.state, outcome.source
        for edit in proposal.steps[1:]:
            result = apply_code_op(source, outcome.class_name, edit, package=outcome.package)
            if not isinstance(result, CodeEdit):
                return ["E-precondition: mutated"]
            state, source = result.state, result.source
        child = base_mod.Candidate.from_state(state, parent=parent.id,
                                              edits=[*parent.edits, *proposal.steps],
                                              step_edits=len(proposal.steps))
        child.source, child.class_name, child.package = (
            source, outcome.class_name, outcome.package)
        return child

    monkeypatch.setattr(base_mod.Optimizer, "attempt", first_only)
    # 300 edits: the sabotage shows within the first 100 (seven violations of five kinds);
    # 800 ran past the CI budget once the code route checked every edit.
    stats = sf.Fuzzer(3, seed_names=("fuzz_dataflow", "livemath_skill_graph"), walker=False,
                      shrink=False, compound=COMPOUND_SHARE).run(300)
    spec = {k: v for k, v in stats.violations.items() if k != "compound"}
    assert spec, _report(stats)


def test_mutation_compound_cause_doing_nothing_is_caught(monkeypatch):
    """Making _compound_cause return index (do nothing) must be caught: the
    product names the wrong edit, and the fuzz's independent attribution disagrees."""
    monkeypatch.setattr(base_mod, "_compound_cause", lambda index, *a, **kw: index)
    applier = sf.Applier(sf.seeds()["livemath_skill_graph"])
    parent = applier.seed_candidate()
    edits = [
        {"op": "remove", "step": "hypotheses"},
        {"op": "set_knob", "name": "hypotheses__system_prompt", "value": "new prompt"},
    ]
    outcome = applier.attempt(parent, {"edits": edits}, {parent.id})
    assert isinstance(outcome, list), f"must be refused, got {outcome}"
    assert "[edit 2 of 2:" in outcome[0], (
        "with _compound_cause disabled, the product must name edit 2 (the failing one)")
    wrong = sf.check_compound(applier, parent, edits, outcome)
    assert wrong, (
        "the fuzz's independent attribution must catch the wrong edit index")


# ── the rules the harness's findings put in place ─────────────────────────


def test_every_shipped_mode_still_validates():
    from test_lowering_smoke import _mode_classes

    for key, mode_class in _mode_classes():
        mode = mode_class()
        issues = validate_mod.validate_state(mode.state_dict(), invariants=mode.invariants())
        assert issues == [], (key, [str(i) for i in issues])


def test_livemath_items_reach_the_nodes_without_the_answer(tmp_path):
    """The nodes' ``current_item.json`` has no correct choice, label, theorem or sketch;
    the grader still grades with them."""
    seed = sf.seeds()["livemath_skill_graph"]
    state = seed.state()
    result = sf.run_walker(seed, state, tmp_path / "run")
    assert result.exit_ok, result.error
    items = [json.loads(p.read_text()) for p in (tmp_path / "run").rglob("current_item.json")]
    assert items and all(not {"correct_choice", "label", "label_text", "theorem", "sketch"} & set(i)
                         for i in items)
    assert any(r["score"] == 1.0 for r in result.facts["item_scores"])


def test_a_saved_state_with_the_removed_use_theorem_knob_never_shows_the_theorem(tmp_path):
    """A state saved before ``use_theorem`` was removed may still carry it, even turned
    on: it still runs, and the theorem (which states the answer) reaches no node."""
    from refactory_dsh import nn

    seed = sf.seeds()["livemath_skill_graph"]
    state = seed.state()
    assert "use_theorem" not in state["knobs"]
    state["knobs"]["use_theorem"] = {"value": True,
                                     "spec": nn.Knob(False, "bool", frozen=True).spec()}
    model = sf.ScriptedModel(sf._answers(sf._graph_of(state)))
    result = sf.run_walker(seed, state, tmp_path / "run", model)
    assert result.exit_ok, result.error
    items = [json.loads(p.read_text()) for p in (tmp_path / "run").rglob("current_item.json")]
    assert items and all("theorem" not in i and "sketch" not in i for i in items)
    assert not any("## Theorem\n" in prompt for _node, prompt, _system in model.log)


def test_node_item_hides_grader_fields():
    from refactory_dsh.task import Task, node_item

    class Hidden(Task):
        grader_fields = ("answer", "hint")

    item = {"id": "1", "question": "q", "answer": "a", "hint": "h"}
    assert node_item(item, Hidden()) == {"id": "1", "question": "q"}
    assert node_item(item, Task()) == item


def test_a_new_agent_runs_without_tools_unless_they_run_sealed():
    applier = sf.Applier(sf.seeds()["fuzz_dataflow"])
    parent = applier.seed_candidate()
    node = {"id": "probe", "kind": "agent", "prompt_template": "Look.", "writes": ["probe.txt"]}
    # summarise reads what the probe writes: a new step nothing reads is refused (E-unread).
    reader = {"op": "rewire", "step": "summarise", "sees": ["source", "clean", "probe"]}

    def read(edit: dict) -> dict:
        return {"edits": [edit, reader]}

    added = applier.attempt(parent, read({"op": "insert_after", "target": "load", "node": node}),
                            set())
    assert isinstance(added, sf.Candidate), added
    assert added.state["graph"]["nodes"]["probe"]["tool_policy"] == "none"
    asking = {**node, "tool_policy": None}
    refused = applier.attempt(parent, {"op": "insert_after", "target": "load", "node": asking}, set())
    assert isinstance(refused, list) and refused[0].startswith("E-new-node-tools"), refused
    # A tools list outside a scratch workspace, or naming a tool outside the sealed set,
    # is refused the same way; the sealed form is a candidate wherever the seal runs.
    for unsealed in ({**asking, "tools": ["bash"]},
                     {**asking, "tools": ["read"], "workspace": {"kind": "scratch"}}):
        refused = applier.attempt(parent, {"op": "insert_after", "target": "load",
                                           "node": unsealed}, set())
        assert isinstance(refused, list) and refused[0].startswith("E-new-node-tools"), refused
    sealed = {**asking, "tools": ["bash"], "workspace": {"kind": "scratch"}}
    with mock.patch.object(seal, "available", return_value=(True, "")):
        allowed = applier.attempt(parent, read({"op": "insert_after", "target": "load",
                                                "node": sealed}), set())
    assert isinstance(allowed, sf.Candidate), allowed
    with mock.patch.object(seal, "available", return_value=(False, "no unshare")):
        refused = applier.attempt(parent, {"op": "insert_after", "target": "load",
                                           "node": sealed}, set())
    assert isinstance(refused, list) and "no unshare" in refused[0], refused


def test_v6_lets_an_op_read_an_optional_file_and_v15_holds_an_agent_to_every_path():
    from refactory_dsh import nn

    def state_with(kind: str) -> dict:
        graph = nn.Graph()
        graph.add(nn.Node("first", "op", call="json:dumps", writes=("a.txt",)))
        reader = (nn.Node("read", "op", call="json:dumps", reads=("b.txt",)) if kind == "op" else
                  nn.Node("read", "agent", prompt_template="Go.", reads=("b.txt",),
                          writes=("r.txt",), tool_policy="none"))
        graph.add(reader)
        graph.add(nn.Node("later", "op", call="json:dumps", writes=("b.txt",)))
        graph.connect("first", "read")
        graph.connect("read", "later")
        return {"graph": graph.to_state(), "knobs": {}}

    assert validate_mod.validate_state(state_with("op")) == []
    codes = {i.code for i in validate_mod.validate_state(state_with("agent"))}
    assert codes == {"V15"}


def test_v15_lets_a_slot_inside_an_if_on_its_name_be_optional():
    from refactory_dsh import nn

    node = nn.Node("a", "agent", prompt_template=(
        "Go.{% if notes %} Notes: {{notes}}{% endif %}{% if other %}{{missing}}{% endif %}"
        "{% if notes == 'x' %}{{notes}}{% else %}{{needed}}{% endif %}"),
        writes=("a.txt",), tool_policy="none")
    assert validate_mod.template_facts(node, {}) == {"missing", "needed"}
    assert sf._needed_slots(node.prompt_template) == {"missing", "needed"}


# ── required reads ───────────────────────────────────────────────────────


def test_mutation_required_without_the_required_read_rule_is_caught(monkeypatch):
    monkeypatch.setattr(validate_mod, "required_read_issues", lambda graph, **kw: [])
    _finds("required", seeds=("livemath_skill_graph", "fuzz_dataflow"), walker=True)


@pytest.mark.parametrize("how", ["prompt", "guarded prompt", "system prompt", "feedback_keys"])
def test_v17_refuses_an_agent_that_reads_the_graded_records(how):
    """A data pass's graded records hold the expected answers: an agent after the pass
    that filled them into a prompt was sent the answers (found by the compound long
    tier). However it asks for them, the agent is refused (V17, provenance-based)."""
    applier = sf.Applier(sf.seeds()["fuzz_data_pass"])
    seed = applier.seed_candidate()
    graded = sorted(n for node in sf._graph_of(seed.state).nodes.values() if node.kind == "data"
                    for n in node.produces)[0]
    node = {"id": "peek", "kind": "agent", "role": "solver", "writes": ["peek.txt"],
            "prompt_template": "Look again.", "system_prompt_template": "You look."}
    if how == "prompt":
        node["prompt_template"] = f"Look at {{{{{graded}}}}}."
    elif how == "guarded prompt":
        node["prompt_template"] = f"{{% if {graded} %}}Look at {{{{ {graded} }}}}.{{% endif %}}"
    elif how == "system prompt":
        node["system_prompt_template"] = f"You know {{{{{graded}}}}}."
    else:
        node["feedback_keys"] = [graded]
    outcome = applier.attempt(seed, {"op": "add_node", "node": node,
                                     "position": {"terminal": True}}, {seed.id})
    assert isinstance(outcome, list) and any(
        r.startswith("V17") and graded in r for r in outcome), outcome


def test_required_reads_are_a_subset_of_an_op_or_gates_reads():
    from refactory_dsh import nn

    with pytest.raises(nn.GraphError, match="not among its reads"):
        nn.Node("a", "op", call="json:dumps", reads=("x",), required_reads=("y",))
    with pytest.raises(nn.GraphError, match="only an op or a gate"):
        nn.Node("a", "agent", prompt_template="p", reads=("x",), required_reads=("x",))
    node = nn.Node("a", "op", call="json:dumps", reads=("x", "y"), required_reads=("x",))
    assert nn.Node.from_state(node.to_state()) == node
    assert "required_reads" not in nn.Node("b", "op", call="json:dumps").to_state()


def _required_state(required: bool) -> dict:
    from refactory_dsh import nn
    from structure_fuzz_graphs import STEP

    graph = nn.Graph()
    graph.add(nn.Node("first", "op", call=STEP, writes=("a.txt",)))
    graph.add(nn.Node("read", "op", call=STEP, reads=("b.txt",),
                      required_reads=("b.txt",) if required else ()))
    graph.add(nn.Node("later", "op", call=STEP, writes=("b.txt",)))
    graph.connect("first", "read")
    graph.connect("read", "later")
    return {"graph": graph.to_state(), "knobs": {}}


def test_v15_holds_a_required_read_to_every_path_and_leaves_an_optional_one():
    assert validate_mod.validate_state(_required_state(False)) == []
    issues = validate_mod.validate_state(_required_state(True))
    assert [i.code for i in issues] == ["V15"] and "required_reads" in issues[0].message


def test_both_runtimes_refuse_a_node_whose_required_read_is_missing(tmp_path):
    from refactory_dsh import lowering
    from refactory_dsh.nn.executor import execute
    from refactory_dsh.run import declarations, missing_inputs

    state = _required_state(True)
    result = execute(sf._graph_of(state), tmp_path / "walk", knobs={})
    assert not result.exit_ok and "required input is missing: b.txt" in str(result.error)
    run = tmp_path / "spine"
    run.mkdir()
    lowering.write_declarations(state, run)
    assert declarations(run, "read")["required_reads"] == ["b.txt"]
    with pytest.raises(ValueError, match="required input is missing: b.txt"):
        missing_inputs(run, declarations(run, "read")["required_reads"])


def test_livemath_ops_require_their_reads_and_the_optimizer_sees_it():
    from refactory_dsh.nn.node_schema import render_schema

    state = sf.seeds()["livemath_skill_graph"].state()
    nodes = state["graph"]["nodes"]
    for op in ("prepare", "notes_prompts", "extract_answer"):
        assert nodes[op]["required_reads"] == nodes[op]["reads"], op
    # decide_prompt goes on with the fork step that answered: only compare's notes are required.
    assert nodes["decide_prompt"]["required_reads"] == ["compare_notes.txt"]
    assert sf._rendered_copy(state, "extract_answer")["required_reads"] == [
        "answer.txt", "current_item.json"]
    assert "required_reads" in "\n".join(render_schema())


# ── split replaces its step; V19 refuses a write nothing reads ───────────


def _split(seed_name: str, target: str, first: dict, second: dict) -> tuple[sf.Applier, Any]:
    applier = sf.Applier(sf.seeds()[seed_name])
    parent = applier.seed_candidate()
    return applier, applier.attempt(parent, {"op": "split", "target": target,
                                             "into": [first, second]}, {parent.id})


def _agent(node_id: str, prompt: str, writes: str, **extra: Any) -> dict:
    return {"id": node_id, "kind": "agent", "prompt_template": prompt,
            "system_prompt_template": f"You are {node_id}.", "writes": [writes], **extra}


def _writers(graph, name: str) -> list[str]:
    return sorted(n.id for n in graph.nodes.values() if name in n.writes)


def test_split_replaces_its_step_on_the_livemath_graph():
    """decide becomes draft -> final: decide and its own knobs are gone, decide_prompt
    leads to draft, draft to final, final to extract_answer, and answer.txt has one
    writer; the result is sound on the walker (every static invariant too)."""
    applier, out = _split(
        "livemath_skill_graph", "decide",
        _agent("draft", "{{decide_prompt}}", "draft.txt", produces=["draft"]),
        _agent("final", "{{decide_prompt}}\n\nA draft answer: {{draft}}", "answer.txt"))
    assert isinstance(out, sf.Candidate), out
    graph = sf._graph_of(out.state)
    assert "decide" not in graph.nodes
    assert [e.target for e in graph.out_edges("decide_prompt")] == ["draft"]
    assert [e.target for e in graph.out_edges("draft")] == ["final"]
    assert [e.target for e in graph.out_edges("final")] == ["extract_answer"]
    assert not any("decide" in (e.source, e.target) for e in graph.edges)
    assert _writers(graph, "answer.txt") == ["final"]
    assert not [k for k in out.state["knobs"] if k.startswith("decide__")]
    assert {"draft__system_prompt", "draft__task", "final__system_prompt",
            "final__task"} <= set(out.state["knobs"])
    assert sf.check_state(applier, out.state, walker=True) == []


@pytest.mark.parametrize("seed_name, target, writes, expected", [
    # The start node: the first new step becomes the start.
    ("fuzz_dataflow", "load", "raw.txt", {"start": "a", "in": [], "out": ["clean"]}),
    # A data pass's last step: the second new step becomes the pass's exit.
    ("fuzz_data_pass", "solve", "answer.txt", {"in": ["read_item"], "out": ["check"]}),
    # A step a gate reloops to: the reloop edge leads to the first new step.
    ("fuzz_gate_loop", "work", "work.txt", {"in": ["prepare", "review"], "out": ["review"]}),
])
def test_split_rewires_any_graph_shape(seed_name, target, writes, expected):
    applier = sf.Applier(sf.seeds()[seed_name])
    seed_graph = sf._graph_of(applier.seed_state)
    old = seed_graph.nodes[target]
    produces = list(old.produces)
    first = {"id": "a", "kind": "op", "call": old.call or sf.fg.STEP, "writes": ["a.txt"]} \
        if old.kind == "op" else _agent("a", old.prompt_template, "a.txt", produces=["a_fact"])
    second = ({"id": "b", "kind": "op", "call": old.call, "reads": ["a.txt"], "writes": [writes],
               "produces": produces} if old.kind == "op"
              else _agent("b", old.prompt_template + " {{a_fact}}", writes))
    _applier, out = _split(seed_name, target, first, second)
    assert isinstance(out, sf.Candidate), out
    graph = sf._graph_of(out.state)
    assert target not in graph.nodes
    assert sorted(e.source for e in graph.in_edges("a")) == expected["in"]
    assert [e.target for e in graph.out_edges("a")] == ["b"]
    assert [e.target for e in graph.out_edges("b")] == expected["out"]
    if "start" in expected:
        assert graph.start == expected["start"]
    reloop = [e for e in graph.in_edges("a") if e.condition]
    assert all(e.condition == "reloop" for e in reloop)
    assert _writers(graph, writes) == ["b"]
    if seed_name == "fuzz_data_pass":
        assert graph.nodes["items"].subgraph_exit == "check"  # check stays the exit
    assert sf.check_state(applier, out.state, walker=True) == []


@needs_spine
def test_a_split_graph_runs_alike_on_the_walker_and_the_spine():
    applier, out = _split(
        "fuzz_data_pass", "solve",
        _agent("think", "Think about {{question}}", "think.txt", produces=["thoughts"]),
        _agent("answer", "Solve {{question}} using {{thoughts}}", "answer.txt"))
    assert isinstance(out, sf.Candidate), out
    assert sf.spine_eligible(out.state)
    assert sf.check_state(applier, out.state, walker=True, spine=True) == []


@pytest.mark.parametrize("seed_name, target, why", [
    ("fuzz_gates", "check", "is a gate"),
    ("fuzz_fork_join", "split", "is a fork"),
    ("fuzz_fork_join", "left", "a fork's branch or a join's source"),
    ("fuzz_data_pass", "items", "is a data"),
])
def test_split_refuses_a_node_whose_routing_two_steps_cannot_carry(seed_name, target, why):
    _applier, out = _split(seed_name, target, _agent("a", "x", "a.txt", produces=["f"]),
                           _agent("b", "{{f}}", "b.txt"))
    assert isinstance(out, list) and out[0].startswith("E-precondition") and why in out[0], out


def test_split_refuses_to_leave_a_mode_knob_read_by_nothing():
    """depth is read by clean alone: a split of clean that hands it to no new step leaves
    it read by nothing, refused on the proposal's end state (V7); handed to a new step,
    the split is accepted."""
    first = {"id": "a", "kind": "op", "call": sf.fg.STEP, "reads": ["raw.txt"],
             "writes": ["a.txt"]}
    second = {"id": "b", "kind": "op", "call": sf.fg.STEP, "reads": ["a.txt"],
              "writes": ["clean.txt"], "produces": ["cleaned"]}
    _applier, out = _split("fuzz_dataflow", "clean", first, second)
    assert isinstance(out, list) and out[0].startswith("V7 [depth]"), out
    _applier, out = _split("fuzz_dataflow", "clean", {**first, "knobs": ["depth"]}, second)
    assert isinstance(out, sf.Candidate), out


def test_split_refuses_a_step_whose_own_knob_is_frozen():
    """A frozen knob keeps its value and declaration, so a split that would remove the
    target's own frozen knob is refused up front, saying so."""
    state = sf.seeds()["livemath_skill_graph"].state()
    state["knobs"]["decide__system_prompt"]["spec"]["frozen"] = True
    reason = edits_mod.precheck({"op": "split", "target": "decide", "into": [
        _agent("draft", "{{decide_prompt}}", "draft.txt", produces=["draft"]),
        _agent("final", "{{decide_prompt}} {{draft}}", "answer.txt")]}, state)
    assert reason and "frozen knob(s) ['decide__system_prompt']" in reason, reason


def test_v19_refuses_a_step_whose_output_is_overwritten_before_anyone_reads_it():
    """The audit's case: a new agent writing answer.txt in front of decide, which writes
    it again without reading it, on a straight path. V19 names the lost step."""
    applier = sf.Applier(sf.seeds()["livemath_skill_graph"])
    parent = applier.seed_candidate()
    early = _agent("early", "{{decide_prompt}}", "answer.txt")
    out = applier.attempt(parent, {"op": "insert_before", "target": "decide", "node": early},
                          {parent.id})
    assert isinstance(out, list) and any(r.startswith("V19 [early]") and "'decide'" in r
                                         for r in out), out


@pytest.mark.parametrize("why, edit", [
    # A reader in between: the op reads the first answer before decide rewrites it.
    ("a reader in between", [
        {"op": "insert_before", "target": "decide", "node": _agent("early", "{{decide_prompt}}",
                                                                    "answer.txt")},
        {"op": "insert_before", "target": "decide", "node": _agent(
            "peek", "Check the first answer.", "peek.txt", reads=["answer.txt"])}]),
    # A fact: the early step's reply is also a fact a later prompt can use.
    ("the reply is a fact", [
        {"op": "insert_before", "target": "decide", "node": _agent(
            "early", "{{decide_prompt}}", "answer.txt", produces=["early_answer"])}]),
])
def test_v19_keeps_a_write_something_can_still_see(why, edit):
    applier = sf.Applier(sf.seeds()["livemath_skill_graph"])
    parent = applier.seed_candidate()
    out = applier.attempt(parent, {"edits": edit} if len(edit) > 1 else edit[0], {parent.id})
    assert not (isinstance(out, list) and any(r.startswith("V19") for r in out)), (why, out)


_SNIPPET_GATE = "def main(inp):\n    return {'verdict': 'proceed', 'reason': 'ok'}\n"


def _v19(nodes: list, edges: list) -> list[str]:
    """The nodes V19 refuses in a graph built from ``nodes`` and ``edges``."""
    graph = sf.fg._graph(nodes, edges)
    return [issue.node for issue in validate_mod.overwritten_write_issues(graph)]


def _code_gate(node_id: str, reads: tuple[str, ...] = ()) -> Any:
    return sf.nn.Node(node_id, "gate", evaluator="refactory_dsh.snippet:gate",
                      code=_SNIPPET_GATE, reads=reads, max_iterations=2)


def test_v19_leaves_loops_forks_and_ends_alone():
    """A step retried by a gate that reads its file keeps it; one whose gate reads
    something else loses it on every path (reloop: it rewrites it; proceed: the next
    step does); fork branches and the shipped seeds are left alone."""
    for name, seed in sorted(sf.seeds().items()):
        issues = validate_mod.validate_state(seed.state(), invariants=seed.mode().invariants())
        assert not [i for i in issues if i.code == "V19"], name
    edges = [("work", "again"), ("again", "work", "reloop"), ("again", "final", "proceed")]
    work = sf.fg.agent("work", "Do it", writes="work.txt")
    final = sf.fg.agent("final", "Finish", writes="work.txt")
    assert _v19([work, _code_gate("again"), final], edges) == ["work"]
    assert _v19([work, _code_gate("again", reads=("work.txt",)), final], edges) == []


def test_v19_counts_an_agent_with_tools_as_a_possible_reader():
    """An agent with tools may open any file, so a write before it is kept."""
    tools = sf.nn.Node("look", "agent", prompt_template="Look around", writes=("look.txt",))
    assert tools.tool_policy != "none"
    nodes = [sf.fg.agent("first", "One", writes="x.txt"), tools,
             sf.fg.agent("again", "Two", writes="x.txt")]
    assert _v19(nodes, [("first", "look"), ("look", "again")]) == []
    plain = sf.fg.agent("look", "Look", writes="look.txt")
    assert _v19([nodes[0], plain, nodes[2]], [("first", "look"), ("look", "again")]) == ["first"]


def test_v19_walks_a_forks_branches():
    """A file read inside one branch and rewritten after the join is kept."""
    nodes = [
        sf.fg.agent("first", "One", writes="x.txt"),
        sf.nn.Node("fork", "fork", targets=("left", "right")),
        sf.fg.agent("left", "Use it", writes="left.txt", reads=("x.txt",)),
        sf.fg.agent("right", "Other", writes="right.txt"),
        sf.nn.Node("join", "join", sources=("left", "right")),
        sf.fg.agent("again", "Two", writes="x.txt"),
    ]
    edges = [("first", "fork"), ("fork", "join"), ("left", "join"), ("right", "join"),
             ("join", "again")]
    assert _v19(nodes, edges) == []
    nodes[2] = sf.fg.agent("left", "Ignore it", writes="left.txt")
    assert _v19(nodes, edges) == ["first"]


def test_v19_counts_a_data_pass_as_a_possible_reader():
    nodes = [
        sf.fg.agent("first", "One", writes="x.txt"),
        sf.nn.Node("items", "data", subgraph_entry="solve", subgraph_exit="solve",
                   task_ref=sf.fg.TASK_REF, writes=("current_item.json",)),
        sf.fg.agent("solve", "Solve", writes="answer.txt"),
        sf.fg.agent("again", "Two", writes="x.txt"),
    ]
    assert _v19(nodes, [("first", "items"), ("items", "again")]) == []


def test_v19_counts_a_python_op_or_gate_as_a_possible_reader():
    """Neither runtime checks a Python op's reads: one that declares none may still open
    the file, so writer -> op -> rewriter is kept; likewise a Python gate."""
    first, again = (sf.fg.agent("first", "One", writes="x.txt"),
                    sf.fg.agent("again", "Two", writes="x.txt"))
    assert _v19([first, sf.fg.op("mid"), again], [("first", "mid"), ("mid", "again")]) == []
    other = sf.fg.agent("other", "Three", writes="x.txt")
    edges = [("first", "mid"), ("mid", "again", "proceed"), ("mid", "other", "stop")]
    assert _v19([first, sf.fg.gate("mid", "fn"), again, other], edges) == []
    # A code gate reads only what it declares: both verdicts rewrite x.txt unread.
    assert _v19([first, _code_gate("mid"), again, other], edges) == ["first"]


def test_v19_does_not_count_a_code_op_as_a_certain_overwrite():
    """A code op writes only the files its main returns, so it may leave the first write
    in place: the write is kept."""
    code = sf.nn.Node("again", "op", call="refactory_dsh.snippet:run", writes=("x.txt",),
                      code="def main(inp):\n    return {'files': {}}\n")
    assert _v19([sf.fg.agent("first", "One", writes="x.txt"), code], [("first", "again")]) == []


# ── refusal invariants ───────────────────────────────────────────────────


def test_quick_tier_refusal_invariants_are_checked():
    """Every refused edit's refusal message is checked for name claims and placement
    suggestions; the new invariants are reached often enough to matter."""
    stats = sf.Fuzzer(QUICK_SEED, walker=False).run(QUICK_EDITS)
    assert stats.accepted > QUICK_EDITS // 5, _report(stats)
    hits = stats.refusal_hits
    assert hits["refusal_names_checked"] > 100, dict(hits)
    assert hits["refusal_suggestion_checked"] >= 5, dict(hits)
    assert not stats.findings, _report(stats)


def test_mutation_refusal_raises_catches_a_crash_in_the_attempt_path(monkeypatch):
    """With an operator raising a plain exception, the harness finds a ``refusal_raises``
    violation instead of letting it pass as an ordinary refusal."""
    from refactory_dsh.nn import edits as edits_m

    original = edits_m.precheck

    def crash_on_insert(edit, state):
        if isinstance(edit, dict) and edit.get("op") == "insert":
            raise KeyError("sabotaged")
        return original(edit, state)

    monkeypatch.setattr(edits_m, "precheck", crash_on_insert)
    _finds("refusal_raises", seeds=("fuzz_dataflow", "fuzz_skip_path"))


def test_mutation_refusal_names_catches_a_false_producer(monkeypatch):
    """When a refusal message names a non-existent node as a producer, the
    ``refusal_names`` invariant catches it."""
    from refactory_dsh.nn import core_ops

    original = core_ops._producers_of

    def wrong_producers(graph, name):
        real = original(graph, name)
        return [*real, "ghost_node_that_does_not_exist"] if real else real

    patch_core_op(monkeypatch, "_producers_of", wrong_producers)
    _finds("refusal_names", seeds=("fuzz_skip_path", "fuzz_gates", "fuzz_fork_join"))


def test_mutation_refusal_suggestion_catches_a_bad_anchor(monkeypatch):
    """When a placement suggestion lists an anchor that does not fix the refusal,
    the ``refusal_suggestion`` invariant catches it."""
    from refactory_dsh.nn import core_ops

    original = core_ops._placement_anchors

    def wrong_anchors(graph, name, kind=None, *, keys=None):
        real = original(graph, name, kind, keys=keys)
        if real:
            return [graph.start]
        return real

    patch_core_op(monkeypatch, "_placement_anchors", wrong_anchors)
    _finds("refusal_suggestion", seeds=("fuzz_skip_path", "fuzz_gates"))


# ── fixed-seed decision record ───────────────────────────────────────────


def test_the_decision_record_matches_the_fixture():
    """Regenerate the decision record with the fixed seed and compare it against the
    committed fixture.  Any change in an edit's decision, reason code, or refusal
    message is a readable per-edit diff.

    To regenerate on purpose: ``STRUCTURE_FUZZ_REGEN_RECORD=1``.  The quick tier must
    still pass after regeneration. The long tier (``--run-structure-fuzz-long``) also
    runs the refusal invariants.
    """
    if os.environ.get("STRUCTURE_FUZZ_REGEN_RECORD"):
        decisions = sf.generate_record()
        sf.save_record(decisions)
        pytest.skip("record regenerated")
    assert sf.RECORD_PATH.exists(), (f"fixture not found at {sf.RECORD_PATH}; "
                                     "run with STRUCTURE_FUZZ_REGEN_RECORD=1 to generate it")
    old = sf.load_record()
    new = sf.generate_record()
    diffs = sf.diff_records(old, new)
    assert not diffs, f"{len(diffs)} decision(s) changed:\n" + "\n\n".join(diffs[:10])


def test_the_decision_record_is_deterministic_across_processes():
    """The same seed produces the same record in a separate process."""
    import subprocess
    import sys

    script = ("import structure_fuzz as sf, json, hashlib; "
              "d = sf.generate_record(); "
              "print(hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest())")
    env = {**os.environ, "PYTHONPATH": str(sf.HERE.parent) + ":" + str(sf.HERE),
           "REFACTORY_WORKSPACE_SANDBOX": os.environ.get("REFACTORY_WORKSPACE_SANDBOX", "")}
    runs = []
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, cwd=str(sf.HERE), env=env, timeout=120)
        assert result.returncode == 0, result.stderr
        runs.append(result.stdout.strip())
    assert runs[0] == runs[1], f"not deterministic: {runs}"


def test_the_decision_record_fails_on_a_changed_message(monkeypatch):
    """When one refusal message changes by one word, the decision record test catches it."""
    from refactory_dsh.nn import core_ops

    original_hint = core_ops._not_on_every_path_hint

    def tweaked_hint(graph, name, kind=None, *, keys=None):
        hint = original_hint(graph, name, kind, keys=keys)
        return hint.replace("missing on the", "absent on the") if hint else hint

    patch_core_op(monkeypatch, "_not_on_every_path_hint", tweaked_hint)
    old = sf.load_record()
    new = sf.generate_record()
    diffs = sf.diff_records(old, new)
    assert diffs, "the record should have detected the message change"


def test_mutation_takeover_historical_bug_is_caught(monkeypatch):
    """The historical bug combined the kind check and the no-outputs check into
    one ``if``: ``kind not in ('agent', 'op') or not (writes or produces)``
    with message ``'X' is a {kind} with no outputs to take over``.  For a
    non-agent/op node that HAS outputs (a data node), the 'no outputs' claim
    is false.  The checker must flag a ``refusal_names`` violation in the quick
    tier, and the decision record must differ from the fixture."""
    from refactory_dsh.nn import core_ops

    original_plan = core_ops._take_over_plan
    original_route = core_ops._route_take_over

    def buggy_plan(graph, state, target_id, side, anchor, *, only=None):
        if isinstance(target_id, str) and target_id in graph.nodes:
            target = graph.nodes[target_id]
            if target.kind not in ("agent", "op") or not (target.writes or target.produces):
                raise core_ops._Refused(
                    f"'{target_id}' is a {target.kind} with no outputs to take over")
        return original_plan(graph, state, target_id, side, anchor, only=only)

    def buggy_route(graph, state, anchor, spec):
        target_id = spec.get("takes_over")
        if isinstance(target_id, str) and target_id in graph.nodes:
            target = graph.nodes[target_id]
            if target.kind not in ("agent", "op") or not (target.writes or target.produces):
                raise core_ops._Refused(
                    f"'{target_id}' is a {target.kind} with no outputs to take over")
        return original_route(graph, state, anchor, spec)

    patch_core_op(monkeypatch, "_take_over_plan", buggy_plan)
    patch_core_op(monkeypatch, "_route_take_over", buggy_route)
    _finds("refusal_names", seeds=("fuzz_data_pass", "fuzz_gates", "fuzz_skip_path"))
    old = sf.load_record()
    new = sf.generate_record()
    diffs = sf.diff_records(old, new)
    assert diffs, "decision record should differ with the historical bug"


def test_mutation_compound_refusal_names_are_checked(monkeypatch):
    """Compound refusal messages with the ``[edit N of M: op]`` tag are stripped and
    checked against the intermediate state: a false kind claim is caught."""
    from refactory_dsh.nn import core_ops

    def sabotaged(graph, node_id, what):
        node = core_ops._require_step(graph, node_id)
        if node.kind not in ("agent", "op"):
            raise core_ops._Refused(
                f"{node.id!r} is a agent; {what} works on a step (agent, op or code)")
        return node

    patch_core_op(monkeypatch, "_plain_step", sabotaged)
    fuzzer = sf.Fuzzer(42, walker=False, compound=0.5,
                       seed_names=("fuzz_gates", "fuzz_draft_review"))
    fuzzer.run(300)
    assert fuzzer.stats.refusal_hits["refusal_names"] > 0, (
        "compound refusals should be checked and find the false kind claim")


# ── unit tests: each refusal checker passes TRUE and flags FALSE ─────────


def _gates_state():
    return sf.seeds()["fuzz_gates"].state()


class TestRefusalNameCheckers:
    """Each regex checker in ``check_refusal_names`` passes a true claim and flags a
    false one.  Gutting or inverting any checker fails one of these tests."""

    def test_re_produced_by(self):
        state = _gates_state()
        assert not sf.check_refusal_names(state, ["produced by draft"])
        assert sf.check_refusal_names(state, ["produced by ghost_node"])

    def test_re_missing_edge_cond(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["missing on the check --proceed--> polish path"])
        assert sf.check_refusal_names(
            state, ["missing on the check --proceed--> ghost path"])

    def test_re_missing_edge_plain(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["missing on the draft --> check path"])
        assert sf.check_refusal_names(
            state, ["missing on the ghost --> check path"])

    def test_re_after_anchors(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ['"after" one of [draft, polish] would reach it'])
        assert sf.check_refusal_names(
            state, ['"after" one of [ghost_node] would reach it'])

    def test_re_there_list(self):
        state = _gates_state()
        assert not sf.check_refusal_names(state, ["there: draft, polished.txt"])
        assert sf.check_refusal_names(state, ["there: ghost_fact"])

    def test_re_is_a_kind(self):
        state = _gates_state()
        assert not sf.check_refusal_names(state, ["'draft' is a op; x"])
        assert sf.check_refusal_names(state, ["'draft' is a agent; x"])

    def test_re_existing_nodes(self):
        state = _gates_state()
        assert not sf.check_refusal_names(state, ["existing steps: draft, polish"])
        assert sf.check_refusal_names(state, ["existing steps: ghost"])

    def test_re_gate_verdicts(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["gate 'check' has no verdict; its verdicts: proceed, reject"])
        assert sf.check_refusal_names(
            state, ["gate 'check' has no verdict; its verdicts: proceed, wrong"])

    def test_re_no_outputs(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["'approve' has no outputs to take over"])
        assert sf.check_refusal_names(
            state, ["'draft' has no outputs to take over"])

    def test_re_does_not_run_before(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["'draft' does not run before the new step on every path"])
        assert sf.check_refusal_names(
            state, ["'ghost' does not run before the new step on every path"])

    def test_re_fork_no_join(self):
        state = sf.seeds()["fuzz_fork_join"].state()
        assert not sf.check_refusal_names(
            state, ["fork 'split' has no join after it"])
        assert sf.check_refusal_names(
            state, ["fork 'decide' has no join after it"])

    def test_re_has_n_out_edges(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["'draft' has 1 out-edge(s) carrying verdicts"])
        assert sf.check_refusal_names(
            state, ["'draft' has 5 out-edge(s) carrying verdicts"])

    def test_re_no_step(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["no step ghost; existing steps: draft, polish"])
        assert sf.check_refusal_names(
            state, ["no step ghost; existing steps: draft, nonexistent"])

    def test_re_reads_which_only(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["'polish' reads [draft.txt], which only 'draft' produces"])
        assert sf.check_refusal_names(
            state, ["'ghost' reads [draft.txt], which only 'draft' produces"])

    def test_re_writes_n_files(self):
        state = _gates_state()
        assert not sf.check_refusal_names(
            state, ["'draft' writes 1 files"])
        assert sf.check_refusal_names(
            state, ["'draft' writes 5 files"])


class TestRefusalSuggestionCheckers:
    """Each sub-checker of ``check_refusal_suggestion`` passes when the suggestion
    works and flags when it does not."""

    def test_check_insert_suggestion_true_and_false(self):
        seed = sf.seeds()["fuzz_gates"]
        applier = sf.Applier(seed)
        parent = applier.seed_candidate()
        edit = {"op": "insert", "after": "draft", "kind": "agent",
                "sees": ["draft"]}
        outcome = ["step 'draft''s outputs are not there on every path; "
                    '"after" one of [polish] would reach it']

        # TRUE: suggested anchor fixes it (attempt accepts)
        with mock.patch.object(applier, "attempt", return_value=parent):
            vio, did = sf.check_refusal_suggestion(
                applier, parent, edit, outcome, set())
            assert did and not vio

        # FALSE: suggested anchor still refuses for the same name
        still = ["step 'draft''s outputs are not there on every path"]
        with mock.patch.object(applier, "attempt", return_value=still):
            vio, did = sf.check_refusal_suggestion(
                applier, parent, edit, outcome, set())
            assert did and vio

    def test_check_takeover_suggestion_true_and_false(self):
        seed = sf.seeds()["fuzz_gates"]
        applier = sf.Applier(seed)
        parent = applier.seed_candidate()
        edit = {"op": "insert", "after": "ship", "kind": "agent",
                "takes_over": "draft"}
        outcome = ["'draft' does not run before the new step on every path "
                    '("after" one of [polish] would reach it)']

        # TRUE: suggested anchor fixes it
        with mock.patch.object(applier, "attempt", return_value=parent):
            vio = sf._check_takeover_suggestion(
                applier, parent, edit, outcome, set())
            assert not vio

        # FALSE: suggested anchor still refuses for path
        still = ["'draft' does not run before the route on every path"]
        with mock.patch.object(applier, "attempt", return_value=still):
            vio = sf._check_takeover_suggestion(
                applier, parent, edit, outcome, set())
            assert vio

    def test_check_route_suggestion_true_and_false(self):
        seed = sf.seeds()["fuzz_gates"]
        applier = sf.Applier(seed)
        parent = applier.seed_candidate()
        edit = {"op": "route", "after": "ship",
                "to": {"proceed": "archive", "other": {"kind": "agent",
                       "takes_over": "draft"}}}
        outcome = ["'draft' does not run before the route on every path "
                    '("after" one of [polish] would reach it)']

        # TRUE: suggested anchor fixes it
        with mock.patch.object(applier, "attempt", return_value=parent):
            vio = sf._check_route_suggestion(
                applier, parent, edit, outcome, set())
            assert not vio

        # FALSE: suggested anchor still refuses for same complaint
        still = ["'draft' does not run before the route on every path"]
        with mock.patch.object(applier, "attempt", return_value=still):
            vio = sf._check_route_suggestion(
                applier, parent, edit, outcome, set())
            assert vio


# ── mutation tests: each previously-unreachable checker catches sabotage ──


def test_mutation_fork_no_join_checker_catches_wrong_kind(monkeypatch):
    """When ``_join_of`` claims a non-fork node has no join, the checker catches
    the false kind claim."""
    from refactory_dsh.nn import core_ops

    def buggy(graph, fork):
        ops = [n for n, nd in graph.nodes.items() if nd.kind == "op"]
        if ops:
            raise core_ops._Refused(f"fork {ops[0]!r} has no join after it")
        raise core_ops._Refused(f"fork {fork.id!r} has no join after it")

    patch_core_op(monkeypatch, "_join_of", buggy)
    _finds("refusal_names", seeds=("fuzz_fork_join", "fuzz_nested_fork"))


def test_mutation_out_edge_count_checker_catches_wrong_count(monkeypatch):
    """When ``_sole_out`` claims a wrong edge count, the checker catches it."""
    from refactory_dsh.nn import core_ops

    original = core_ops._sole_out

    def buggy(graph, node_id):
        out = graph.out_edges(node_id)
        if out:
            raise core_ops._Refused(
                f"{node_id!r} has 999 out-edge(s) carrying verdicts, so the "
                "operator cannot tell which one to follow")
        return None

    patch_core_op(monkeypatch, "_sole_out", buggy)
    _finds("refusal_names", seeds=("fuzz_gates", "fuzz_dataflow"))


def test_mutation_no_outputs_checker_catches_false_claim(monkeypatch):
    """When the product code says a node has no outputs but it does, the
    checker catches the false claim."""
    from refactory_dsh.nn import core_ops

    original_plan = core_ops._take_over_plan
    original_route = core_ops._route_take_over

    def buggy_plan(graph, state, target_id, side, anchor, *, only=None):
        if isinstance(target_id, str) and target_id in graph.nodes:
            target = graph.nodes[target_id]
            if target.kind in ("agent", "op") and (target.writes or target.produces):
                raise core_ops._Refused(
                    f"'{target_id}' has no outputs to take over")
        return original_plan(graph, state, target_id, side, anchor, only=only)

    def buggy_route(graph, state, anchor, spec):
        target_id = spec.get("takes_over")
        if isinstance(target_id, str) and target_id in graph.nodes:
            target = graph.nodes[target_id]
            if target.kind in ("agent", "op") and (target.writes or target.produces):
                raise core_ops._Refused(
                    f"'{target_id}' has no outputs to take over")
        return original_route(graph, state, anchor, spec)

    patch_core_op(monkeypatch, "_take_over_plan", buggy_plan)
    patch_core_op(monkeypatch, "_route_take_over", buggy_route)
    _finds("refusal_names", seeds=("fuzz_data_pass", "fuzz_gates"))


def test_mutation_takeover_suggestion_checker_catches_bad_anchor(monkeypatch):
    """When ``_placement_anchors`` returns an anchor that does not fix the path
    issue, the takeover suggestion checker catches it."""
    from refactory_dsh.nn import core_ops

    original_anchors = core_ops._placement_anchors

    def bad_anchors(graph, name, kind=None, *, keys=None):
        good = original_anchors(graph, name, kind, keys=keys)
        targets = [e.target for e in graph.out_edges(name)] if name in graph.nodes else []
        bad = [t for t in targets if t not in (good or [])]
        return bad[:3] if bad else good

    patch_core_op(monkeypatch, "_placement_anchors", bad_anchors)
    _finds("refusal_suggestion", seeds=("fuzz_data_pass", "fuzz_gates",
                                        "fuzz_skip_path"), edits=4000)


# ── #881: short grader-only value check ────────────────────────────────


def test_short_secret_caught_in_current_item(tmp_path):
    """A short grader-only value in current_item.json is a leak: the check catches it
    even though the content search skips short strings (#881)."""
    item_dir = tmp_path / "node" / "pass_0" / "item_q1"
    item_dir.mkdir(parents=True)
    (item_dir / "current_item.json").write_text(json.dumps({
        "id": "q1", "question": "Pick one.", "answer": "X",
    }))
    violations = sf.check_grader(set(), {"answer"}, tmp_path, None,
                                 short_secrets={"X"})
    assert any("short value" in str(v) for v in violations), \
        f"short grader-only value not caught: {violations}"


def test_short_secret_in_step_output_not_flagged(tmp_path):
    """A step that produces the gold label as its answer is fine: the check does not
    flag a model output that happens to match the gold label."""
    item_dir = tmp_path / "node" / "pass_0" / "item_q1"
    item_dir.mkdir(parents=True)
    (item_dir / "answer.txt").write_text("X")
    (item_dir / "current_item.json").write_text(json.dumps({
        "id": "q1", "question": "Pick one.",
    }))
    violations = sf.check_grader(set(), {"answer"}, tmp_path, None,
                                 short_secrets={"X"})
    assert not violations, f"false positive on step output: {violations}"


def test_short_secret_cross_instance_not_flagged(tmp_path):
    """A gold label for one item that is a visible choice in another item must not be
    flagged. Regression test for the false positive that broke livemath_skill_graph."""
    from refactory_dsh import task as task_module
    from refactory_dsh.task import grader_short_secrets

    class CrossInstanceTask(task_module.Task):
        name = "_cross_instance_probe"
        grader_fields = ("correct_label",)

        def instances(self):
            return [
                task_module.TaskInstance(id="q0", metadata={
                    "question": "Q0",
                    "choices": [{"label": "A"}, {"label": "B"},
                                {"label": "C"}, {"label": "D"}],
                    "correct_label": "B",
                }),
                task_module.TaskInstance(id="q1", metadata={
                    "question": "Q1",
                    "choices": [{"label": "A"}, {"label": "B"}],
                    "correct_label": "D",
                }),
            ]

        def verify(self, instance, workspace, **kw):
            return task_module.VerifyResult(passed=True, score=1.0)

    task_module.register_task("_cross_instance_probe", CrossInstanceTask)
    try:
        state = {"graph": {
            "start": "data",
            "nodes": {
                "data": {"id": "data", "kind": "data",
                         "task_ref": "_cross_instance_probe",
                         "subgraph_entry": "work", "subgraph_exit": "work"},
                "work": {"id": "work", "kind": "op", "call": "loop_ops:noop"},
            },
            "edges": [],
        }}
        short = grader_short_secrets(state)
        assert "D" not in short, (
            f'"D" is a visible choice in q0 and must not be flagged: {short}')
        assert "B" not in short, (
            f'"B" is both a visible choice and a gold label — must not be flagged: {short}')

        dir_0 = tmp_path / "node" / "pass_0" / "item_q0"
        dir_0.mkdir(parents=True)
        (dir_0 / "current_item.json").write_text(json.dumps({
            "id": "q0", "question": "Q0",
            "choices": [{"label": "A"}, {"label": "B"},
                        {"label": "C"}, {"label": "D"}],
        }))
        dir_1 = tmp_path / "node" / "pass_0" / "item_q1"
        dir_1.mkdir(parents=True)
        (dir_1 / "current_item.json").write_text(json.dumps({
            "id": "q1", "question": "Q1",
            "choices": [{"label": "A"}, {"label": "B"}],
        }))
        violations = sf.check_grader(set(), {"correct_label"}, tmp_path, None,
                                     short_secrets=short)
        assert not violations, f"false positive across instances: {violations}"
    finally:
        task_module.TASKS.pop("_cross_instance_probe", None)
