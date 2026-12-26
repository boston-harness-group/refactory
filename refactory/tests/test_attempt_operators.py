"""Every operator through `Optimizer.attempt`, and a small run end to end.

Covers:
- per operator in ``nn_edits._specs()``: the edit is accepted (or refused) through
  ``Optimizer.attempt`` on graph data, and an accepted result can be written back into
  the mode's code as a change (`writeback.write_back`) that builds the same state
- a small run, its winner adopted
- structural-edit E2E: a scripted proposer forces a structural edit
- candidates pass all checks (validate_state, protected nodes, frozen knobs)
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import pytest

from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn import validate_state
from refactory_dsh.nn.core_ops import on_graph_data
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_dsh.writeback import write_back

MODE = "circle_packing/adaptive"
ROOT = Path(__file__).resolve().parent.parent.parent


def _config(root: Path, **overrides: object) -> LoopConfig:
    base = dict(
        epochs=1, batch_size=2, optimizer="random", seed=5,
        runs_root=root, max_evaluations=4,
    )
    base.update(overrides)
    return LoopConfig(**base)  # type: ignore[arg-type]


# ── end to end ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    root = tmp_path_factory.mktemp("run")
    report = Loop(MODE, _config(root), project=Path(".")).run()
    return root, report


def test_a_run_completes_with_a_scored_seed_and_winner(run):
    _root, report = run
    assert report["exit_ok"]
    assert report["evaluations"] >= 1
    assert report["seed_score"] is not None
    assert report["best_score"] is not None


def test_candidates_carry_state_not_source(run):
    _root, report = run
    for row in report["leaderboard"]:
        assert not row.get("source"), f"candidate {row['id']} carries source code"


def test_a_winner_can_be_adopted(tmp_path):
    from refactory_dsh.adopt import adopt, best

    root = tmp_path / "run"
    Loop(MODE, _config(root), project=ROOT).run()
    winner = best(root)
    assert winner["state"]
    assert winner["score"] is not None
    result = adopt(root, as_name="adopted", project=tmp_path)
    assert result["adopted_from"] == MODE
    assert (tmp_path / ".factory" / "packages" / "adopted" / "mode.py").exists()


# ── every operator through Optimizer.attempt ─────────────────────────────

def _mode_source(pkg: str, source_file: str = "mode.py") -> str:
    path = os.path.join(
        os.path.dirname(__file__), "..", "refactory_packages", pkg, source_file,
    )
    with open(path) as f:
        return f.read()


def _seed_candidate(state: dict) -> Candidate:
    return Candidate.from_state(state)


import textwrap

_TOY_SOURCE = textwrap.dedent("""\
    from refactory_dsh import nn
    from refactory_dsh.nn import Node, Graph, Knob

    class Toy(nn.Mode):
        name = "toy"

        @classmethod
        def declare(cls):
            return {
                "prompt": nn.Knob("Do it.", "str", description="prompt"),
            }

        def build(self):
            graph = nn.Graph()
            graph.add(Node("start", "op", call="test_ops:step", writes=("task.json",)))
            graph.add(Node("middle", "op", call="test_ops:step", writes=("mid.json",)))
            graph.add(Node("work", "op", call="test_ops:step",
                           writes=("work.json",), knobs=("prompt",)))
            graph.add(Node("finish", "op", call="test_ops:step", writes=("out.json",)))
            graph.connect("start", "middle")
            graph.connect("middle", "work")
            graph.connect("work", "finish")
            return graph

        def score(self, run):
            return 0.0
""")


_FUZZ_SOURCE: str | None = None


def _fuzz_source() -> str:
    global _FUZZ_SOURCE
    if _FUZZ_SOURCE is None:
        with open(os.path.join(os.path.dirname(__file__), "structure_fuzz_graphs.py")) as f:
            _FUZZ_SOURCE = f.read()
    return _FUZZ_SOURCE


_SHIPPED_MODES = [
    ("circle_packing", "CirclePacking", "mode.py"),
    ("sympy_pack", "Exact", "mode.py"),
    ("banking77", "Route", "mode.py"),
    ("counting_pack", "RandomWalk", "mode.py"),
    ("lean_pack", "Prover", "mode.py"),
    ("livemath", "SolverJudge", "mode.py"),
]

_MODE_CLS_MAP: dict[str, str] = {
    "circle_packing": "CirclePacking",
    "sympy_pack": "Exact",
    "banking77": "Route",
    "counting_pack": "RandomWalk",
    "lean_pack": "Prover",
    "livemath": "SolverJudge",
    "toy": "Toy",
}


def _collect_all_operator_cases() -> list[tuple[str, dict, dict, str, str, str, str]]:
    """Collect one (label, edit, state, pkg, cls, src_file, expect) per operator in
    ``nn_edits._specs()``.  ``expect`` is ``"accept"`` (``Optimizer.attempt`` makes a
    Candidate) or ``"refuse"`` (it refuses with a coded reason).

    Strategy: CORE_OPS are sampled across shipped modes.  Non-core operators use
    hand-written edits on shipped modes or the in-test toy mode."""
    from refactory_dsh.code_edits import load_mode_from_source
    from refactory_dsh.nn.core_ops import CORE_OPS, sample as core_sample

    CaseRow = tuple[str, dict, dict, str, str, str, str]
    cases: list[CaseRow] = []
    covered: set[str] = set()

    states: dict[str, dict] = {}

    with on_graph_data():
        # ── load shipped modes ──
        for pkg, cls, src_file in _SHIPPED_MODES:
            source = _mode_source(pkg, src_file)
            package = f"refactory_packages.{pkg}"
            try:
                _mode, state = load_mode_from_source(source, cls, package=package)
            except Exception:
                continue
            states[pkg] = dict(state)

        # ── load toy mode ──
        _mode, toy_state = load_mode_from_source(_TOY_SOURCE, "Toy")
        states["toy"] = dict(toy_state)

        # ── set_knob (circle_packing, change grid) ──
        cp = states["circle_packing"]
        cases.append(("set_knob/circle_packing",
                       {"op": "set_knob", "name": "grid", "value": 14},
                       cp, "circle_packing", "CirclePacking", "mode.py", "accept"))
        covered.add("set_knob")

        # ── CORE_OPS via sampler (verify through Optimizer.attempt) ──
        for pkg, cls, src_file in _SHIPPED_MODES:
            if pkg not in states:
                continue
            state = states[pkg]
            for op_name in sorted(CORE_OPS):
                if op_name in covered:
                    continue
                for attempt_i in range(30):
                    rng = random.Random(42 + attempt_i + hash(pkg) % 100)
                    edit = core_sample(op_name, state, rng)
                    reason = nn_edits.precheck(edit, state)
                    if reason is not None:
                        continue
                    try:
                        result = nn_edits.apply(edit, state)
                    except Exception:
                        continue
                    if validate_state(result, resolve_calls=False):
                        continue
                    seed = Candidate.from_state(state)
                    opt = Optimizer()
                    out = opt.attempt(
                        Proposal(edit=edit, parent=seed.id), seed, (), True, (),
                        seed_state=state)
                    if not isinstance(out, Candidate):
                        continue
                    cases.append((f"{op_name}/{pkg}", edit, dict(state),
                                  pkg, cls, src_file, "accept"))
                    covered.add(op_name)
                    break

        # ── hand-written non-core ops ──

        # add_node: circle_packing, insert after generate
        # A node object written out whole changes a result only when a later step takes in
        # what it writes: each one here rewrites a file the step after it reads.
        cp = states["circle_packing"]
        _cp_call = "refactory_packages.circle_packing.ops:evaluate_candidate"
        cases.append(("add_node/circle_packing",
                       {"op": "add_node",
                        "node": {"id": "verify", "kind": "op",
                                 "call": _cp_call,
                                 "reads": [], "writes": ["candidate.json"]},
                        "position": {"after": "generate"}},
                       cp, "circle_packing", "CirclePacking", "mode.py", "accept"))
        covered.add("add_node")

        # insert_before: circle_packing, before eval
        cases.append(("insert_before/circle_packing",
                       {"op": "insert_before", "target": "eval",
                        "node": {"id": "pre_eval", "kind": "op",
                                 "call": _cp_call,
                                 "reads": [], "writes": ["candidate.json"]}},
                       cp, "circle_packing", "CirclePacking", "mode.py", "accept"))
        covered.add("insert_before")

        # insert_after: circle_packing, after eval
        cases.append(("insert_after/circle_packing",
                       {"op": "insert_after", "target": "eval",
                        "node": {"id": "post_eval", "kind": "op",
                                 "call": _cp_call,
                                 "reads": [], "writes": ["eval_result.json"]}},
                       cp, "circle_packing", "CirclePacking", "mode.py", "accept"))
        covered.add("insert_after")

        # wrap: circle_packing, wrap eval
        cases.append(("wrap/circle_packing",
                       {"op": "wrap", "target": "eval",
                        "node": {"id": "eval_wrap", "kind": "op",
                                 "call": _cp_call,
                                 "reads": [], "writes": ["eval_result.json"]}},
                       cp, "circle_packing", "CirclePacking", "mode.py", "accept"))
        covered.add("wrap")

        # duplicate: circle_packing, duplicate eval
        cases.append(("duplicate/circle_packing",
                       {"op": "duplicate", "target": "eval", "new_id": "eval_copy"},
                       cp, "circle_packing", "CirclePacking", "mode.py", "accept"))
        covered.add("duplicate")

        # parallel: circle_packing, parallel generate with op branches
        cases.append(("parallel/circle_packing",
                       {"op": "parallel", "target": "generate",
                        "branches": [
                            {"id": "gen_a", "kind": "op",
                             "call": _cp_call,
                             "writes": ["candidate.json"]},
                            {"id": "gen_b", "kind": "op",
                             "call": _cp_call,
                             "writes": ["budget_state.json"]},
                        ]},
                       cp, "circle_packing", "CirclePacking", "mode.py", "accept"))
        covered.add("parallel")

        # add_edge: counting_pack, gate 'check' gets a 3rd condition
        rw = states["counting_pack"]
        cases.append(("add_edge/counting_pack",
                       {"op": "add_edge", "source": "check", "target": "start",
                        "condition": "reset"},
                       rw, "counting_pack", "RandomWalk", "mode.py", "accept"))
        covered.add("add_edge")

        # bypass: toy mode, bypass middle (no knobs, no downstream reads)
        toy = states["toy"]
        cases.append(("bypass/toy",
                       {"op": "bypass", "target": "middle"},
                       toy, "toy", "Toy", "", "accept"))
        covered.add("bypass")

        # ── CORE_OPS: accepted via structure-fuzz seeds (takes_over / wired) ──
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).parent))
        import structure_fuzz as _sf  # noqa: E402

        fuzz_states: dict[str, dict] = {}

        def _fuzz_st(name: str) -> dict:
            if name not in fuzz_states:
                seed = _sf.seeds()[name]
                applier = _sf.Applier(seed)
                fuzz_states[name] = dict(applier.seed_state)
            return fuzz_states[name]

        # insert: takes_over wires outputs so the new step IS read
        fj = _fuzz_st("fuzz_fork_join")
        cases.append(("insert/fuzz_fork_join",
                       {"op": "insert", "after": "right_b", "kind": "agent",
                        "takes_over": "right_b"},
                       fj, "fuzz", "ForkJoin", "", "accept"))
        covered.add("insert")

        # map: over an existing step
        dr = _fuzz_st("fuzz_draft_review")
        cases.append(("map/fuzz_draft_review",
                       {"op": "map", "after": "draft", "over": "draft", "max": 2},
                       dr, "fuzz", "DraftReview", "", "accept"))
        covered.add("map")

        # route: add a routing decision after draft
        cases.append(("route/fuzz_draft_review",
                       {"op": "route", "after": "draft", "judge": "agent",
                        "to": {"proceed": "review",
                               "other": {"kind": "agent", "text": "Review."}}},
                       dr, "fuzz", "DraftReview", "", "accept"))
        covered.add("route")

        # parallelize: run copies of review in parallel
        cases.append(("parallelize/fuzz_draft_review",
                       {"op": "parallelize", "steps": ["review"], "copies": 2},
                       dr, "fuzz", "DraftReview", "", "accept"))
        covered.add("parallelize")

        # branch: add a branch to an existing fork (livemath/skill_graph)
        lm = _fuzz_st("livemath_skill_graph")
        cases.append(("branch/livemath",
                       {"op": "branch", "fork": "step_fork", "kind": "agent"},
                       lm, "livemath", "SkillGraph", "skill_graph.py", "accept"))
        covered.add("branch")

        # branch: a bare branch on a shipped mode whose judge's prompt is no knob; the
        # platform gives the judge the new branch's output (it was refused E-unread)
        cases.append(("branch/livemath_judge",
                       {"op": "branch", "fork": "attempt_fork", "kind": "agent"},
                       dict(states["livemath"]), "livemath", "SolverJudge", "mode.py",
                       "accept"))

        # ── CORE_OPS: refuse cases (E-unread on shipped modes) ──
        _unread_modes: dict[str, tuple[str, str, str]] = {
            "insert": ("circle_packing", "CirclePacking", "mode.py"),
            "map": ("circle_packing", "CirclePacking", "mode.py"),
            "route": ("circle_packing", "CirclePacking", "mode.py"),
            "parallelize": ("banking77", "Route", "mode.py"),
        }
        for op_name, (upkg, ucls, usrc) in _unread_modes.items():
            ustate = states[upkg]
            for attempt_i in range(100):
                rng = random.Random(attempt_i)
                edit = core_sample(op_name, ustate, rng)
                reason = nn_edits.precheck(edit, ustate)
                if reason is not None:
                    continue
                try:
                    result = nn_edits.apply(edit, ustate)
                except Exception:
                    continue
                if validate_state(result, resolve_calls=False):
                    continue
                cases.append((f"{op_name}_refuse/{upkg}", edit, dict(ustate),
                              upkg, ucls, usrc, "refuse"))
                break

        # ── primitives: accepted via bundles ──

        # remove_node: bypass middle, then remove it
        cases.append(("remove_node/toy",
                       {"edits": [
                           {"op": "add_edge", "source": "start", "target": "work"},
                           {"op": "remove_node", "id": "middle"},
                       ]},
                       toy, "toy", "Toy", "", "accept"))
        covered.add("remove_node")

        # remove_edge: reroute gate retry on counting_pack
        rw2 = states["counting_pack"]
        cases.append(("remove_edge/counting_pack",
                       {"edits": [
                           {"op": "remove_edge", "source": "check",
                            "target": "step", "condition": "retry"},
                           {"op": "add_edge", "source": "check",
                            "target": "start", "condition": "retry"},
                       ]},
                       rw2, "counting_pack", "RandomWalk", "mode.py", "accept"))
        covered.add("remove_edge")

        # add_knob: add a knob and a node that consumes it
        # The added step rewrites start's files, which `step` reads after it.
        _rw_call = "refactory_packages.counting_pack.ops:start"
        _rw_start_writes = list(rw2["graph"]["nodes"]["start"].get("writes") or ())
        cases.append(("add_knob/counting_pack",
                       {"edits": [
                           {"op": "add_knob", "name": "extra",
                            "spec": {"kind": "str", "default": "x",
                                     "description": "extra knob"}},
                           {"op": "add_node",
                            "node": {"id": "helper", "kind": "op",
                                     "call": _rw_call,
                                     "reads": [], "writes": _rw_start_writes,
                                     "knobs": ["extra"]},
                            "position": {"after": "start"}},
                       ]},
                       rw2, "counting_pack", "RandomWalk", "mode.py", "accept"))
        covered.add("add_knob")

        # remove_knob: remove the node that consumes it, then the knob
        cases.append(("remove_knob/toy",
                       {"edits": [
                           {"op": "add_edge", "source": "middle",
                            "target": "finish"},
                           {"op": "remove_node", "id": "work"},
                           {"op": "remove_knob", "name": "prompt"},
                       ]},
                       toy, "toy", "Toy", "", "accept"))
        covered.add("remove_knob")

        # reorder: swap two adjacent gate targets
        fg = _fuzz_st("fuzz_gates")
        cases.append(("reorder/fuzz_gates",
                       {"op": "reorder", "first": "redo", "second": "drop"},
                       fg, "fuzz", "Gates", "", "accept"))
        covered.add("reorder")

        # ── refuse cases ──

        # remove_node: toy mode, breaks connectivity (V2)
        cases.append(("remove_node_refuse/toy",
                       {"op": "remove_node", "id": "middle"},
                       toy, "toy", "Toy", "", "refuse"))

        # remove_edge: toy mode, disconnects chain (V2)
        cases.append(("remove_edge_refuse/toy",
                       {"op": "remove_edge", "source": "start", "target": "middle"},
                       toy, "toy", "Toy", "", "refuse"))

        # add_knob: toy mode, unused knob (V7)
        cases.append(("add_knob_refuse/toy",
                       {"op": "add_knob", "name": "unused",
                        "spec": {"kind": "str", "default": "x",
                                 "description": "unused"}},
                       toy, "toy", "Toy", "", "refuse"))

        # remove_knob: toy mode, undeclared knob consumed (V7)
        cases.append(("remove_knob_refuse/toy",
                       {"op": "remove_knob", "name": "prompt"},
                       toy, "toy", "Toy", "", "refuse"))

        # reorder: toy mode, start -> middle breaks connectivity (V2)
        cases.append(("reorder_refuse/toy",
                       {"op": "reorder", "first": "start", "second": "middle"},
                       toy, "toy", "Toy", "", "refuse"))

    return cases


_ALL_CASES = _collect_all_operator_cases()
_ALL_IDS = [row[0] for row in _ALL_CASES]


def _source_of(pkg: str, src_file: str) -> tuple[str, str]:
    """The seed's code and its package, for writing an accepted result back."""
    if pkg == "toy":
        return _TOY_SOURCE, ""
    if pkg == "fuzz":
        return _fuzz_source(), ""
    return _mode_source(pkg, src_file), f"refactory_packages.{pkg}"


@pytest.mark.parametrize(
    "label,edit,state,pkg,cls,src_file,expect", _ALL_CASES, ids=_ALL_IDS)
def test_operator_through_attempt(label, edit, state, pkg, cls, src_file, expect):
    """Each operator is accepted or refused as expected; an accepted result is written
    back into the seed's code as a change that builds the same state."""
    seed = _seed_candidate(state)
    resolve = pkg not in ("toy", "fuzz")
    out = Optimizer().attempt(
        Proposal(edit=edit, parent=seed.id), seed, (), resolve, (), seed_state=state)
    if expect == "accept":
        assert isinstance(out, Candidate), f"refused {label}: {out}"
        source, package = _source_of(pkg, src_file)
        written = write_back(source, cls, state, out.state, package=package)
        assert written.changes, f"{label}: nothing written"
        assert written.source != source
    else:
        assert not isinstance(out, Candidate), f"expected a refusal of {label}"
        codes = {r.split(":")[0].strip() for r in out if isinstance(r, str) and ":" in r}
        assert codes, f"{label}: uncoded refusal {out}"


def test_all_specs_covered():
    """Every operator in ``nn_edits._specs()`` has a test case; a new operator
    without one fails this test."""
    all_ops = set(nn_edits._specs().keys())
    tested_ops = {label.split("/")[0].removesuffix("_refuse")
                  for label, *_ in _ALL_CASES}
    missing = all_ops - tested_ops
    assert not missing, (
        f"operators in _specs() with no test case: {sorted(missing)}")


# ── structural-edit E2E with scripted proposer ───────────────────────────

class _StructuralProposer(Optimizer):
    """Forces one structural edit per batch."""
    name = "structural"

    def __init__(self, edit: dict, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._edit = edit

    def propose(self, ctx, n, parents):  # type: ignore[no-untyped-def]
        return [
            Proposal(edit=self._edit, parent=parents[0].id,
                     rationale="structural test")
            for _ in range(max(1, n))
        ]


def _structural_edit_for_mode(mode_id: str) -> dict:
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), mode_id)
    block = {node.id: node for node in mode_class().insertable()}["restart_on_stall"]
    return {"op": "insert_after", "target": "accept", "node": block.to_state()}


def test_structural_e2e(tmp_path):
    """A run with a forced structural edit produces an accepted candidate,
    and the winner can be adopted."""
    from refactory_dsh.adopt import adopt, best

    edit = _structural_edit_for_mode(MODE)
    root = tmp_path / "run"
    report = Loop(
        MODE,
        _config(root, epochs=2, batch_size=4, max_evaluations=12),
        project=ROOT,
        optimizer=_StructuralProposer(edit, k=1),
    ).run()
    assert report["exit_ok"]
    assert report["structural"]["structural_candidates"] >= 1
    codes = report.get("rejection_codes", {})
    assert "E-code-source" not in codes, f"E-code-source in run: {codes}"
    assert not any(c.startswith("E-internal") for c in codes), f"E-internal in run: {codes}"
    accepted = report.get("accepted_op_mix", {})
    assert accepted, f"no accepted ops in structural run: {accepted}"

    winner = best(root)
    assert winner["state"]
    result = adopt(root, as_name="structural", project=tmp_path)
    assert result["route"] in ("minimal", "flattened")
    adopted_mode_path = tmp_path / ".factory" / "packages" / "structural" / "mode.py"
    assert adopted_mode_path.exists()


# ── seed sweep: no E-code-source ─────────────────────────────────────────

def test_seed_sweep_has_no_code_source_refusals(tmp_path):
    """The seed population sampler must not refuse edits for
    missing source code (E-code-source)."""
    root = tmp_path / "run"
    report = Loop(
        MODE,
        _config(root, batch_size=4, max_evaluations=8),
        project=Path("."),
    ).run()
    assert report["exit_ok"]
    codes = report.get("rejection_codes", {})
    assert "E-code-source" not in codes, (
        f"seed sweep refused for missing source: {codes}"
    )


# ── checks: validate_state, protected nodes, frozen knobs ────

def test_candidate_passes_validate_state():
    """A candidate's state passes validate_state."""
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), MODE)
    state = mode_class().state_dict()
    edit = {"op": "set_knob", "name": "order", "value": "asc"}
    seed = _seed_candidate(state)
    opt = Optimizer()
    outcome = opt.attempt(Proposal(edit=edit, parent=seed.id), seed, (), True, (),
                          seed_state=state)
    assert isinstance(outcome, Candidate)
    issues = validate_state(outcome.state, resolve_calls=False)
    assert issues == [], f"candidate has validation issues: {issues}"


def test_refuses_protected_node_edit():
    """A edit that changes a protected node is refused."""
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), MODE)
    mode = mode_class()
    state = mode.state_dict()
    protected = tuple(mode.edit_protected())
    if not protected:
        pytest.skip(f"{MODE} has no protected nodes")
    target = protected[0]
    edit = {"op": "remove_node", "target": target}
    seed = _seed_candidate(state)
    opt = Optimizer()
    outcome = opt.attempt(Proposal(edit=edit, parent=seed.id), seed, (),
                          True, (), seed_state=state, protected=protected)
    assert not isinstance(outcome, Candidate), (
        f"removing protected node {target!r} should be refused, got a candidate"
    )
    reasons = outcome if isinstance(outcome, list) else [str(outcome)]
    assert any("E-protected" in r or "protected" in r.lower() for r in reasons), (
        f"expected protected-node refusal, got: {reasons}"
    )


def test_refuses_frozen_knob():
    """A edit to a frozen knob is refused."""
    from refactory_dsh import registry
    _package, mode_class = registry.resolve(Path("."), MODE)
    state = mode_class().state_dict()
    knobs = state.get("knobs", {})
    movable = [n for n, e in knobs.items() if not e["spec"].get("frozen")]
    if not movable:
        pytest.skip("no movable knobs to freeze")
    target_knob = movable[0]
    frozen = (target_knob,)
    edit = {"op": "set_knob", "name": target_knob, "value": knobs[target_knob]["value"]}
    seed = _seed_candidate(state)
    opt = Optimizer()
    outcome = opt.attempt(Proposal(edit=edit, parent=seed.id), seed, (),
                          True, frozen, seed_state=state)
    assert not isinstance(outcome, Candidate), (
        f"editing frozen knob {target_knob!r} should be refused"
    )
    reasons = outcome if isinstance(outcome, list) else [str(outcome)]
    assert any("E-frozen" in r for r in reasons), (
        f"expected frozen-knob refusal, got: {reasons}"
    )
