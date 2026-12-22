"""Adopting a run's winner: the artifact D15 names and nothing built.

`create`, `edit` and `design` produce something new, and D15 says an **adopting
loop** does too. It did not exist, so a run's winner was unreachable: the report
carries a score, `state.json`'s population carries edits, `console candidate`
carries a diff, and none of them can be run. The state is in `journal.jsonl`, and
reading a journal by hand is not an interface.

These assert the two properties that matter and the one the decision is actually
about: the adopted mode scores what the winner scored, and adopting changes nothing
it read. The second is D15's whole point -- "so the baseline stays measurable" -- and
a test that only checked a file appeared would not notice it being violated.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from refactory_dsh import registry
from refactory_dsh.adopt import ADOPTED, AdoptionError, adopt, best
from refactory_dsh.loop import Loop, LoopConfig

ROOT = Path(__file__).resolve().parent.parent.parent
MODE = "sympy_pack/exact"


def _digest(path: Path) -> str:
    """Every byte under a directory, so "unchanged" is a fact and not a guess."""
    sha = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        sha.update(str(file.relative_to(path)).encode())
        sha.update(file.read_bytes())
    return sha.hexdigest()


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory) -> Path:
    """A real run, small enough to be quick and real enough to have a winner."""
    root = tmp_path_factory.mktemp("runs") / "run"
    loop = Loop(
        MODE,
        LoopConfig(
            epochs=2, batch_size=3, seed=0, optimizer="random", runs_root=root,
            max_evaluations=12,
        ),
        project=ROOT,
    )
    loop.run()
    return root


# ── the winner is addressable ──────────────────────────────────────────────
def test_adopting_a_mode_that_lives_in_the_workspace(tmp_path):
    """The searched mode may be a workspace package, and adopt must be able to read it.

    A package under `.factory/packages` is importable only once that root is on the
    distribution's path. Reading the class without a project raised
    "cannot import package ..." for a run that had just searched it, so the winner of
    a run of a created mode could not be adopted at all.
    """
    source = tmp_path / ".factory" / "packages" / "probe_pack"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text(
        "from __future__ import annotations\n\n"
        "from refactory_dsh.nn import Package\n\n"
        "from .mode import Probe\n\n"
        "PACKAGE = Package(\n"
        "    name='probe_pack', description='', modes=(Probe,),\n"
        "    ops=('refactory_packages.sympy_pack.ops',),\n"
        ")\n"
    )
    (source / "mode.py").write_text(
        "from refactory_packages.sympy_pack.mode import Exact\n\n\n"
        "class Probe(Exact):\n"
        "    name = 'probe'\n"
    )
    root = tmp_path / "runs" / "probe"
    Loop(
        "probe_pack/probe",
        LoopConfig(epochs=1, batch_size=2, seed=0, optimizer="random",
                   runs_root=root, max_evaluations=2),
        project=tmp_path,
    ).run()

    # The run happens in its own process, so the process that adopts never installed
    # the workspace root. Drop it here to be that process.
    import sys

    import refactory_packages

    refactory_packages.__path__ = [
        entry for entry in refactory_packages.__path__
        if not entry.startswith(str(tmp_path))
    ]
    for cached in [name for name in sys.modules if name.startswith("refactory_packages.probe_pack")]:
        del sys.modules[cached]

    result = adopt(root, as_name="probe_adopted", project=tmp_path)
    assert result["adopted_from"] == "probe_pack/probe"
    assert (tmp_path / ".factory" / "packages" / "probe_adopted" / "mode.py").exists()


def test_best_returns_the_state_the_winner_scored(finished_run):
    winner = best(finished_run)
    assert winner["state"], "the winner came back without the state that scored it"
    assert winner["candidate"]
    assert winner["score"] is not None
    assert {"version", "graph", "knobs"} <= set(winner["state"]), (
        "the state is not a mode state, so it cannot be run"
    )


def test_best_reports_the_highest_score_in_the_run(finished_run):
    import json

    report = json.loads((finished_run / "report.json").read_text())
    assert best(finished_run)["score"] == report["best_score"], (
        "best() disagrees with the run's own report about which candidate won"
    )
    assert best(finished_run)["candidate"] == report["best"]["id"], (
        "best() and the report name different winners; equal scores are a tie, "
        "not agreement"
    )


def test_best_breaks_a_tie_the_way_the_run_reports_it(tmp_path):
    """The tie-break is one rule, not two.

    ``Loop.leaderboard()`` and ``best()`` both break a score tie by population order
    (the earlier candidate, i.e. the seed, wins when speed and cost are also equal).
    Before the population-order rule, they used different orders and could disagree.
    """
    import json

    run = tmp_path / "tie"
    run.mkdir()
    state = {"version": 1, "graph": {"start": "a", "nodes": {}, "edges": []}, "knobs": {}}
    entries = [
        {"event": "candidate", "id": "ffff", "parent": None, "edits": [], "state": state},
        # ``exit_ok`` is what a score entry carries when the candidate actually ran;
        # without it the adopter treats the candidate as ineligible, not as tied.
        {"event": "score", "id": "ffff", "score": 0.5, "exit_ok": True},
        {
            "event": "candidate",
            "id": "0000",
            "parent": "ffff",
            "edits": [{"op": "set_knob", "name": "x", "value": 1}],
            "state": state,
        },
        {"event": "score", "id": "0000", "score": 0.5, "exit_ok": True},
    ]
    (run / "journal.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries)
    )

    winner = best(run)
    assert winner["candidate"] == "ffff", (
        "best() should return the earlier candidate (the seed) on a full tie; "
        "Loop.leaderboard() does the same, so both agree"
    )
    assert winner["edits"] == [], (
        "the seed's edits (empty) should come with the winner's state"
    )


def _strategy_run(run: Path, *, holdout_winner: str | None) -> None:
    """A SkillOpt-shaped run: ``bbbb`` has the higher train score, ``aaaa`` is the
    strategy's val-gated best."""
    import json

    run.mkdir()
    state = {"version": 1, "graph": {"start": "a", "nodes": {}, "edges": []}, "knobs": {}}
    entries = [
        {"event": "candidate", "id": "seed", "parent": None, "edits": [], "state": state},
        {"event": "score", "id": "seed", "score": 0.5, "exit_ok": True},
        {"event": "candidate", "id": "aaaa", "parent": "seed",
         "edits": [{"op": "set_knob", "name": "skill", "value": "a"}], "state": state},
        {"event": "score", "id": "aaaa", "score": 0.51, "exit_ok": True},
        {"event": "candidate", "id": "bbbb", "parent": "seed",
         "edits": [{"op": "set_knob", "name": "skill", "value": "b"}], "state": state},
        {"event": "score", "id": "bbbb", "score": 0.8, "exit_ok": True},
        {"event": "strategy_state", "state": {
            "val_cache": {"seed": 0.6, "aaaa": 0.67, "bbbb": 0.6},
            "best_candidate_id": "aaaa", "current_candidate_id": "aaaa"}},
    ]
    (run / "journal.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    (run / "config.json").write_text(json.dumps({"strategy": "skillopt", "val_gate": False}))
    if holdout_winner:
        (run / "holdout.json").write_text(json.dumps({"winner": holdout_winner,
                                                      "status": "not_applicable"}))


@pytest.mark.parametrize("finished", [True, False])
def test_best_names_a_custom_strategys_own_winner(tmp_path, finished):
    """SkillOpt picks its winner on val (``best_candidate``) and the report, the audit
    and adoption's audit check name it; best() took the highest train score, so it
    named another candidate, and adopting it was refused."""
    run = tmp_path / "skillopt"
    _strategy_run(run, holdout_winner="aaaa" if finished else None)
    winner = best(run)
    assert winner["candidate"] == "aaaa"
    assert winner["score"] == 0.67 and winner["score_basis"] == "val"
    assert winner["edits"] == [{"op": "set_knob", "name": "skill", "value": "a"}]


def test_best_and_adopt_agree_default_strategy(finished_run, tmp_path):
    """best(), adopt() and the report must name the same candidate for the default strategy."""
    import json

    winner = best(finished_run)
    report = json.loads((finished_run / "report.json").read_text())
    assert winner["candidate"] == report["best"]["id"], (
        "best() and the report name different winners"
    )
    result = adopt(finished_run, as_name="agree_default", project=tmp_path)
    assert result["candidate"] == winner["candidate"], (
        "adopt() and best() name different winners"
    )


def test_best_selects_from_val_gate_when_present(tmp_path):
    """With the val gate, best() picks the val-gate winner, not the highest train score."""
    import json

    run = tmp_path / "gated"
    run.mkdir()
    state = {"version": 1, "graph": {"start": "a", "nodes": {}, "edges": []}, "knobs": {}}
    entries = [
        {"event": "start", "config": {"strategy": "default", "val_gate": True}},
        {"event": "candidate", "id": "seed", "parent": None, "edits": [], "state": state},
        {"event": "score", "id": "seed", "score": 0.4, "exit_ok": True},
        {"event": "candidate", "id": "cccc", "parent": "seed",
         "edits": [{"op": "set_knob", "name": "x", "value": 1}], "state": state},
        {"event": "score", "id": "cccc", "score": 0.9, "exit_ok": True},
        {"event": "candidate", "id": "dddd", "parent": "seed",
         "edits": [{"op": "set_knob", "name": "x", "value": 2}], "state": state},
        {"event": "score", "id": "dddd", "score": 0.7, "exit_ok": True},
        {"event": "strategy_state", "state": {"val_gate": {
            "val_cache": {"seed": 0.3, "cccc": 0.6, "dddd": 0.8},
            "accepted": ["cccc", "dddd"], "rejected": [],
            "best_candidate_id": "dddd", "best_score": 0.8,
            "current_candidate_id": "dddd", "selection": "single"}}},
    ]
    (run / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (run / "config.json").write_text(json.dumps({"strategy": "default", "val_gate": True}))
    (run / "holdout.json").write_text(json.dumps({"winner": "dddd", "status": "not_applicable"}))

    winner = best(run)
    assert winner["candidate"] == "dddd"
    assert winner["score_basis"] == "val"
    audit = json.loads((run / "holdout.json").read_text())
    assert audit["winner"] == winner["candidate"]


def test_best_and_adopt_agree_custom_strategy(tmp_path):
    """For a custom strategy, best() and adopt() name the same candidate."""
    import json

    from refactory_packages.sympy_pack.mode import Exact

    run = tmp_path / "custom"
    run.mkdir()
    state = Exact().state_dict()
    entries = [
        {"event": "start", "mode": MODE,
         "config": {"strategy": "skillopt", "val_gate": False}},
        {"event": "candidate", "id": "seed", "parent": None, "edits": [], "state": state},
        {"event": "score", "id": "seed", "score": 0.5, "exit_ok": True},
        {"event": "candidate", "id": "aaaa", "parent": "seed",
         "edits": [{"op": "set_knob", "name": "skill", "value": "a"}], "state": state},
        {"event": "score", "id": "aaaa", "score": 0.51, "exit_ok": True},
        {"event": "candidate", "id": "bbbb", "parent": "seed",
         "edits": [{"op": "set_knob", "name": "skill", "value": "b"}], "state": state},
        {"event": "score", "id": "bbbb", "score": 0.8, "exit_ok": True},
        {"event": "strategy_state", "state": {
            "val_cache": {"seed": 0.6, "aaaa": 0.67, "bbbb": 0.6},
            "best_candidate_id": "aaaa", "current_candidate_id": "aaaa"}},
    ]
    (run / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (run / "config.json").write_text(json.dumps({"strategy": "skillopt", "val_gate": False}))
    (run / "holdout.json").write_text(json.dumps({"winner": "aaaa", "status": "not_applicable"}))

    winner = best(run)
    assert winner["candidate"] == "aaaa"
    result = adopt(run, as_name="agree_custom", project=tmp_path)
    assert result["candidate"] == winner["candidate"], (
        "adopt() and best() name different winners for a custom strategy"
    )


def test_a_run_with_no_journal_refuses(tmp_path):
    with pytest.raises(AdoptionError, match="nothing recorded a state"):
        best(tmp_path / "empty")


# ── adopting produces something new, and runs ──────────────────────────────
def test_the_adopted_mode_scores_what_the_winner_scored(finished_run, tmp_path):
    """The point of adopting: the artifact is the result, not a description of it.

    ``adopt`` reports the score the run compared, which is the winner's raw score
    minus the loop's size cost; running the adopted mode returns the raw score, so
    the two are compared against the report's own two numbers rather than assumed
    equal. What must hold is that the state carried across unchanged.
    """
    import json

    report = json.loads((finished_run / "report.json").read_text())
    result = adopt(finished_run, as_name="adopted_one", project=tmp_path)
    _, mode_class = registry.resolve(tmp_path, result["mode"])
    scored = mode_class().evaluate(tmp_path / "run")

    assert scored.score == report["raw_best_score"], (
        f"the adopted mode scores {scored.score} where the winner's raw score was "
        f"{report['raw_best_score']}; adopting did not carry the result across"
    )
    assert result["score"] == report["best_score"], (
        "adopt reports a score the run's own report does not, so the two disagree "
        "about what the winner was worth"
    )


def test_adopting_leaves_the_source_package_byte_identical(finished_run, tmp_path):
    """D15: a new artifact, never a mutation of its input."""
    source = ROOT / "refactory" / "refactory_packages" / "sympy_pack"
    before = _digest(source)
    adopt(finished_run, as_name="adopted_two", project=tmp_path)
    assert _digest(source) == before, (
        "adopting modified the package it adopted from, so the baseline is no "
        "longer measurable against it"
    )


def test_adopting_leaves_the_run_byte_identical(finished_run, tmp_path):
    """The other input. Adoption is a read of the run, not a step in it."""
    before = _digest(finished_run)
    adopt(finished_run, as_name="adopted_three", project=tmp_path)
    assert _digest(finished_run) == before, "adopting rewrote the run it read"


def test_the_adopted_package_records_where_it_came_from(finished_run, tmp_path):
    result = adopt(finished_run, as_name="adopted_four", project=tmp_path)
    recorded = (Path(result["package_root"]) / ADOPTED).read_text()
    assert result["candidate"] in recorded
    assert MODE in recorded
    assert str(finished_run) in recorded


def test_a_refused_adoption_leaves_no_package_behind(finished_run, tmp_path):
    """A half-written package is worse than none: it cannot be adopted over.

    Adopting never overwrites, so a residue from a failed attempt makes the name
    permanently unusable, and the catalogue warns about a package whose mode module
    was never written.
    """
    with pytest.raises(AdoptionError, match="has no mode"):
        adopt(finished_run, as_name="probe_residue", mode="sympy_pack/nope", project=tmp_path)
    assert not (tmp_path / ".factory" / "packages" / "probe_residue").exists()


def test_adopting_never_overwrites(finished_run, tmp_path):
    adopt(finished_run, as_name="adopted_five", project=tmp_path)
    with pytest.raises(AdoptionError, match="already exists"):
        adopt(finished_run, as_name="adopted_five", project=tmp_path)


def test_the_adopted_mode_is_registered_and_runnable_by_name(finished_run, tmp_path):
    """A mode nothing can find is the failure the previous system kept making."""
    result = adopt(finished_run, as_name="adopted_six", project=tmp_path)
    listed = {
        f"{package}/{mode['name']}"
        for package, modes in registry.catalogue(tmp_path).items()
        for mode in modes
    }
    assert result["mode"] in listed, (
        f"{result['mode']} was written but the registry does not list it: {sorted(listed)}"
    )


# ── adopt writes code, not a PINNED literal ──────────────────────────────


def test_adopted_mode_has_no_pinned_literal(finished_run, tmp_path):
    """The adopted mode.py must NOT have a PINNED dict literal."""
    result = adopt(finished_run, as_name="no_pinned", project=tmp_path)
    source = Path(result["package_root"], "mode.py").read_text()
    assert "PINNED" not in source, "adopt still writes a PINNED literal"
    assert "def build(self)" in source, "adopt does not write a build() method"
    assert "def declare(cls)" in source, "adopt does not write a declare() method"


# ── exact round-trip: adopted state_dict is byte-identical ───────────────


def test_adopted_state_dict_matches_winner(finished_run, tmp_path):
    """Adopting a winner and constructing the adopted mode must produce the same
    state_dict as the winner's state.  This is the fundamental guarantee: the code
    IS the state, and constructing from code reproduces the state exactly.

    ``render_declare`` sets the current value as the new default (the whole point of
    adopting), so ``spec.default`` moves; every other field — the value, the spec's
    kind/lo/hi/enum/frozen — stays identical.
    """
    winner = best(finished_run)
    result = adopt(finished_run, as_name="roundtrip_exact", project=tmp_path)
    _, mode_class = registry.resolve(tmp_path, result["mode"])
    adopted = mode_class()
    adopted_state = adopted.state_dict()
    assert adopted_state["graph"] == winner["state"]["graph"], (
        "the adopted mode's graph differs from the winner's"
    )
    for kname in winner["state"]["knobs"]:
        orig = winner["state"]["knobs"][kname]
        got = adopted_state["knobs"][kname]
        assert got["value"] == orig["value"], (
            f"knob {kname!r} value mismatch: {got['value']} != {orig['value']}"
        )
        orig_spec = {k: v for k, v in orig["spec"].items() if k != "default"}
        got_spec = {k: v for k, v in got["spec"].items() if k != "default"}
        assert got_spec == orig_spec, (
            f"knob {kname!r} spec (excluding default) mismatch"
        )
        assert got["spec"]["default"] == orig["value"], (
            f"knob {kname!r}: rendered default should equal the winner's value"
        )


def _make_structural_state(base_mode_cls, edit_ops):
    """Apply edit operations to a mode's state and return the edited state."""
    import copy

    from refactory_dsh.nn.edits import apply_edit

    mode = base_mode_cls()
    state = mode.state_dict()
    for edit in edit_ops:
        state = copy.deepcopy(state)
        state = apply_edit(state, edit)
    return state


def _adopt_state_roundtrip(state, package, mode_name, project):
    """Adopt a state dict and check that the constructed mode produces the same state.

    ``render_declare`` sets the value as the new default, so ``spec.default`` moves;
    every other field must stay identical.
    """
    from refactory_dsh.adopt import _mode_source

    source = _mode_source(package, mode_name, state, project)
    ns: dict = {}
    exec(compile(source, "<adopt>", "exec"), ns)
    adopted_cls = ns["Adopted"]
    adopted = adopted_cls()
    adopted_state = adopted.state_dict()
    assert adopted_state["graph"] == state["graph"], "graph mismatch after adopt round-trip"
    for kname in state["knobs"]:
        orig = state["knobs"][kname]
        got = adopted_state["knobs"][kname]
        assert got["value"] == orig["value"], (
            f"knob {kname!r} value: {got['value']} != {orig['value']}"
        )
        orig_spec = {k: v for k, v in orig["spec"].items() if k != "default"}
        got_spec = {k: v for k, v in got["spec"].items() if k != "default"}
        assert got_spec == orig_spec, f"knob {kname!r} spec (excluding default) mismatch"
    assert set(adopted_state["knobs"]) == set(state["knobs"]), "knob set mismatch"


def test_round_trip_seed_values_and_graph_preserved():
    """The seed state round-trips: knob values and graph are preserved, default
    moves to match the value (the point of adopting)."""
    from refactory_packages.sympy_pack.mode import Exact

    state = Exact().state_dict()
    _adopt_state_roundtrip(state, "sympy_pack", "exact", ROOT)


def test_round_trip_mutated_knob_value_preserved_default_updated():
    """A knob whose value was mutated round-trips: the new value is preserved and
    the rendered default equals that value."""
    import copy

    from refactory_packages.sympy_pack.mode import Exact

    state = Exact().state_dict()
    mutated = copy.deepcopy(state)
    for name, entry in mutated["knobs"].items():
        from refactory_dsh.nn.knob import Knob

        knob = Knob.from_spec(entry["spec"])
        alt = knob.alternatives(entry["value"])
        if alt:
            mutated["knobs"][name]["value"] = alt[0]
            break
    _adopt_state_roundtrip(mutated, "sympy_pack", "exact", ROOT)


def test_round_trip_added_node_graph_and_edges_preserved():
    """A structural edit (add_node) round-trips: the new node, its edges, and
    all knob values are preserved in the rendered code."""
    from refactory_dsh.nn.edits import apply
    from refactory_packages.counting_pack.mode import RandomWalk

    state = RandomWalk().state_dict()
    start = state["graph"]["start"]
    edited = apply(
        {"op": "add_node",
         "node": {"id": "extra_step", "kind": "op",
                  "call": "refactory_packages.counting_pack.ops:step_once"},
         "position": {"after": start}},
        state,
    )
    _adopt_state_roundtrip(dict(edited), "counting_pack", "random_walk", ROOT)


def test_round_trip_auto_system_prompt_knobs_values_preserved():
    """Auto system-prompt knobs round-trip: values match the winner, defaults
    update to the winner's value."""
    from refactory_packages.livemath.mode import SolverJudge

    state = SolverJudge().state_dict()
    auto_knobs = [k for k in state["knobs"] if "__system_prompt" in k]
    assert auto_knobs, "expected auto system-prompt knobs"
    _adopt_state_roundtrip(state, "livemath", "solver_judge", ROOT)


def test_round_trip_ports_inherited_from_parent():
    """Ports round-trip: the adopted mode inherits ports() from the parent class."""
    from refactory_packages.sympy_pack.mode import Exact

    state = Exact().state_dict()
    assert state["ports"], "expected ports on sympy_pack/exact"
    _adopt_state_roundtrip(state, "sympy_pack", "exact", ROOT)


# ── round-trip refusal: _verify_round_trip catches silent reverts ─────────


def _livemath_winner_state():
    """A livemath state with a tuned frozen system-prompt knob."""
    import copy

    from refactory_packages.livemath.mode import SolverJudge

    state = SolverJudge().state_dict()
    mutated = copy.deepcopy(state)
    mutated["knobs"]["solve_a__system_prompt"]["value"] = "You are terse."
    return mutated


def test_adopt_refuses_livemath_frozen_knob_revert(tmp_path):
    """Adopting a livemath winner with a tuned frozen system-prompt knob must
    refuse: ``_declared_entries`` silently reverts the value.  No package
    directory is left behind."""
    import json

    state = _livemath_winner_state()
    run = tmp_path / "runs" / "lm"
    run.mkdir(parents=True)
    entries = [
        {"event": "start", "mode": "livemath/solver_judge"},
        {"event": "candidate", "id": "seed", "parent": None, "edits": [], "state": state},
        {"event": "score", "id": "seed", "score": 0.7, "exit_ok": True},
    ]
    (run / "journal.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in entries)
    )
    (run / "holdout.json").write_text(
        json.dumps({"winner": "seed", "status": "not_applicable"})
    )
    dest = tmp_path / ".factory" / "packages" / "lm_adopted"
    with pytest.raises(AdoptionError, match="knob 'solve_a__system_prompt'"):
        adopt(run, as_name="lm_adopted", project=tmp_path)
    assert not dest.exists(), "package directory should be cleaned up on refusal"


# ── legacy PINNED packages still load ────────────────────────────────────


def _write_legacy_package(project: Path, name: str, source_package: str,
                          source_mode: str) -> None:
    """Write an old-style adopted package with a PINNED state dict literal."""
    import pprint

    pkg = registry.load(source_package, ROOT)
    mode_cls = next(m for m in pkg.modes if m.name == source_mode)
    state = mode_cls().state_dict()
    cls_name = mode_cls.__name__

    dest = registry.workspace_root(project) / name
    dest.mkdir(parents=True)
    (dest / "__init__.py").write_text(
        "from __future__ import annotations\n\n"
        "from refactory_dsh.nn import Package\n\n"
        "from .mode import Adopted\n\n"
        f"PACKAGE = Package(\n"
        f"    name={name!r},\n"
        f"    description='Legacy adopted package.',\n"
        "    modes=(Adopted,),\n"
        f"    ops={('refactory_packages.' + source_package + '.ops',)!r},\n"
        ")\n"
    )
    (dest / "mode.py").write_text(
        '"""An adopted mode: the winner of a run, pinned."""\n\n'
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n"
        f"from refactory_packages.{source_package}.mode import {cls_name}\n\n"
        f"PINNED: dict[str, Any] = {pprint.pformat(state, width=88, sort_dicts=True)}\n\n\n"
        f"class Adopted({cls_name}):\n"
        '    """The winner of a run, as a mode of its own."""\n\n'
        f"    name = {source_mode!r}\n"
        "    adopted = True\n\n"
        "    def __init__(self, state: dict[str, Any] | None = None) -> None:\n"
        "        super().__init__(state=state if state is not None else PINNED)\n"
    )
    registry.install_workspace(project)


def test_legacy_pinned_package_loads_and_runs(tmp_path):
    """Old adopted packages with a PINNED literal still construct and score."""
    _write_legacy_package(tmp_path, "legacy_test", "sympy_pack", "exact")
    loaded = registry.load("legacy_test", tmp_path)
    mode = loaded.modes[0]()
    state = mode.state_dict()
    assert state["graph"], "legacy pinned mode did not load a graph"
    assert state["knobs"] is not None, "legacy pinned mode did not load knobs"


def test_legacy_pinned_state_matches_original(tmp_path):
    """The legacy PINNED path produces the same state as the original mode."""
    from refactory_packages.sympy_pack.mode import Exact

    original_state = Exact().state_dict()
    _write_legacy_package(tmp_path, "legacy_exact", "sympy_pack", "exact")
    loaded = registry.load("legacy_exact", tmp_path)
    legacy = loaded.modes[0]()
    legacy_state = legacy.state_dict()
    assert legacy_state["graph"] == original_state["graph"]
    assert legacy_state["knobs"] == original_state["knobs"]


def test_verify_warns_on_legacy_pinned_package(tmp_path):
    """``package verify`` emits a WARN for legacy adopted packages with PINNED."""
    _write_legacy_package(tmp_path, "legacy_warn", "sympy_pack", "exact")
    findings = registry.verify(tmp_path, "legacy_warn")
    messages = findings.get("legacy_warn", [])
    warn_msgs = [m for m in messages if m.startswith("WARN:")]
    assert any("legacy adopted package with a pinned state" in m for m in warn_msgs), (
        f"expected a 'legacy adopted package with a pinned state' warning, got: {messages}"
    )
    error_msgs = [m for m in messages if not m.startswith("WARN:")]
    assert not error_msgs, f"legacy package should not have errors: {error_msgs}"


def test_verify_no_warn_on_non_adopted_module_with_pinned(tmp_path):
    """A module with a PINNED constant but no ``adopted = True`` class is not warned."""
    dest = registry.workspace_root(tmp_path) / "pinned_not_adopted"
    dest.mkdir(parents=True)
    (dest / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from .mode import MyMode\n\n"
        "PACKAGE = Package(name='pinned_not_adopted', description='test', modes=(MyMode,),\n"
        "    ops=('refactory_packages.sympy_pack.ops',))\n"
    )
    (dest / "mode.py").write_text(
        "from refactory_packages.sympy_pack.mode import Exact\n\n"
        "PINNED = {'fake': True}\n\n"
        "class MyMode(Exact):\n"
        "    name = 'not_adopted'\n"
    )
    registry.install_workspace(tmp_path)
    findings = registry.verify(tmp_path, "pinned_not_adopted")
    messages = findings.get("pinned_not_adopted", [])
    pinned_warns = [m for m in messages if "pinned" in m.lower()]
    assert not pinned_warns, f"non-adopted module should not warn: {messages}"


def test_verify_no_warn_on_new_adopted_package(finished_run, tmp_path):
    """New-style adopted packages (with rendered code) produce no PINNED warning."""
    adopt(finished_run, as_name="new_style", project=tmp_path)
    findings = registry.verify(tmp_path, "new_style")
    messages = findings.get("new_style", [])
    pinned_warns = [m for m in messages if "pinned" in m.lower()]
    assert not pinned_warns, f"new-style package should not warn about PINNED: {messages}"


# ── adopt-level regression: tampered source is caught ────────────────────


def test_dropped_knob_changes_state(finished_run, tmp_path):
    """Dropping a knob from the rendered declare() changes the constructed state."""
    winner = best(finished_run)
    result = adopt(finished_run, as_name="tamper_knob", project=tmp_path)
    pkg_root = Path(result["package_root"])
    source = (pkg_root / "mode.py").read_text()
    knob_names = sorted(winner["state"]["knobs"])
    assert knob_names, "need at least one knob"
    dropped = knob_names[0]
    # Drop the knob's entry from the rendered declare() dict by its AST node, not by
    # deleting lines: a wrapped Knob(...) call spans several lines.
    import ast

    tree = ast.parse(source)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keep = [(k, v) for k, v in zip(node.keys, node.values)
                    if not (isinstance(k, ast.Constant) and k.value == dropped)]
            if len(keep) != len(node.keys):
                node.keys = [k for k, _ in keep]
                node.values = [v for _, v in keep]
                found = True
    assert found, f"knob {dropped!r} not found in the rendered declare()"
    tampered = ast.unparse(tree) + "\n"
    ns: dict = {}
    exec(compile(tampered, "<tampered>", "exec"), ns)
    tampered_state = ns["Adopted"]().state_dict()
    assert dropped not in tampered_state["knobs"], (
        f"knob {dropped!r} should have been removed"
    )
    assert tampered_state["knobs"] != winner["state"]["knobs"]


def test_dropped_edge_changes_graph(finished_run, tmp_path):
    """Dropping an edge from the rendered build() changes the constructed graph."""
    winner = best(finished_run)
    result = adopt(finished_run, as_name="tamper_edge", project=tmp_path)
    pkg_root = Path(result["package_root"])
    source = (pkg_root / "mode.py").read_text()
    lines = source.splitlines()
    connect_lines = [i for i, line in enumerate(lines) if "graph.connect" in line]
    if not connect_lines:
        pytest.skip("no edges to drop")
    tampered = "\n".join(line for i, line in enumerate(lines) if i != connect_lines[0]) + "\n"
    ns: dict = {}
    exec(compile(tampered, "<tampered>", "exec"), ns)
    tampered_state = ns["Adopted"]().state_dict()
    assert tampered_state["graph"] != winner["state"]["graph"]


def test_dropped_node_changes_graph(finished_run, tmp_path):
    """Dropping a node from the rendered build() changes the constructed graph."""
    from refactory_dsh.render_mode import render_build, render_declare

    winner = best(finished_run)
    state = winner["state"]
    nodes = sorted(state["graph"]["nodes"])
    non_start = [n for n in nodes if n != state["graph"]["start"]]
    if not non_start:
        pytest.skip("no non-start nodes to drop")
    target = non_start[0]
    build_src = render_build(state)
    declare_src = render_declare(state)
    build_lines = build_src.splitlines()
    kept: list[str] = []
    skip_until_close = False
    pending_add: list[str] | None = None
    for line in build_lines:
        if skip_until_close:
            if "))" in line.strip():
                skip_until_close = False
            continue
        if pending_add is not None:
            if repr(target) in line:
                skip_until_close = True
                pending_add = None
                continue
            else:
                kept.extend(pending_add)
                pending_add = None
                kept.append(line)
                continue
        if "graph.add(Node(" in line:
            if repr(target) in line and "))" in line:
                continue
            if "))" not in line:
                pending_add = [line]
                continue
        if "graph.connect" in line and repr(target) in line:
            continue
        kept.append(line)
    if pending_add:
        kept.extend(pending_add)
    tampered_build = "\n".join(kept)
    source = (
        "from refactory_dsh.nn.graph import Graph, Node\n"
        "from refactory_dsh.nn.knob import Knob\n"
        "from refactory_dsh.nn.mode import Mode\n\n"
        "class _Tampered(Mode):\n"
        f"    name = 'tampered'\n\n"
        f"{declare_src}\n\n"
        f"{tampered_build}\n"
    )
    ns: dict = {}
    exec(compile(source, "<tampered>", "exec"), ns)
    tampered_state = ns["_Tampered"]().state_dict()
    assert target not in tampered_state["graph"]["nodes"]
    assert tampered_state["graph"] != state["graph"]


# ── parametrized: every shipped mode round-trips through adopt ───────────

def _all_shipped_modes():
    """Yield (package, mode_name) for every mode in the registry."""
    import pkgutil

    import refactory_packages

    from refactory_dsh import registry

    for pkgname in sorted(m.name for m in pkgutil.iter_modules(refactory_packages.__path__)):
        try:
            pkg = registry.load(pkgname, ROOT)
        except Exception:
            continue
        for cls in pkg.modes:
            yield pytest.param(pkgname, cls.name, id=f"{pkgname}/{cls.name}")


@pytest.mark.parametrize("package,mode_name", list(_all_shipped_modes()))
def test_shipped_mode_round_trips_through_adopt(package, mode_name):
    """Every shipped mode's seed state round-trips through the adopt renderer."""
    _adopt_state_roundtrip(
        registry.load(package, ROOT).modes[
            next(i for i, m in enumerate(registry.load(package, ROOT).modes)
                 if m.name == mode_name)
        ]().state_dict(),
        package,
        mode_name,
        ROOT,
    )


# ── CLI exit code: WARN-only → 0, FAIL → non-zero ───────────────────────


def test_verify_cli_warn_only_exits_zero(tmp_path):
    """``package verify`` on a legacy PINNED package exits 0 (warnings only)."""
    _write_legacy_package(tmp_path, "cli_warn", "sympy_pack", "exact")
    exit_code = registry.main(["verify", "cli_warn", "--project", str(tmp_path)])
    assert exit_code == 0, "WARN-only findings should exit 0"


def test_verify_cli_broken_package_exits_nonzero(tmp_path):
    """``package verify`` on a package that fails to import exits non-zero."""
    dest = registry.workspace_root(tmp_path) / "broken_pkg"
    dest.mkdir(parents=True)
    (dest / "__init__.py").write_text(
        "raise ImportError('intentionally broken')\n"
    )
    registry.install_workspace(tmp_path)
    exit_code = registry.main(["verify", "broken_pkg", "--project", str(tmp_path)])
    assert exit_code == 1, f"broken package should exit 1, got {exit_code}"


# ── the winner's own code is what is adopted ──────────────────────────────


def _rewrite_winner(finished_run: Path, root: Path, change) -> Path:  # type: ignore[no-untyped-def]
    """A copy of ``finished_run`` whose winner's journaled candidate ``change`` rewrote;
    every other entry and file as the run wrote it."""
    import json
    import shutil

    copy = root / "run"
    shutil.copytree(finished_run, copy)
    winner = best(copy)["candidate"]
    path = copy / "journal.jsonl"
    lines = []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("event") == "candidate" and str(entry.get("id")) == winner:
            entry = change(entry)
        lines.append(json.dumps(entry))
    path.write_text("\n".join(lines) + "\n")
    return copy


def _method_bodies(source: str, class_name: str) -> dict[str, str]:
    import ast

    tree = ast.parse(source)
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    return {node.name: ast.get_source_segment(source, node) or "" for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name in ("build", "declare")}


def _edited_state(state, *edits):  # type: ignore[no-untyped-def]
    """``state`` after ``edits``, applied as the search applies them: on graph data."""
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops import on_graph_data

    with on_graph_data():
        for edit in edits:
            state = nn_edits.apply(edit, state)
    return state


def _searched_source() -> str:
    return (ROOT / "refactory" / "refactory_packages" / "sympy_pack" / "mode.py").read_text()


def _class_lines(source: str, class_name: str) -> list[str]:
    import ast

    tree = ast.parse(source)
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    return source.splitlines()[cls.lineno - 1:cls.end_lineno]


def test_a_knob_winner_is_written_as_a_one_line_change_to_the_searched_code(
        finished_run, tmp_path):
    """The search ran on graph data; adopting writes the winner into a copy of the
    searched mode's own code as the smallest change. A changed setting is the one
    ``declare()`` default edited in place: every other line of the class is the
    author's, ``Adopted`` inherits build() and declare(), and ``.adopted.json`` says
    what was written and how. Fails when adopt re-renders the code from the state."""
    import difflib
    import json

    def edited(entry):  # type: ignore[no-untyped-def]
        return {**entry, "state": _edited_state(
            entry["state"], {"op": "set_knob", "name": "candidates", "value": 3})}

    run = _rewrite_winner(finished_run, tmp_path, edited)
    winner = best(run)
    result = adopt(run, as_name="minimal", project=tmp_path)
    assert result["route"] == "minimal" and "note" not in result
    written = Path(result["package_root"], "mode.py").read_text()
    assert "class Adopted(Exact):" in written
    # The adopted module lives in another package, so relative imports are absolute.
    assert "from .ops import" not in written
    assert "from refactory_packages.sympy_pack.ops import ROUTES" in written
    before = _class_lines(_searched_source(), "Exact")
    after = _class_lines(written, "Exact")
    changed = [line for line in difflib.unified_diff(before, after, lineterm="", n=0)
               if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    assert len([line for line in changed if line.startswith("-")]) == 1, changed
    assert all("3" in line for line in changed if line.startswith("+")), changed
    record = json.loads(Path(result["package_root"], ADOPTED).read_text())["writeback"]
    assert record["minimal"] is True
    assert {"description": "set knob 'candidates'", "tier": 1} in record["changes"]
    _, mode_class = registry.resolve(tmp_path, result["mode"])
    assert mode_class().state_dict()["knobs"]["candidates"]["value"] == 3
    assert "build" not in vars(mode_class) and "declare" not in vars(mode_class)
    assert mode_class().state_dict()["graph"] == winner["state"]["graph"]


def test_a_structural_winner_keeps_the_authors_build_and_appends_the_change(
        finished_run, tmp_path):
    """A node the search added goes after the author's construction, before
    ``return graph``; the author's own build() lines all stay, in order. Fails when
    the author's build() is replaced by a rendered one."""
    from refactory_dsh.nn import Node

    node = Node("note_taker", kind="agent", prompt_template="Summarize: {derive}",
                reads=("derive",), writes=("note_taker",))

    def edited(entry):  # type: ignore[no-untyped-def]
        return {**entry, "state": _edited_state(
            entry["state"],
            {"op": "add_node", "node": node.to_state(), "position": {"detached": True}},
            {"op": "add_edge", "source": "derive", "target": "note_taker"})}

    run = _rewrite_winner(finished_run, tmp_path, edited)
    winner = best(run)
    result = adopt(run, as_name="structural", project=tmp_path)
    assert result["route"] == "minimal", result.get("note")
    written = Path(result["package_root"], "mode.py").read_text()
    original_build = _method_bodies(_searched_source(), "Exact")["build"].splitlines()
    written_build = _method_bodies(written, "Exact")["build"].splitlines()
    # Everything before ``return graph`` is the author's, unchanged; the change follows.
    head = original_build[:-1]
    assert original_build[-1].strip() == "return graph"
    assert written_build[:len(head)] == head
    assert written_build[-1].strip() == "return graph"
    assert "note_taker" in _method_bodies(written, "Exact")["build"]
    _, mode_class = registry.resolve(tmp_path, result["mode"])
    assert mode_class().state_dict()["graph"] == winner["state"]["graph"]


def test_flatten_renders_build_and_declare_whole_and_says_so(finished_run, tmp_path):
    """``flatten`` asks for the whole render: the adopted class subclasses the searched
    one with a rendered build() and declare(), and the result says so. Fails when the
    flag is ignored or the render is silent."""
    from refactory_dsh.adopt import FLATTENED_NOTE

    result = adopt(finished_run, as_name="flat", project=tmp_path, flatten=True)
    assert result["route"] == "flattened" and result["note"] == FLATTENED_NOTE
    written = Path(result["package_root"], "mode.py").read_text()
    assert "class Adopted(Exact):" in written and "class Exact(" not in written
    _, mode_class = registry.resolve(tmp_path, result["mode"])
    assert mode_class().state_dict()["graph"] == best(finished_run)["state"]["graph"]


def test_a_winner_that_cannot_be_written_as_a_change_is_rendered_with_the_reason(
        finished_run, tmp_path, monkeypatch):
    """When the change cannot be written so that the copy builds the winner, adopt
    falls back to the whole render and names why, in the result and the record.
    Fails when the fallback is silent or the adoption is refused."""
    import json

    from refactory_dsh import writeback

    def refuse(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise ValueError("knob 'x' is not declared by the mode's code")

    monkeypatch.setattr(writeback, "write_back", refuse)
    result = adopt(finished_run, as_name="fell_back", project=tmp_path)
    assert result["route"] == "flattened"
    assert result["note"].endswith("knob 'x' is not declared by the mode's code")
    record = json.loads(Path(result["package_root"], ADOPTED).read_text())["writeback"]
    assert record == {"minimal": False, "reason": "the change could not be written: "
                                                   "knob 'x' is not declared by the mode's code"}


def test_a_winner_journaled_with_code_is_adopted_from_its_state(finished_run, tmp_path):
    """A run journaled while edits were code patches carries ``source`` beside
    ``state``. It is adopted the same way: the journaled code is not used, the state
    is written into the searched mode's code. Fails when such a run cannot be adopted
    or when adopt trusts the journaled code over the state."""
    def with_code(entry):  # type: ignore[no-untyped-def]
        return {**entry, "source": "this is not the winner's code\n",
                "class_name": "Exact", "package": "refactory_packages.sympy_pack",
                "run_inputs": {"problems": 99}}

    run = _rewrite_winner(finished_run, tmp_path, with_code)
    result = adopt(run, as_name="legacy", project=tmp_path)
    assert result["route"] == "minimal"
    written = Path(result["package_root"], "mode.py").read_text()
    assert "this is not the winner's code" not in written and "99" not in written
    _, mode_class = registry.resolve(tmp_path, result["mode"])
    assert mode_class().state_dict()["graph"] == best(run)["state"]["graph"]


def test_writeback_fallback_is_recorded_in_adopted_json(finished_run, tmp_path, monkeypatch):
    """When minimal write-back fails, adopt uses the full re-render and
    records ``"minimal": false`` with a reason in .adopted.json.
    Fails when the fallback is silent."""
    import json
    import refactory_dsh.adopt as adopt_mod

    monkeypatch.setattr(adopt_mod, "_try_writeback", lambda *a, **kw: None)

    result = adopt(finished_run, as_name="fallback_recorded", project=tmp_path)
    adopted = json.loads(Path(result["package_root"], ".adopted.json").read_text())
    assert "writeback" in adopted, ".adopted.json must record the writeback outcome"
    assert adopted["writeback"]["minimal"] is False
    assert "reason" in adopted["writeback"]


def test_adopt_passes_the_winners_score_basis_on(finished_run, tmp_path, monkeypatch):
    """A gated winner's score is its val score (``score_basis: "val"``): ``adopt`` passes
    that on, so ``refactory adopt``'s line sets it beside the seed's val score."""
    from refactory_dsh import adopt as adopt_module

    picked = adopt_module.best
    monkeypatch.setattr(adopt_module, "best",
                        lambda root, *a, **k: {**picked(root, *a, **k), "score_basis": "val"})
    result = adopt(finished_run, as_name="adopted_basis", project=tmp_path)
    assert result["score_basis"] == "val"
