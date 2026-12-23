"""The structure-then-knobs driver (scripts/structure_then_knobs.py): its reading of run
folders, its statistics and carry rule, and its resume, on fixture journals. The
driver's runs are ordinary `refactory` commands; here a fake runner writes the folders
they would leave."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "structure_then_knobs.py"
spec = importlib.util.spec_from_file_location("structure_then_knobs", SCRIPT)
stk = importlib.util.module_from_spec(spec)
sys.modules["structure_then_knobs"] = stk  # dataclasses look their module up
spec.loader.exec_module(stk)  # type: ignore[union-attr]


def _write(run: Path, events: list[dict], config: dict | None = None) -> Path:
    run.mkdir(parents=True, exist_ok=True)
    (run / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (run / "config.json").write_text(json.dumps(config or {"mode": "m/x", "seed": 0}))
    return run


def _tuned(run: Path, *, val: dict[str, float], test: dict[str, float], seed: int = 0,
           winner: str = "w", config: dict | None = None, edits: list | None = None) -> Path:
    events = [
        {"event": "candidate", "id": "s", "edits": []},
        {"event": "candidate", "id": winner, "edits": edits or []},
        {"event": "train_records", "id": "s", "records": [{}, {}]},
        {"event": "part_result", "id": winner, "part": "val",
         "result": {"item_scores": [[k, v, 1] for k, v in val.items()]}},
        {"event": "checkpoint", "applied": winner, "best_val": sum(val.values()) / len(val)},
        {"event": "bound", "bound": "patience_exhausted"},
        {"event": "part_result", "id": winner, "part": "test",
         "result": {"item_scores": [[k, v, 1] for k, v in test.items()]}},
        {"event": "final_evaluation", "action": "baseline_test", "score": 0.1},
        {"event": "final_evaluation", "action": "best_test", "candidate": winner},
    ]
    _write(run, events, {"mode": "m/x", "seed": seed, **(config or {})})
    (run / "reroll.json").write_text(json.dumps({"item_scores": val}))
    # As on the lab: a project folder outside git records no commit.
    (run / "report.json").write_text(json.dumps({"exit_ok": True, "error": None,
                                                 "run_record": {"git": {"commit": None}}}))
    return run


# ── reading runs ──────────────────────────────────────────────────────────


def test_best_test_follows_the_named_candidate(tmp_path):
    run = _write(tmp_path / "r", [
        {"event": "part_result", "id": "seed", "part": "test",
         "result": {"item_scores": [["a", 0.0, 1]]}},
        {"event": "part_result", "id": "best", "part": "test",
         "result": {"item_scores": [["a", 1.0, 1]]}},
        {"event": "final_evaluation", "step_type": "test_eval", "action": "baseline_test",
         "score": 0.0, "candidate": "seed"},
        {"event": "final_evaluation", "step_type": "test_eval", "action": "best_test",
         "score": 1.0, "candidate": "best"}])
    assert stk.best_test_items(run) == {"a": 1.0}
    assert not stk.test_done(_write(tmp_path / "none", []))


def test_a_seed_that_won_takes_its_baseline_roll(tmp_path):
    # The shape FinalEvaluation journals when the seed is the best (lab run, 12-21):
    # best_test is reused from baseline_test and names no candidate; the final
    # (latest checkpoint) is a different candidate.
    run = _write(tmp_path / "r", [
        {"event": "part_result", "id": "latest", "part": "test",
         "result": {"item_scores": [["a", 0.0, 1]]}},
        {"event": "part_result", "id": "seed", "part": "test",
         "result": {"item_scores": [["a", 1.0, 1]]}},
        {"event": "final_evaluation", "step_type": "test_eval", "action": "baseline_test",
         "score": 1.0, "candidate": "seed"},
        {"event": "final_evaluation", "step_type": "test_eval",
         "action": "best_test_reused", "score": 1.0},
        {"event": "final_evaluation", "step_type": "test_eval", "action": "final_test",
         "score": 0.0, "candidate": "latest"}])
    assert stk.best_test_items(run) == {"a": 1.0}


def test_the_commit_guard_is_lifted_only_for_a_run_without_a_commit(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    assert stk.unguarded(run) == []  # no report: unknown, the guard decides
    (run / "report.json").write_text(json.dumps({"run_record": {"git": {"commit": None}}}))
    assert stk.unguarded(run) == ["--force"]
    (run / "report.json").write_text(json.dumps({"run_record": {"git": {"commit": "abc"}}}))
    assert stk.unguarded(run) == []


def test_best_test_reads_the_first_test_pass(tmp_path):
    run = _tuned(tmp_path / "r", val={"a": 1.0}, test={"c": 1.0})
    with (run / "journal.jsonl").open("a") as f:
        f.write(json.dumps({"event": "part_result", "id": "w", "part": "test",
                            "result": {"item_scores": [["c", 0.0, 1]]}}) + "\n")
    assert stk.best_test_items(run) == {"c": 1.0}


def test_the_chart_csv_equals_the_journal_checkpoints(tmp_path):
    run = _tuned(tmp_path / "r", val={"a": 1.0, "b": 0.0}, test={"c": 1.0})
    assert stk.checkpoint_curve(run) == [(4, 0.5)]  # 2 train records + 2 val items


def test_a_rescore_part_result_is_not_counted_in_the_chart(tmp_path):
    run = _write(tmp_path / "r", [
        {"event": "part_result", "part": "val", "result": {"item_scores": [["a", 1, 1]]}},
        {"event": "part_result", "part": "val",
         "result": {"rescore": True, "item_scores": [["a", 1, 1]]}},
        {"event": "checkpoint", "best_val": 1.0}])
    assert stk.checkpoint_curve(run) == [(1, 1.0)]


def test_the_new_step_edit_must_be_applied(tmp_path):
    applied = _tuned(tmp_path / "a", val={"a": 1.0}, test={},
                     edits=[{"op": "set_knob", "name": "new_task", "value": "x"}])
    other = _tuned(tmp_path / "b", val={"a": 1.0}, test={},
                   edits=[{"op": "set_knob", "name": "old_task", "value": "x"}])
    assert stk.applied_new_step_edit(applied, {"new_task"})
    assert not stk.applied_new_step_edit(other, {"new_task"})
    assert stk.applied_new_step_edit(other, set())  # unchanged branch: nothing to check


def test_tuning_runs_with_different_settings_are_refused(tmp_path):
    a = _tuned(tmp_path / "a", val={"a": 1.0}, test={}, seed=0, config={"epochs": 6})
    b = _tuned(tmp_path / "b", val={"a": 1.0}, test={}, seed=1, config={"epochs": 6})
    stk.check_identical_settings([a, b])  # mode and seed are exempt
    c = _tuned(tmp_path / "c", val={"a": 1.0}, test={}, seed=2, config={"epochs": 5})
    with pytest.raises(SystemExit, match="epochs"):
        stk.check_identical_settings([a, c])


def _profile(mode: str, *, routing: str = "r1", epochs: int = 6, inputs: str = "x",
             contract: str = "c", task: str = "t") -> dict:
    """A resolved profile shaped as `profiles.resolve` writes it (lab run, 12-22)."""
    return {"schema_version": 1, "profile": "p", "mode": mode, "context_hash": f"h-{mode}",
            "settings": {"epochs": epochs}, "worker_configuration": {"model": "m"},
            "contract": contract,
            "evaluation_context": {"mode": mode, "seed_state": f"s-{mode}",
                                   "implementation": f"i-{mode}",
                                   "dependencies": {"task:pkg": task,
                                                    **({"snippet": f"d-{mode}"}
                                                       if "c1" in mode else {})},
                                   "routing": routing, "inputs": inputs, "contract": contract,
                                   "settings": {"epochs": epochs}}}


def test_branches_tuning_different_packages_share_settings(tmp_path):
    runs = [_tuned(tmp_path / m, val={"a": 1.0}, test={},
                   config={"mode": m, "resolved_profile": _profile(m)})
            for m in ("stk_out_c0/steps", "stk_out_c1_0/steps", "stk_out_c1_1/steps")]
    stk.check_identical_settings(runs)  # only what describes each package differs


@pytest.mark.parametrize("changed", [{"routing": "r2"}, {"epochs": 5}, {"inputs": "y"},
                                     {"contract": "d"}, {"task": "t2"}])
def test_a_branch_tuned_with_other_settings_is_refused_despite_the_profile_exemption(
        tmp_path, changed):
    a = _tuned(tmp_path / "a", val={"a": 1.0}, test={},
               config={"mode": "stk_out_c0/steps", "resolved_profile": _profile("stk_out_c0/steps")})
    b = _tuned(tmp_path / "b", val={"a": 1.0}, test={},
               config={"mode": "stk_out_c1_0/steps",
                       "resolved_profile": _profile("stk_out_c1_0/steps", **changed)})
    with pytest.raises(SystemExit, match="resolved_profile"):
        stk.check_identical_settings([a, b])


# ── statistics and the carry rule ─────────────────────────────────────────


def test_compare_pairs_by_item_and_survives_a_dropped_item():
    structured = [{"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 1.0, "b": 0.0}]
    unchanged = [{"b": 0.0, "a": 0.0, "c": 0.0}, {"a": 0.0, "b": 0.0, "c": 0.0}]
    result = stk.compare(structured, unchanged)
    # seed means: a 1-0, b 0.5-0, c 1-0 (seed 2 lacked c)
    assert result["n_paired"] == 3
    assert result["net_items"] == 2.5
    assert result["per_seed_deltas"] == [1.0, 0.5]


def _cmp(mean, p, net):
    return {"mean_diff": mean, "p_value": p, "net_items": net}


def test_carry_needs_holm_a_positive_mean_and_the_noise_bar():
    s = stk.Settings(noise_bar_items=4)
    # Holm over two: 0.01*2 = 0.02 < 0.10 -> carried
    assert stk.decide({"agent_0": _cmp(0.2, 0.01, 8), "code_1": _cmp(0.1, 0.5, 4)}, s) == "agent_0"
    # below the noise bar
    assert stk.decide({"agent_0": _cmp(0.2, 0.01, 3), "code_1": _cmp(0.1, 0.5, 4)}, s) is None
    # negative, even with the noise bar off
    assert stk.decide({"agent_0": _cmp(-0.2, 0.01, -8)}, stk.Settings(noise_bar_items=-99)) is None
    # Holm: 0.06*2 = 0.12 >= 0.10 although raw p passes
    assert stk.decide({"agent_0": _cmp(0.2, 0.06, 8), "code_1": _cmp(0.1, 0.9, 4)}, s) is None
    # two pass: the larger mean is carried
    both = {"agent_0": _cmp(0.2, 0.01, 8), "code_1": _cmp(0.3, 0.01, 9)}
    assert stk.decide(both, s) == "code_1"
    assert both["agent_0"]["holm_p"] == 0.02


def test_the_median_seed_is_carried():
    assert stk.median_seed([0.5, 0.2, 0.9]) == 0
    assert stk.median_seed([0.5, 0.2, 0.9, 0.7]) == 0  # lower median of four


def test_the_power_line_names_the_val_size():
    assert "38 val items" in stk.power_line(38) and "28-31%" in stk.power_line(38)


def test_settings_are_validated():
    with pytest.raises(SystemExit):
        stk.Settings(removals=4, variants=3).validate()
    with pytest.raises(SystemExit):
        stk.Settings(schedule="sometimes").validate()
    assert stk.Settings(schedule="alternate").tune_epochs == 3
    assert stk.Settings().tune_epochs == 6


# ── the driver end to end, with a fake runner ─────────────────────────────


class FakeCli:
    """Writes the folders the commands would leave. ``scores`` maps a mode to its
    per-item val/test scores; ``fail_final_eval`` keeps final-eval from scoring test."""

    def __init__(self, scores: dict[str, dict[str, float]], kept: list[dict],
                 fail_final_eval: bool = False, unfinished: bool = False,
                 structure_end: str = "structure_complete", save_state: bool = True) -> None:
        self.scores, self.kept, self.calls = scores, kept, []
        self.fail_final_eval, self.unfinished = fail_final_eval, unfinished
        self.structure_end, self.save_state = structure_end, save_state

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        verb = args[0]
        if verb == "optimize":
            run = Path(args[args.index("--runs-root") + 1])
            mode = args[1]
            if "--strategy" in args:
                _write(run, [
                    {"event": "candidate", "id": "p", "state": {"graph": {"nodes": {"a": {}}}}},
                    *[{"event": "candidate", "id": k["candidate"],
                       "state": {"graph": {"nodes": {"a": {}, k["candidate"]: {}}}}}
                      for k in self.kept],
                    *([{"event": "strategy_state", "state": {
                        "kept": self.kept, "additions_wanted": 2, "removals_wanted": 1,
                        "additions_kept": sum(k["kind"] != "removal" for k in self.kept),
                        "removals_kept": sum(k["kind"] == "removal" for k in self.kept)}}]
                      if self.structure_end == "structure_complete" and self.save_state else []),
                    {"event": "bound", "bound": self.structure_end}])
                ok = self.structure_end == "structure_complete"
                (run / "report.json").write_text(json.dumps(
                    {"exit_ok": ok, "error": None if ok else self.structure_end}))
                if not ok:  # as the CLI does
                    raise SystemExit("refactory optimize failed (1)")
                return ""
            seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 0
            items = self.scores[mode]
            if self.unfinished and not (run / "journal.jsonl").is_file():
                _write(run, [{"event": "candidate", "id": "s", "edits": []}],
                       {"mode": mode, "seed": seed})
                raise SystemExit("refactory optimize failed (-9)")  # killed mid-search
            _tuned(run, val=items, test=items, seed=seed, config={"mode": mode})
            (run / "reroll.json").unlink()
            if self.fail_final_eval:
                lines = (run / "journal.jsonl").read_text().splitlines()[:-1]
                (run / "journal.jsonl").write_text("\n".join(lines) + "\n")
        elif verb == "final-eval":
            return ""
        elif verb == "rescore":
            run = Path(args[args.index("--run") + 1])
            mode = json.loads((run / "config.json").read_text())["mode"]
            return json.dumps({"item_scores": self.scores[mode]})
        return ""


def _driver(tmp_path, fake, **settings):
    s = stk.Settings(**{"schedule": "alternate", "seeds": 2, "cycles": 1, "variants": 2,
                        "removals": 0, "noise_bar_items": 1, **settings})
    d = stk.Driver("pkg/m", "base", tmp_path / "out", tmp_path, s, runner=fake)
    d.profiles = lambda: ("base-stk-structure", "base-stk-tune")  # type: ignore[method-assign]
    d.adopt = lambda run, name, cand: f"{name}/m"  # type: ignore[method-assign]
    return d


ITEMS_LOW = {str(i): 0.0 for i in range(12)}
ITEMS_HIGH = {str(i): 1.0 for i in range(12)}


def test_the_driver_carries_a_structure_that_beats_unchanged(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_LOW, "stk_out_c1_0/m": ITEMS_HIGH, "stk_out_c1_1/m": ITEMS_LOW},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"},
                         {"candidate": "c1", "kind": "code", "anchor": "insert"}])
    report = _driver(tmp_path, fake).run()
    cycle = report["cycles"][0]
    assert cycle["carried"] == "agent_0"
    assert cycle["val_comparison"]["agent_0"]["net_items"] == 12
    assert cycle["val_comparison"]["code_1"]["net_items"] == 0
    out = tmp_path / "out"
    assert (out / "chart.svg").is_file() and (out / "report.md").is_file()
    csv = (out / "chart.csv").read_text().splitlines()
    assert csv[0] == "cycle,branch,kind,seed,rollouts,best_val" and len(csv) == 1 + 3 * 2
    # The fixture runs record no commit: every rescore lifts the commit guard.
    rescores = [c for c in fake.calls if c[0] == "rescore"]
    assert rescores and all("--force" in c for c in rescores)
    tunes = [c for c in fake.calls if c[0] == "optimize" and "--strategy" not in c]
    assert len(tunes) == 3 * 2
    assert all("--profile" in c and c[c.index("--profile") + 1] == "base-stk-tune" for c in tunes)


def test_a_structure_step_that_did_not_finish_stops_the_driver(tmp_path):
    """Not "no structure helps": a crashed structure step saved no kept list."""
    fake = FakeCli({"pkg/m": ITEMS_LOW},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}],
                   structure_end="CancelledError: model client closed")
    with pytest.raises(SystemExit, match="optimize failed"):
        _driver(tmp_path, fake).run()
    assert not any(c[0] == "optimize" and "--strategy" not in c for c in fake.calls)


def test_a_structure_step_without_a_kept_list_stops_the_driver(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_LOW}, kept=[], save_state=False)
    with pytest.raises(SystemExit, match="saved no kept list"):
        _driver(tmp_path, fake).run()


@pytest.mark.parametrize("bounds, ended", [
    (["patience_exhausted"], True), (["epochs"], True), (["evaluations"], True),
    (["rollouts"], True), (["structure_complete"], True), ([], False),
    (["CancelledError: closed"], False), (["patience_exhausted", ""], False),
    (["", "epochs"], True)])
def test_only_a_normal_end_counts_as_a_finished_search(tmp_path, bounds, ended):
    run = _write(tmp_path / "r", [{"event": "bound", "bound": b} for b in bounds])
    assert stk.search_ended(run) is ended


def test_a_search_cut_short_is_resumed_before_test_scoring(tmp_path):
    calls: list[list[str]] = []
    run = _write(tmp_path / "r", [{"event": "candidate", "id": "s", "edits": []},
                                  {"event": "bound", "bound": "CancelledError: closed"}],
                 {"mode": "pkg/m", "seed": 0})
    d = _driver(tmp_path, calls.append)
    with pytest.raises(SystemExit, match="its search did not end; it is not test-scored"):
        d.finish(run)
    assert calls == []
    with pytest.raises(SystemExit, match="its search did not end"):
        d.optimize("pkg/m", "p", run)  # this runner ends nothing
    assert calls and "--resume" in calls[0]


def _failed_report(run: Path, error: str) -> None:
    (run / "report.json").write_text(json.dumps({"exit_ok": False, "error": error,
                                                 "run_record": {"git": {"commit": None}}}))


def test_a_rerun_driver_refuses_a_finished_run_that_failed(tmp_path):
    """The first launch stops on the run's exit 1; a second launch must not take the
    run as tuned because its journal ended and holds test scores."""
    run = _tuned(tmp_path / "r", val={"a": 1.0}, test={"a": 1.0})
    _failed_report(run, "every optimizer call failed")
    calls: list[list[str]] = []
    with pytest.raises(SystemExit, match="every optimizer call failed"):
        _driver(tmp_path, calls.append).optimize("pkg/m", "p", run)
    assert calls == []


def test_an_overfit_tuning_run_is_kept_and_recorded(tmp_path):
    def cli(args):
        out = fake(args)
        if args[0] == "optimize" and "--strategy" not in args and "stk_out_c1_0" in args[1]:
            _failed_report(Path(args[args.index("--runs-root") + 1]),
                           "the winner overfit (val 0.9, test 0.1)")
            raise SystemExit("refactory optimize failed (1)")
        return out
    fake = FakeCli({"pkg/m": ITEMS_LOW, "stk_out_c1_0/m": ITEMS_HIGH},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}])
    report = _driver(tmp_path, cli).run()
    cycle = report["cycles"][0]
    assert len(cycle["overfit_runs"]) == 2 and all("agent_0" in r for r in cycle["overfit_runs"])
    assert "Runs whose winner overfit" in (tmp_path / "out" / "report.md").read_text()


def test_the_report_says_what_the_structure_step_kept_and_a_removal_tie(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_LOW, "stk_out_c1_0/m": ITEMS_LOW, "stk_out_c1_1/m": ITEMS_LOW},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"},
                         {"candidate": "c1", "kind": "removal", "anchor": "remove"}])
    _driver(tmp_path, fake).run()
    md = (tmp_path / "out" / "report.md").read_text()
    assert "Structure step kept 1/2 additions and 1/1 removals" in md
    assert "Removal removal_1: no detected loss, with 12 val items" in md
    svg = (tmp_path / "out" / "chart.svg").read_text()
    assert svg.count("</circle>") == 6  # re-rolled val and test, per branch
    assert svg.count(" re-rolled val 0.") == 3 and svg.count(" test 0.") == 3
    assert svg.count("<title>plateau stop</title>") == 3


def test_a_search_that_fails_before_it_ends_stops_the_driver(tmp_path):
    def broken(args):
        raise SystemExit("refactory optimize failed (1)")
    d = _driver(tmp_path, broken)
    with pytest.raises(SystemExit, match="optimize failed"):
        d.optimize("pkg/m", "p", tmp_path / "r")


def test_the_driver_stops_when_no_structure_beats_unchanged(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_HIGH, "stk_out_c1_0/m": ITEMS_LOW},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}])
    report = _driver(tmp_path, fake).run()
    assert report["cycles"][0]["carried"] is None


def test_keep_going_runs_every_cycle_from_the_tuned_unchanged_branch(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_HIGH, "stk_out_c1_0/m": ITEMS_LOW,
                    "stk_out_c1_carry/m": ITEMS_HIGH, "stk_out_c2_0/m": ITEMS_LOW},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}])
    report = _driver(tmp_path, fake, cycles=2, keep_going=True).run()
    assert [c["cycle"] for c in report["cycles"]] == [1, 2]
    assert [c["carried"] for c in report["cycles"]] == [None, None]
    assert [c.get("continued") for c in report["cycles"]] == ["unchanged", "unchanged"]
    assert report["cycles"][1]["start"] == "stk_out_c1_carry/m"
    md = (tmp_path / "out" / "report.md").read_text()
    assert md.count("Carried: none (continued with the tuned unchanged branch)") == 2


def test_without_keep_going_a_cycle_with_no_carry_ends_the_run(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_HIGH, "stk_out_c1_0/m": ITEMS_LOW},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}])
    report = _driver(tmp_path, fake, cycles=2).run()
    assert len(report["cycles"]) == 1 and "carried_package" not in report["cycles"][0]


def test_keep_going_is_a_cli_switch(monkeypatch):
    seen = []

    class Stop(Exception):
        pass

    def fake(mode, profile, out, project, settings):
        seen.append(settings.keep_going)
        raise Stop

    monkeypatch.setattr(stk, "Driver", fake)
    for argv in (["--keep-going"], ["--no-keep-going"], []):
        with pytest.raises(Stop):
            stk.main(["--mode", "m", "--profile", "p", "--out", "o", *argv])
    assert seen == [True, False, False]


def test_the_driver_resumes_without_rerunning_finished_runs(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_LOW, "stk_out_c1_0/m": ITEMS_HIGH},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}])
    _driver(tmp_path, fake).run()
    first = len(fake.calls)
    again = FakeCli(fake.scores, fake.kept)
    _driver(tmp_path, again).run()
    assert [c[0] for c in again.calls] == [], again.calls[:3]
    assert first > 0


def test_a_run_without_test_scores_is_resumed_then_final_evaluated_then_fails(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_LOW, "stk_out_c1_0/m": ITEMS_HIGH},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}],
                   fail_final_eval=True)
    with pytest.raises(SystemExit, match="no test scores"):
        _driver(tmp_path, fake).run()
    assert any(c[0] == "final-eval" and "--force" in c for c in fake.calls)


def test_an_unfinished_search_is_resumed_before_final_eval(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_LOW, "stk_out_c1_0/m": ITEMS_HIGH},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}],
                   unfinished=True)
    stops = 0
    while True:  # every tuning run is killed once; the driver is relaunched each time
        try:
            _driver(tmp_path, fake).run()
            break
        except SystemExit as stop:
            assert "-9" in str(stop)
            stops += 1
            assert stops <= 4
    assert stops == 4  # 2 branches x 2 seeds
    resumed = [c for c in fake.calls if c[0] == "optimize" and "--resume" in c]
    assert resumed and not any(c[0] == "final-eval" for c in fake.calls)


def test_settings_are_fixed_for_the_life_of_an_out_folder(tmp_path):
    fake = FakeCli({"pkg/m": ITEMS_LOW, "stk_out_c1_0/m": ITEMS_HIGH},
                   kept=[{"candidate": "c0", "kind": "agent", "anchor": "insert"}])
    _driver(tmp_path, fake).run()
    with pytest.raises(SystemExit, match="other settings"):
        _driver(tmp_path, FakeCli(fake.scores, fake.kept), patience=5).run()


def test_only_the_tuning_profile_names_checkpoint_selection(tmp_path):
    """checkpoint is the default loop's alone (a structure_step run is refused with
    it), so the structure profile leaves selection to its strategy's default."""
    from refactory_dsh import profiles
    from refactory_dsh.loop.config import default_selection

    profiles.save(tmp_path, "base", {"settings": {"selection": "checkpoint"}})
    s = stk.Settings(schedule="saturate", seeds=1, cycles=1)
    structure, tune = stk.Driver("pkg/m", "base", tmp_path / "out", tmp_path, s).profiles()
    picked = profiles.load(tmp_path, structure)["settings"]["selection"]
    assert picked in ("", default_selection("structure_step", "autoresearch"))
    assert profiles.load(tmp_path, tune)["settings"]["selection"] == "checkpoint"


def test_package_names_carry_the_output_folders_name(tmp_path):
    d = stk.Driver("pkg/m", "base", tmp_path / "runs" / "cap-C", tmp_path, stk.Settings())
    assert d.tag == "stk_cap_c"


def _adopted(tmp_path, name, run, candidate):
    pkg = tmp_path / ".factory" / "packages" / name
    pkg.mkdir(parents=True)
    (pkg / ".adopted.json").write_text(json.dumps({"run": str(run), "candidate": candidate}))


def test_a_package_another_run_adopted_is_refused_not_reused(tmp_path):
    _adopted(tmp_path, "stk_out_c1_0", tmp_path / "other-experiment", "c0")
    calls = []
    d = stk.Driver("pkg/m", "base", tmp_path / "out", tmp_path, stk.Settings(),
                   runner=lambda args: calls.append(args) or "")
    with pytest.raises(SystemExit, match="adopted from .*other-experiment"):
        d.adopt(tmp_path / "out" / "cycle-1" / "structure", "stk_out_c1_0", "c0")
    _adopted(tmp_path, "stk_out_c1_1", tmp_path / "out" / "cycle-1" / "structure", "c9")
    with pytest.raises(SystemExit, match="candidate c9"):
        d.adopt(tmp_path / "out" / "cycle-1" / "structure", "stk_out_c1_1", "c1")
    assert calls == []


def test_a_rerun_takes_its_own_adoption_without_adopting_again(tmp_path, monkeypatch):
    from refactory_dsh import registry

    run = tmp_path / "out" / "cycle-1" / "structure"
    _adopted(tmp_path, "stk_out_c1_0", run, "c0")
    monkeypatch.setattr(registry, "load", lambda name, project: type(
        "P", (), {"modes": [type("M", (), {"name": "m"})()]})())
    calls = []
    d = stk.Driver("pkg/m", "base", tmp_path / "out", tmp_path, stk.Settings(),
                   runner=lambda args: calls.append(args) or "")
    assert d.adopt(run, "stk_out_c1_0", "c0") == "stk_out_c1_0/m"
    assert calls == []
