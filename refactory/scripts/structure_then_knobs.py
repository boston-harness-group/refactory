#!/usr/bin/env python3
"""Structure, then knobs: an experiment driver (spec: structure-then-knobs).

Each cycle tries structural changes and tunes every branch the same way, the
unchanged graph included, then compares each structure with the tuned unchanged
graph:

1. **Structure step:** one ``structure_step`` run from the cycle's package keeps up to
   ``variants`` one-change candidates (``removals`` of them removals), each a different
   kind of step.
2. **Tuning:** every branch (unchanged + each kept structure, written with
   ``adopt --candidate``) gets ``seeds`` knob-only runs with identical settings:
   ``alternate`` tunes ``tune_rounds`` epochs, ``saturate`` tunes until val stops
   improving (``patience``), at most ``tune_cap`` epochs.
3. **Re-roll:** each tuning run's winner is scored once more on val
   (``refactory rescore``), a fresh rollout nothing selected on.
4. **Compare:** each structure vs unchanged on the re-rolled val, item by item,
   averaged over seeds: a two-sided sign-flip test, Holm over the structures. A
   structure is carried forward when its Holm p is below ``carry_alpha``, its mean
   difference is positive, and it wins by at least ``noise_bar_items`` items net (the
   bar from the one-time noise test). Otherwise the experiment stops (or, with
   ``--keep-going``, continues from the tuned unchanged branch).
5. **Test, once:** no run scores test at its end. When the cycles are done, the
   starting graph and the final graph are each scored on test once
   (``refactory rescore --part test``): select on val, test once.

``saturate`` first tunes the seed package to plateau (cycle 0) and starts from that.

Every run is an ordinary ``refactory`` command, so nothing here changes how a run
behaves. Progress is read from the run folders, so the driver resumes after a crash.

Usage::

    python scripts/structure_then_knobs.py --mode PKG/NAME --profile BASE --out DIR \\
        [--schedule saturate|alternate] [--variants 3] [--removals 1] [--seeds 3] ...

``BASE`` is a saved profile with the run's parts manifest, model and optimizer. The
driver saves two profiles derived from it (the structure step's and the tuning runs').
Outputs in ``DIR``: ``settings.json``, ``report.json``, ``report.md``, ``chart.csv``,
``chart.svg``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

#: config.json keys allowed to differ between tuning runs of one cycle.
SETTINGS_EXEMPT = frozenset({"mode", "seed", "runs_root", "resume"})

#: Val size -> the review's simulated power of the carry rule for a true +0.10 effect
#: (re-roll, seed-averaged two-sided sign-flip, Holm over 3 at 0.10). Printed, not used.
POWER_TABLE = ((19, "10-11%"), (40, "28-31%"), (60, "43-50%"))


@dataclass(frozen=True)
class Settings:
    schedule: str = "saturate"
    variants: int = 3
    removals: int = 1
    seeds: int = 3
    cycles: int = 2
    patience: int = 3
    tune_cap: int = 6
    tune_rounds: int = 3
    carry_alpha: float = 0.10
    noise_bar_items: float = 4.0
    # When no structure is carried: stop (False), or start the next cycle from the
    # tuned unchanged branch (True), so knob gains build up and every cycle runs.
    keep_going: bool = False

    # Fixed in v1 (spec, "Review of the owner additions"): not options.
    batch_size: int = 4
    selection: str = "checkpoint"

    def validate(self) -> None:
        if self.schedule not in ("saturate", "alternate"):
            raise SystemExit(f"schedule must be saturate or alternate, not {self.schedule!r}")
        if not 0 <= self.removals <= self.variants or self.variants < 1:
            raise SystemExit("need 1 <= variants and 0 <= removals <= variants")
        for name in ("seeds", "cycles", "patience", "tune_cap", "tune_rounds"):
            if getattr(self, name) < 1:
                raise SystemExit(f"{name} must be at least 1")

    @property
    def tune_epochs(self) -> int:
        return self.tune_cap if self.schedule == "saturate" else self.tune_rounds


# ── reading runs ────────────────────────────────────────────────────────────


def journal(run: Path) -> list[dict[str, Any]]:
    path = run / "journal.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def strategy_state(run: Path) -> dict[str, Any]:
    states = [e.get("state") for e in journal(run) if e.get("event") == "strategy_state"]
    return dict(states[-1] or {}) if states else {}


def _search_ends() -> tuple[str, ...]:
    """The ends after which a search is done and its results may be read: the loop's
    own (`gating.py`), and the structure step's. Any other bound (an error, a resume
    marker) leaves the search to be resumed."""
    from refactory_dsh.loop.gating import _GatingMixin
    from refactory_dsh.strategies import StructureStep

    return (*_GatingMixin._TRAINED, *_GatingMixin._SEARCH_BUDGET_ENDS,
            *StructureStep.normal_ends)


def last_bound(run: Path) -> str:
    bounds = [e.get("bound") or "" for e in journal(run) if e.get("event") == "bound"]
    return bounds[-1] if bounds else ""


def search_ended(run: Path) -> bool:
    return last_bound(run) in _search_ends()


def reroll_seconds_per_item(run: Path) -> float | None:
    """Wall seconds per val item of the winner's re-roll (the driver's one rollout of
    the same items for every branch)."""
    for e in reversed(journal(run)):
        r = e.get("result") or {}
        if (e.get("event") == "part_result" and e.get("part") == "val" and r.get("rescore")
                and r.get("item_scores") and r.get("duration_s")):
            return float(r["duration_s"]) / len(r["item_scores"])
    return None


def seed_id(run: Path) -> str | None:
    """The run's starting candidate (the first one, with no parent)."""
    for e in journal(run):
        if e.get("event") == "candidate" and not e.get("parent"):
            return e.get("id")
    return None


#: A finished run whose only failure is this is recorded, not fatal: the experiment
#: compares every branch, and an overfit flag is a finding about one of them.
OVERFIT = "the winner overfit"


def overfit(run: Path) -> bool:
    try:
        error = json.loads((run / "report.json").read_text()).get("error") or ""
    except (OSError, json.JSONDecodeError):
        return False
    return str(error).startswith(OVERFIT)


def run_failure(run: Path) -> str | None:
    """Why a run that ended failed, from its own report; None when it succeeded or
    only its winner overfit."""
    try:
        report = json.loads((run / "report.json").read_text())
    except (OSError, json.JSONDecodeError):
        return "it left no readable report.json"
    if report.get("exit_ok"):
        return None
    error = str(report.get("error") or "it reports exit_ok false")
    return None if error.startswith(OVERFIT) else error


def unguarded(run: Path) -> list[str]:
    """``--force`` for a run that recorded no code commit (a project folder outside
    git): the commit guard has nothing to compare and refuses such a run outright.
    A run that recorded a commit keeps the guard."""
    try:
        report = json.loads((run / "report.json").read_text())
    except (OSError, json.JSONDecodeError):
        return []  # unknown: the guard decides
    commit = ((report.get("run_record") or {}).get("git") or {}).get("commit")
    return [] if commit else ["--force"]


def checkpoint_curve(run: Path) -> list[tuple[int, float]]:
    """(cumulative train + val item rollouts, best val so far) after each checkpoint.
    The journal's own rollout counter also counts smoke and memory rollouts, so the
    items are summed from train_records and val part results instead."""
    spent, curve = 0, []
    for e in journal(run):
        if e.get("event") == "train_records":
            spent += len(e.get("records") or ())
        elif (e.get("event") == "part_result" and e.get("part") == "val"
              and not (e.get("result") or {}).get("rescore")):
            spent += len((e.get("result") or {}).get("item_scores") or ())
        elif e.get("event") == "checkpoint" and e.get("best_val") is not None:
            curve.append((spent, float(e["best_val"])))
    return curve


def applied_new_step_edit(run: Path, new_knobs: set[str]) -> bool:
    """Whether a checkpoint applied a candidate whose own edits set a new-step knob."""
    if not new_knobs:
        return True
    entries = journal(run)
    edits = {e["id"]: e.get("edits") or () for e in entries if e.get("event") == "candidate"}
    for e in entries:
        if e.get("event") == "checkpoint" and e.get("applied"):
            if any(ed.get("op") == "set_knob" and ed.get("name") in new_knobs
                   for ed in edits.get(e["applied"], ())):
                return True
    return False


#: What a run's resolved profile records about the package it tunes, which is meant to
#: differ between branches: its name, graph, code, and their hash. Its dependencies are
#: compared where every branch has them (the Task and the scoring code), so only code a
#: new step brings in may differ.
PACKAGE_FIELDS = frozenset({"mode", "context_hash"})
PACKAGE_CONTEXT_FIELDS = frozenset({"mode", "seed_state", "implementation"})


def _settings_only(config: Mapping[str, Any]) -> dict[str, Any]:
    profile = config.get("resolved_profile")
    if not isinstance(profile, Mapping):
        return dict(config)
    kept = {k: v for k, v in profile.items() if k not in PACKAGE_FIELDS}
    context = kept.get("evaluation_context")
    if isinstance(context, Mapping):
        kept["evaluation_context"] = {k: v for k, v in context.items()
                                      if k not in PACKAGE_CONTEXT_FIELDS}
    return {**config, "resolved_profile": kept}


def check_identical_settings(runs: Sequence[Path]) -> None:
    """Every tuning run of a cycle has the same config.json but for the exempt keys and
    what its resolved profile records about the package being tuned."""
    configs = [_settings_only(json.loads((r / "config.json").read_text())) for r in runs]
    if not configs:
        return
    contexts = [(c.get("resolved_profile") or {}).get("evaluation_context") for c in configs]
    deps = [ctx.get("dependencies") for ctx in contexts if isinstance(ctx, dict)]
    if len(deps) == len(configs) and all(isinstance(d, dict) for d in deps):
        shared = set.intersection(*(set(d) for d in deps))
        for ctx, d in zip(contexts, deps):
            ctx["dependencies"] = {k: v for k, v in d.items() if k in shared}
    keys = set().union(*configs) - SETTINGS_EXEMPT
    differing = sorted(k for k in keys if len({json.dumps(c.get(k), sort_keys=True)
                                               for c in configs}) > 1)
    if differing:
        raise SystemExit(f"tuning runs differ in settings {differing}; refusing to compare")


# ── statistics ─────────────────────────────────────────────────────────────


def seed_mean(per_seed: Sequence[Mapping[str, float]]) -> dict[str, list[float]]:
    """Item id -> its scores over seeds (items any seed lacks are kept with fewer)."""
    out: dict[str, list[float]] = {}
    for scores in per_seed:
        for item, score in scores.items():
            out.setdefault(item, []).append(score)
    return out


def compare(structured: Sequence[Mapping[str, float]],
            unchanged: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """One structure vs unchanged: item-keyed, seed-averaged, two-sided sign-flip, the
    net item difference, and the per-seed deltas (seed i vs seed i)."""
    from refactory_dsh.loop.paired import signflip_twosided

    a, b = seed_mean(structured), seed_mean(unchanged)
    test = signflip_twosided(a, b)
    shared = sorted(set(a) & set(b))
    net = sum(statistics.fmean(a[i]) - statistics.fmean(b[i]) for i in shared)
    deltas = []
    for s, u in zip(structured, unchanged):
        both = sorted(set(s) & set(u))
        deltas.append(round(statistics.fmean(s[i] - u[i] for i in both), 4) if both else None)
    return {**test, "net_items": round(net, 4), "per_seed_deltas": deltas}


def decide(comparisons: Mapping[str, Mapping[str, Any]], settings: Settings) -> str | None:
    """Holm over every branch sent to tuning; the best structure that passes all three
    tests is carried, else None (stop)."""
    from refactory_dsh.loop.paired import holm_adjust

    names = sorted(comparisons)
    adjusted = holm_adjust([float(comparisons[n]["p_value"]) for n in names])
    passing = []
    for name, p in zip(names, adjusted):
        comparisons[name]["holm_p"] = round(p, 4)  # type: ignore[index]
        c = comparisons[name]
        if p < settings.carry_alpha and c["mean_diff"] > 0 and c["net_items"] >= settings.noise_bar_items:
            passing.append(name)
    return max(passing, key=lambda n: comparisons[n]["mean_diff"]) if passing else None


def median_seed(val_means: Sequence[float]) -> int:
    """Index of the median seed run by re-rolled val (the lower median when even)."""
    order = sorted(range(len(val_means)), key=lambda i: val_means[i])
    return order[(len(order) - 1) // 2]


def power_line(val_items: int) -> str:
    nearest = min(POWER_TABLE, key=lambda row: abs(row[0] - val_items))
    return (f"power: with {val_items} val items, a true +0.10 structure is carried about "
            f"{nearest[1]} of the time (simulated at {nearest[0]} items; spec section 5)")


# ── running ────────────────────────────────────────────────────────────────


Runner = Callable[[list[str]], str]


def cli_runner(project: Path) -> Runner:
    def run(args: list[str]) -> str:
        done = subprocess.run([sys.executable, "-m", "refactory_dsh.cli", *args], cwd=project,
                              capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"refactory {' '.join(args[:2])} failed ({done.returncode}):\n"
                             f"{done.stderr[-2000:]}")
        return done.stdout
    return run


class Driver:
    def __init__(self, mode: str, profile: str, out: Path, project: Path, settings: Settings,
                 runner: Runner | None = None) -> None:
        self.mode, self.base, self.out, self.project, self.s = mode, profile, out, project, settings
        #: The prefix of every package this driver adopts, from its output folder's name,
        #: so two experiments in one project never share a package name.
        self.tag = "stk_" + (re.sub(r"[^0-9a-z]+", "_", out.name.lower()).strip("_") or "run")
        self.run_cli = runner or cli_runner(project)
        self.report: dict[str, Any] = {"settings": asdict(settings), "mode": mode, "cycles": []}

    # settings and profiles
    def freeze(self) -> None:
        path = self.out / "settings.json"
        mine = {"settings": asdict(self.s), "mode": self.mode, "profile": self.base}
        if path.is_file():
            if json.loads(path.read_text()) != mine:
                raise SystemExit(f"{path} records other settings; a run's settings are fixed "
                                 "for its life (use a new --out)")
        else:
            self.out.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(mine, indent=2))

    def profiles(self) -> tuple[str, str]:
        from refactory_dsh import profiles

        base = dict(profiles.load(self.project, self.base)["settings"])
        # No run scores test at its end: only the experiment's final graph (and its start)
        # is scored on test, once, by `final_test` (select on val, test once).
        common = {"prior_runs": 0, "max_rollouts": None, "batch_size": self.s.batch_size,
                  "final_test": False}
        tune = {**base, **common, "allowed_ops": ["set_knob"], "selection": self.s.selection,
                "early_stop_patience": self.s.patience if self.s.schedule == "saturate" else 0,
                "max_evaluations": self.s.tune_epochs * self.s.batch_size + 2}
        # The structure step keeps candidates itself; checkpoint is the default loop's
        # alone, so its run takes the selection its strategy defaults to.
        structure = {**base, **common, "selection": ""}
        names = []
        for role, spec in (("structure", structure), ("tune", tune)):
            name = f"{self.base}-stk-{role}"
            try:
                current = profiles.load(self.project, name)["settings"]
            except profiles.ProfileError:
                current = None
            if current is None or any(current.get(k) != v for k, v in spec.items()
                                      if k in current):
                profiles.save(self.project, name, {"settings": spec})
            names.append(name)
        return names[0], names[1]

    # one step at a time; each skips work its folder already holds
    def optimize(self, mode: str, profile: str, run: Path, *extra: str) -> Path:
        """Run a search to its end, or take one that already ended (a rerun of the
        driver). Either way its own report decides whether it succeeded."""
        if not search_ended(run):
            resume = ["--resume"] if (run / "journal.jsonl").is_file() else []
            try:
                self.run_cli(["optimize", mode, "--profile", profile, "--project",
                              str(self.project), "--runs-root", str(run), *resume, *extra])
            except SystemExit:
                if not search_ended(run) or run_failure(run) is not None:
                    raise
        failure = run_failure(run) if search_ended(run) else "its search did not end"
        if failure:
            raise SystemExit(f"{run} failed: {failure}")
        return run

    def adopt(self, run: Path, name: str, candidate: str | None) -> str:
        from refactory_dsh import registry

        target = self.project / ".factory" / "packages" / name
        record = target / ".adopted.json"
        if record.is_file():
            # A rerun of this driver takes its own adoption; any other package of that
            # name (another experiment's) is refused, never tuned in this one's place.
            rec = json.loads(record.read_text())
            if (rec.get("run") != str(run)
                    or (candidate is not None and rec.get("candidate") != candidate)):
                raise SystemExit(f"package {name} was adopted from {rec.get('run')} "
                                 f"candidate {rec.get('candidate')}, not {run} "
                                 f"candidate {candidate}; use another --out folder name")
        else:
            args = ["adopt", "--run", str(run), "--as", name, "--project", str(self.project)]
            args += ["--candidate", candidate] if candidate else ["--allow-overfit"]
            self.run_cli(args)
        return f"{name}/{registry.load(name, self.project).modes[0].name}"

    def reroll(self, run: Path) -> dict[str, float]:
        cached = run / "reroll.json"
        if not cached.is_file():
            out = self.run_cli(["rescore", "--run", str(run), "--candidate", "best",
                                *unguarded(run)])
            cached.write_text(out.strip().splitlines()[-1])
        return {str(k): float(v) for k, v in json.loads(cached.read_text())["item_scores"].items()}

    def tune(self, cycle_dir: Path, branch: str, mode: str, tune_profile: str) -> list[Path]:
        runs = []
        for seed in range(self.s.seeds):
            run = cycle_dir / "tune" / branch / f"s{seed}"
            self.optimize(mode, tune_profile, run, "--seed", str(seed),
                          "--epochs", str(self.s.tune_epochs))
            runs.append(run)
        return runs

    def median_run(self, runs: Sequence[Path]) -> Path:
        vals = [statistics.fmean(self.reroll(r).values() or [0.0]) for r in runs]
        return runs[median_seed(vals)]

    def carry(self, runs: Sequence[Path], name: str) -> str:
        return self.adopt(self.median_run(runs), name, None)

    def test_items(self, run: Path, candidate: str, cache: str) -> dict[str, float]:
        """One test rollout of ``candidate`` in ``run`` (``rescore --part test``),
        cached in the run so a relaunched driver does not score test again."""
        cached = run / cache
        if not cached.is_file():
            out = self.run_cli(["rescore", "--run", str(run), "--candidate", candidate,
                                "--part", "test", *unguarded(run)])
            cached.write_text(out.strip().splitlines()[-1])
        return {str(k): float(v) for k, v in json.loads(cached.read_text())["item_scores"].items()}

    def final_test(self) -> None:
        """Test, once each: the starting graph and the experiment's final graph (the last
        cycle's carried branch, else its tuned unchanged branch, at its median seed)."""
        cycles = self.report["cycles"]
        if not cycles:
            return
        first_runs = [Path(r) for r in (self.report.get("cycle0") or {}).get("runs")
                      or cycles[0]["branches"]["unchanged"]["runs"]]
        start_run = first_runs[0]
        last = cycles[-1]
        final_run = Path(last["final_run"])
        start = self.test_items(start_run, seed_id(start_run) or "", "start-test.json")
        final = self.test_items(final_run, "best", "final-test.json")
        mean = lambda d: round(statistics.fmean(d.values()), 4) if d else None  # noqa: E731
        self.report["test"] = {
            "start": mean(start), "final": mean(final), "items": len(final),
            "final_graph": last.get("carried_package")
            or f"{last['final_branch']} of cycle {last['cycle']} (tuned)",
            "final_run": str(final_run), "start_run": str(start_run),
            "comparison": compare([final], [start]) if start and final else {}}

    def run(self) -> dict[str, Any]:
        self.s.validate()
        self.freeze()
        structure_profile, tune_profile = self.profiles()
        start = self.mode
        if self.s.schedule == "saturate":
            runs = self.tune(self.out / "cycle-0", "unchanged", start, tune_profile)
            start = self.carry(runs, f"{self.tag}_c0")
            self.report["cycle0"] = {"package": start, "runs": [str(r) for r in runs]}
        for cycle in range(1, self.s.cycles + 1):
            result = self.cycle(cycle, start, structure_profile, tune_profile)
            self.report["cycles"].append(result)
            self.write()
            if not result.get("carried_package"):
                break
            start = result["carried_package"]
        self.final_test()
        self.write()
        return self.report

    def cycle(self, cycle: int, start: str, structure_profile: str,
              tune_profile: str) -> dict[str, Any]:
        from refactory_dsh.optim.structure_check import _nodes, _unfrozen_text_knobs

        cdir = self.out / f"cycle-{cycle}"
        srun = self.optimize(start, structure_profile, cdir / "structure", "--strategy",
                             "structure_step", "--epochs", "1",
                             "--strategy-option", f"variants={self.s.variants}",
                             "--strategy-option", f"removals={self.s.removals}")
        state = strategy_state(srun)
        if "kept" not in state:  # its end and report were checked by `optimize`
            raise SystemExit(f"{srun}: the structure step saved no kept list")
        states = {e["id"]: e.get("state") for e in journal(srun) if e.get("event") == "candidate"}
        parent = next(iter(states.values()), {}) or {}
        branches: dict[str, dict[str, Any]] = {"unchanged": {"mode": start, "kind": "unchanged",
                                                             "new_knobs": set()}}
        for i, kept in enumerate(state.get("kept") or ()):
            name = f"{kept['kind'].replace('/', '_')}_{i}"
            child = states.get(kept["candidate"]) or {}
            added = set(_nodes(child)) - set(_nodes(parent))
            branches[name] = {
                "mode": self.adopt(srun, f"{self.tag}_c{cycle}_{i}", kept["candidate"]),
                "kind": kept["kind"], "anchor": kept.get("anchor"),
                "new_knobs": set(_unfrozen_text_knobs(child, added, parent))}
        all_runs: list[Path] = []
        for name, branch in branches.items():
            branch["runs"] = self.tune(cdir, name, branch["mode"], tune_profile)
            all_runs += branch["runs"]
        check_identical_settings(all_runs)
        for branch in branches.values():
            branch["val"] = [self.reroll(r) for r in branch["runs"]]
            branch["new_step_applied"] = all(applied_new_step_edit(r, branch["new_knobs"])
                                             for r in branch["runs"])
        base = branches["unchanged"]
        val_cmp = {n: compare(b["val"], base["val"]) for n, b in branches.items() if n != "unchanged"}
        carried = decide(val_cmp, self.s) if val_cmp else None
        val_items = len(base["val"][0]) if base["val"] else 0
        result: dict[str, Any] = {
            "cycle": cycle, "start": start, "structure_state": state,
            "branches": {n: {"kind": b["kind"], "anchor": b.get("anchor"), "mode": b["mode"],
                             "runs": [str(r) for r in b["runs"]],
                             "new_step_applied": b["new_step_applied"],
                             "val_mean": [round(statistics.fmean(v.values()), 4) if v else None
                                          for v in b["val"]],
                             "reroll_seconds_per_item": [reroll_seconds_per_item(r)
                                                         for r in b["runs"]]}
                         for n, b in branches.items()},
            "val_comparison": val_cmp,
            "flagged_no_new_step_edit": sorted(n for n, b in branches.items()
                                               if not b["new_step_applied"]),
            "overfit_runs": [str(r) for r in all_runs if overfit(r)],
            "power": power_line(val_items),
            "carried": carried,
            # The branch the next cycle starts from, and the run of it a final test reads.
            "final_branch": carried or "unchanged",
            "final_run": str(self.median_run(branches[carried or "unchanged"]["runs"])),
        }
        if carried:
            result["carried_package"] = self.carry(branches[carried]["runs"],
                                                   f"{self.tag}_c{cycle}_carry")
        elif self.s.keep_going:
            result["continued"] = "unchanged"
            result["carried_package"] = self.carry(base["runs"], f"{self.tag}_c{cycle}_carry")
        return result

    # outputs
    def write(self) -> None:
        (self.out / "report.json").write_text(json.dumps(self.report, indent=2, default=str))
        rows = chart_rows(self.report)
        lines = ["cycle,branch,kind,seed,rollouts,best_val"]
        lines += [",".join(str(v) for v in row) for row in rows]
        (self.out / "chart.csv").write_text("\n".join(lines) + "\n")
        (self.out / "chart.svg").write_text(chart_svg(rows, self.report))
        (self.out / "report.md").write_text(report_md(self.report))


def chart_rows(report: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    rows = []
    for c in report.get("cycles") or ():
        for name, b in c["branches"].items():
            for seed, run in enumerate(b["runs"]):
                for x, y in checkpoint_curve(Path(run)):
                    rows.append((c["cycle"], name, b["kind"], seed, x, y))
    return rows


def chart_svg(rows: Sequence[tuple[Any, ...]], report: Mapping[str, Any]) -> str:
    """One line per (cycle, branch): best val so far, averaged over seeds per checkpoint
    index, with the seed spread as a band, against mean cumulative train + val item
    rollouts. Cycles are offset on x and marked. At each line's end: the re-rolled val
    (hollow), a plateau stop, and the carried structure. Test is scored once, for the
    final graph only, and is in the report, not the chart."""
    w, h, pad = 760, 420, 50
    series: dict[tuple[int, str], dict[int, list[tuple[float, float]]]] = {}
    seen: dict[tuple[int, str, int], int] = {}
    for cycle, name, _kind, seed, x, y in rows:
        k = (cycle, name, seed)
        idx = seen[k] = seen.get(k, -1) + 1
        series.setdefault((cycle, name), {}).setdefault(idx, []).append((x, y))
    cycles = {c["cycle"]: c for c in report.get("cycles") or ()}
    lines: list[tuple[int, str, list[tuple[float, float, float, float]]]] = []
    starts: list[tuple[int, float]] = []
    offset = 0.0
    for cycle in sorted({c for c, _ in series}):
        starts.append((cycle, offset))
        width = 0.0
        for (c, name), points in sorted(series.items()):
            if c != cycle:
                continue
            pts = [(offset + statistics.fmean(p[0] for p in v), statistics.fmean(p[1] for p in v),
                    min(p[1] for p in v), max(p[1] for p in v))
                   for _, v in sorted(points.items())]
            width = max(width, max((p[0] for p in pts), default=0.0) - offset)
            lines.append((cycle, name, pts))
        offset += width

    def marks(cycle: int, name: str) -> dict[str, Any]:
        b = (cycles.get(cycle) or {}).get("branches", {}).get(name) or {}
        mean = lambda xs: statistics.fmean([x for x in xs if x is not None]) \
            if any(x is not None for x in xs) else None  # noqa: E731
        runs = [Path(r) for r in b.get("runs") or ()]
        return {"val": mean(b.get("val_mean") or ()),
                "plateau": bool(runs) and all(last_bound(r) == "patience_exhausted"
                                              for r in runs),
                "carried": (cycles.get(cycle) or {}).get("carried") == name}

    xmax = max([1.0] + [p[0] for _, _, pts in lines for p in pts])
    ymax = max([1e-9] + [p[3] for _, _, pts in lines for p in pts]
               + [m["val"] for c, n, _ in lines for m in [marks(c, n)] if m["val"] is not None])
    palette = ["#4a5568", "#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b83280"]
    names = sorted({n for _, n, _ in lines}, key=lambda n: (n != "unchanged", n))

    def sx(x: float) -> float:
        return pad + (w - 2 * pad) * x / xmax

    def sy(y: float) -> float:
        return h - pad - (h - 2 * pad) * y / ymax

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           'font-family="sans-serif" font-size="11">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="{pad}" y="20">best val so far (a running max; rises even with no real '
           'effect), mean over seeds; band = seed spread</text>',
           f'<text x="{pad}" y="{h - 12}">cumulative train + val item rollouts (smoke and '
           'memory rollouts not counted)</text>',
           f'<text x="{pad}" y="34">hollow = re-rolled val, '
           '&#215; = plateau stop, thick = carried</text>']
    for cycle, x0 in starts[1:]:
        out.append(f'<line x1="{sx(x0):.1f}" y1="{pad}" x2="{sx(x0):.1f}" y2="{h - pad}" '
                   f'stroke="#a0aec0" stroke-dasharray="4 3"><title>cycle {cycle}</title></line>')
    for cycle, name, pts in lines:
        color = palette[names.index(name) % len(palette)]
        m = marks(cycle, name)
        if any(lo != hi for _, _, lo, hi in pts):
            band = [f"{sx(x):.1f},{sy(hi):.1f}" for x, _, _, hi in pts]
            band += [f"{sx(x):.1f},{sy(lo):.1f}" for x, _, lo, _ in reversed(pts)]
            out.append(f'<polygon fill="{color}" fill-opacity="0.15" stroke="none" '
                       f'points="{" ".join(band)}"/>')
        path = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y, _, _ in pts)
        out.append(f'<polyline fill="none" stroke="{color}" '
                   f'stroke-width="{4 if m["carried"] else 2}" points="{path}">'
                   f'<title>cycle {cycle} {name}{" (carried)" if m["carried"] else ""}'
                   '</title></polyline>')
        if not pts:
            continue
        ex, ey = sx(pts[-1][0]), sy(pts[-1][1])
        if m["plateau"]:
            out.append(f'<text x="{ex - 4:.1f}" y="{ey + 4:.1f}" fill="{color}">&#215;'
                       f'<title>plateau stop</title></text>')
        if m["val"] is not None:
            out.append(f'<circle cx="{ex + 8:.1f}" cy="{sy(m["val"]):.1f}" r="4" fill="white" '
                       f'stroke="{color}" stroke-width="2"><title>{name} re-rolled val '
                       f'{m["val"]:.3f}</title></circle>')
    for i, name in enumerate(names):
        color = palette[i % len(palette)]
        out.append(f'<text x="{w - 170}" y="{40 + 14 * i}" fill="{color}">{name}</text>')
    out.append("</svg>")
    return "\n".join(out)


def report_md(report: Mapping[str, Any]) -> str:
    out = [f"# Structure, then knobs: {report['mode']}", "",
           f"Settings: `{json.dumps(report['settings'])}`", ""]
    for c in report.get("cycles") or ():
        out += [f"## Cycle {c['cycle']} (from {c['start']})", "", c["power"], "",
                "| branch | kind | re-rolled val per seed | val diff | net items | Holm p (val) |",
                "|---|---|---|---|---|---|"]
        for name, b in c["branches"].items():
            v = c["val_comparison"].get(name, {})
            out.append(f"| {name} | {b['kind']} | {b['val_mean']} | "
                       f"{v.get('mean_diff', '')} | {v.get('net_items', '')} | "
                       f"{v.get('holm_p', '')} |")
        st = c.get("structure_state") or {}
        out += ["", f"Structure step kept {st.get('additions_kept', 0)}/"
                f"{st.get('additions_wanted', 0)} additions and {st.get('removals_kept', 0)}/"
                f"{st.get('removals_wanted', 0)} removals"
                + (" (no legal removal: additions only)" if st.get("no_legal_removal") else "")]
        base_secs = [x for x in c["branches"].get("unchanged", {}).get("reroll_seconds_per_item")
                     or () if x]
        for name, b in c["branches"].items():
            if b["kind"] != "removal":
                continue
            v = c["val_comparison"].get(name, {})
            if name != c["carried"]:
                verdict = ("no detected loss, " + c["power"].removeprefix("power: ")
                           if v.get("mean_diff", -1) >= 0 else "a loss on val")
                out.append(f"Removal {name}: {verdict}; not acted on")
            secs = [x for x in b.get("reroll_seconds_per_item") or () if x]
            if secs and base_secs:
                saved = statistics.fmean(base_secs) - statistics.fmean(secs)
                out.append(f"Removal {name}: {saved:.0f} s per val item saved vs unchanged "
                           "(cost is not recorded per item)")
        out += ["", f"Carried: {c['carried'] or ('none (continued with the tuned unchanged branch)' if c.get('continued') else 'none (stop)')}",
                f"Flagged (no new-step edit applied): {c['flagged_no_new_step_edit'] or 'none'}",
                f"Runs whose winner overfit (kept in the comparison): "
                f"{c.get('overfit_runs') or 'none'}", ""]
    t = report.get("test")
    if t:
        out += ["## Test (scored once, at the end)", "",
                f"Starting graph: {t['start']}; final graph ({t['final_graph']}): {t['final']} "
                f"on {t['items']} test items; difference {t['comparison'].get('mean_diff', '')}, "
                f"net items {t['comparison'].get('net_items', '')}, "
                f"p {t['comparison'].get('p_value', '')}", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--project", type=Path, default=Path("."))
    for f in fields(Settings):
        if f.name in ("batch_size", "selection"):
            continue
        if isinstance(f.default, bool):
            parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name,
                                action=argparse.BooleanOptionalAction, default=f.default)
            continue
        parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(f.default),
                            default=f.default)
    args = parser.parse_args(argv)
    settings = Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)
                           if f.name not in ("batch_size", "selection")})
    report = Driver(args.mode, args.profile, args.out.resolve(), args.project.resolve(),
                    settings).run()
    print(json.dumps({"out": str(args.out), "carried": [c.get("carried") for c in report["cycles"]]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
