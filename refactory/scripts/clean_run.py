#!/usr/bin/env python3
"""One whole outer-loop run, kept clean: rounds of propose, tune, score, confirm, keep.

    clean_run.py run  --root R --arm structure|tuning --seed N --mode PKG/NAME \\
                      --profile BASE --from-project DIR [--rounds 2] [--changes 3] \\
                      [--tune-epochs 1] [--at-once 4] [--package DIR]
                      [--proposer NAME] [--proposer-option K=V ...] [--analysts]
    clean_run.py run  --root R          # goes on where the run stopped
    clean_run.py test --root R          # once, after the last round

``R`` holds everything of ONE run (one arm, one seed) and nothing of any other: its own
project (the packages it adopts, its profiles, its project memory), refactory's home and
model scratch, every search, scoring and report.

A round, arm ``structure``:

1. **Propose.** One ``structure_step`` search from the round's start. Its proposer's
   memory is this run's earlier rounds and nothing else. It submits up to ``changes``
   changes; fewer is recorded, never padded.
2. **Tune.** The start and each change get one knob-only search with identical settings.
3. **Score.** Each tuned winner is scored `SCORINGS` times on val, fresh.
4. **Keep.** The change that gains most over the tuned start, if its gain is above `BAR`
   times the noise of the gain and at least `FLOOR` items (`gain`, `winner`), is scored `CONFIRM` more times, as is
   the tuned start; it is kept when it is above the bar on those fresh scorings too.
5. **Carry on.** The next round starts from the kept change, tuned; with none kept, from
   the TUNED start (what its search selected: the start itself when tuning found nothing
   better). So no arm drops what its tuning gained, and the run's final pipeline is what
   its last round carries on.

A scoring counts when it holds a score for every item of the part and was not
interrupted (`accepted`); one in which every item failed counts, all zeros. One that
does not count is recorded (``round-<n>/scorings-not-accepted/<branch>.jsonl``) and done
again. When the round's START fails on every item, the driver stops (no void).

**Side by side.** The tuning searches of a round, and the scorings of different branches,
run ``--at-once`` at a time (frozen; 1: one after the other), each in its own folder; a
branch's own scorings run in sequence. A failure or void in one branch lets no branch
start another command. Both frozen profiles hold ``holdout`` 0: a search does not roll
its winner out once more at its end, since the run scores every tuned winner itself.

Arm ``tuning`` has the same search budget and the same chances to win: each round tunes
the unedited start ``changes + 1`` times, each with its own seed, and the first plays the
start's role in steps 3 and 4. What the structure arm has beyond it is the propose
search; the report says what each phase of each round really used.

**Frozen before the first round** (``R/settings.json``): the code's commit, the original
mode, the base profile's settings, the splits, rounds, budgets, keep rule, seed and the
environment the driver sets. Every later step compares with it and refuses a difference.

**A model per role.** The settings name the model of the pipelines' steps, of the tuner
and of the proposer (``models``): the base profile's, or ``--model-steps``,
``--model-tuner``, ``--model-proposer``. The steps run on the run's route; the tuner and
the proposer are the optimizer role (``role_routes``) of their own searches. The check
compares what each search ran with.

**Never edited.** When a change is submitted its edits and the graph and knob values
they give are hashed (``round-<n>/submitted.json``). Before tuning, and before every
scoring, the pipeline is checked against them: the same graph; before tuning the same
knob values too. A mismatch voids the run.

**Clean.** After every search, ``clean_run_check.py`` runs on the config the search
wrote. A failure voids the run.

**Void is final** (``R/VOID.json`` says why): nothing goes on in a void root, and a change
of platform or settings means a new root.

**Test, once.** ``test`` scores the original start and the run's final pipeline once each
(once in all when they are the same pipeline) and refuses when test was scored before. A
test scoring that was cut off before it recorded a score is done again (each start is
recorded in ``test-started.json``); a pipeline that has its score is never scored again.

**Seeds.** ``--seed`` reaches every search (what a search samples, the order of what it
tries). A model's own sampling cannot be seeded: proposer sessions, tuning proposals,
every pipeline step and every judge differ between identical calls; so do timeouts.
``rescore`` takes no seed: it scores the whole val part.

Every search, adoption and scoring is an ordinary ``refactory`` command. Finished work is
never repeated: each step is taken from its folder when it is there.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_run_check  # noqa: E402

#: How often each tuned winner is scored on val, how often a winner and the start are
#: scored again to confirm it, and how many times the noise a gain must exceed. Simulated
#: on 11 repeat scorings of an unchanged 38-item pipeline (12-25): with one scoring and
#: any gain, one of three changes that do nothing is kept 66% of the time; with these, 16%.
SCORINGS = 3
CONFIRM = 3
BAR = 1.5
#: The least gain, in items, a change is kept for. The noise is measured from how the
#: scorings disagree, so scorings that agree measure none, and with a score that is a
#: share of an item any gain is then above the bar, even a hundredth of one item. Half
#: an item is the least no rule on scores of 0 and 1 can tell apart: three scorings a
#: side differ by a third of an item or more, and a third is never above the bar (an
#: item that differs between scorings gives a noise of a third or more).
FLOOR = 0.5

SETTINGS = "settings.json"
VOID = "VOID.json"
REPORT = "report.json"
TEST = "test.json"
STAMP = "clean_run.json"
SUBMITTED = "submitted.json"
TEST_STARTED = "test-started.json"
#: Each scoring that was not accepted (`accepted`), one JSON line each.
#: Per round, a folder with one file per branch: its scorings that did not count.
NOT_ACCEPTED = "scorings-not-accepted"
#: How many scorings in a row may be not accepted before the driver stops (run again
#: to go on): a fault that stays is not paid for without end.
SCORING_TRIES = 3
#: How many branches of a round run side by side, unless the run was frozen with another.
AT_ONCE = 4
RESULT = "result.json"
PROFILES = {"propose": "clean-run-propose", "tune": "clean-run-tune"}
#: Environment the driver sets for every command, as paths under the root.
ENV_SET = {"REFACTORY_HOME": "home", "REFACTORY_MEMORY_HOME": "home/memory",
           "REFACTORY_MODEL_SCRATCH": "scratch", "REFACTORY_PROJECTS_DIR": "home/projects",
           "REFACTORY_PROJECT": "project"}
#: Inherited names that choose the model access and the runtime of a command. Their
#: presence is recorded, never their values (they can hold addresses and keys); of the
#: ones in `ENV_DIGESTED`, which hold neither a key, a short hash of the value as well.
#: Every other inherited ``REFACTORY_*`` name is dropped from a command's environment.
ENV_NAMED = ("DSH_", "ANTHROPIC_")
ENV_DIGESTED = (*clean_run_check.ENV_KEPT, "NODE_OPTIONS", "CLAUDE_CONFIG_DIR", "DSH_HOME")
#: Where a command finds what is not in the run's root: the user's folder, frozen by a
#: short hash, like every name the original mode's package reads
#: (`clean_run_check.env_reads`: its data, its grader, its interpreters). ``PATH`` is not
#: frozen, whoever reads it: a new login shell has another, and a resume from one is
#: sound. What is frozen in its place is the Python that runs the driver, by its
#: resolved path (``python`` in the settings).
ENV_PLACES = ("HOME",)
ENV_LOOSE = ("PATH",)

Runner = Callable[[Sequence[str], Mapping[str, str], Path], str]


class Voided(SystemExit):
    """The run broke a rule it was frozen with: it is void, for good."""


class Halted(SystemExit):
    """A branch did not start its next step: another branch had stopped the run."""


def gain(cand: Sequence[Mapping[str, float]], base: Sequence[Mapping[str, float]]
         ) -> dict[str, Any]:
    """The candidate's gain over the start in items (mean of its scorings minus the mean
    of the start's), the noise of that gain (its standard error, from how much each item's
    score varies between scorings of one pipeline), and whether it is above the bar. Only
    items every scoring has count. One scoring each has no measured noise: never kept.
    Nor is a gain of less than `FLOOR` items, whatever the noise."""
    shared = sorted(set.intersection(*(set(s) for s in (*cand, *base))))
    c = {k: [s[k] for s in cand] for k in shared}
    b = {k: [s[k] for s in base] for k in shared}
    delta = {k: statistics.fmean(c[k]) - statistics.fmean(b[k]) for k in shared}
    net = sum(delta.values())
    measured = len(cand) > 1 and len(base) > 1
    noise = (sum(statistics.variance(v[k]) / len(v[k]) for v in (c, b) for k in shared) ** 0.5
             if measured else None)
    return {"net_items": round(net, 3), "noise_items": None if noise is None else round(noise, 3),
            "above_noise": bool(measured and net >= FLOOR and net > BAR * noise),
            "items": len(shared), "scorings": [len(cand), len(base)],
            "higher": [k for k in shared if delta[k] > 0],
            "lower": [k for k in shared if delta[k] < 0]}


def winner(branches: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The branch that gains most among those above the noise, or None."""
    real = [n for n in branches if branches[n]["above_noise"]]
    return max(real, key=lambda n: branches[n]["net_items"], default=None)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def pipeline_hashes(state: Mapping[str, Any]) -> dict[str, str]:
    """A pipeline's graph, and its knob values, each as a hash."""
    knobs = {name: knob.get("value") if isinstance(knob, Mapping) else knob
             for name, knob in (state.get("knobs") or {}).items()}
    return {"graph": digest(state.get("graph")), "knobs": digest(knobs)}


def journal(run: Path) -> list[dict[str, Any]]:
    path = Path(run) / "journal.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def candidates(run: Path) -> dict[str, dict[str, Any]]:
    """Each candidate of a run as first journaled, in order."""
    found: dict[str, dict[str, Any]] = {}
    for event in journal(run):
        if event.get("event") == "candidate" and event.get("id"):
            found.setdefault(str(event["id"]), event)
    return found


def reworked(propose: Path) -> dict[str, dict[str, Any]]:
    """The submitted changes of a propose search that are not the proposer's first
    answer, by candidate: one its own repair gave after a refusal (``repair``: what was
    refused, and the edits submitted), and one it changed when shown wiring warnings
    (``wiring_review``: the candidate it came from, the warnings, the edits before and
    after). For the round's result; nothing is decided by it."""
    found, out = candidates(propose), {}
    for event in journal(propose):
        if event.get("event") == "wiring_review" and event.get("became"):  # it became another: fixed
            out.setdefault(str(event["became"]), {})["wiring_review"] = {
                "from": event.get("id"), "warnings": event.get("warnings"),
                "edits_before": (found.get(str(event.get("id"))) or {}).get("edits"),
                "edits_submitted": event.get("fixed_edits")}
    for cid, event in found.items():
        if event.get("repaired_from"):
            out.setdefault(cid, {})["repair"] = {"refused": list(event["repaired_from"]),
                                                 "edits_submitted": event.get("edits")}
    return out


def seed_id(run: Path) -> str:
    return next(cid for cid, event in candidates(run).items() if not event.get("parent"))


def interpreter() -> str:
    """The Python that runs this driver, by its resolved path."""
    return str(Path(sys.executable).resolve())


def search_ended(run: Path) -> bool:
    """Whether a search reached one of its own ends (not an error, not a stop)."""
    from refactory_dsh.loop.gating import _GatingMixin
    from refactory_dsh.strategies import StructureStep

    ends = (*_GatingMixin._TRAINED, *_GatingMixin._SEARCH_BUDGET_ENDS,  # noqa: SLF001
            *StructureStep.normal_ends)
    bounds = [e.get("bound") or "" for e in journal(run) if e.get("event") == "bound"]
    return bool(bounds) and bounds[-1] in ends and (Path(run) / "report.json").is_file()


def session_calls(run: Path) -> int:
    """The model calls a search's proposer sessions made, one cut off included: the distinct
    model messages in each session's transcript (a message's parts share its id). A session
    whose backend keeps no such transcript counts as one."""
    made = 0
    for worker in (Path(run) / "proposer" / "sessions").glob("*/.refactory/workers/worker-*.json"):
        replies = set()
        transcript = worker.with_name(worker.stem + ".transcript.jsonl")
        for line in transcript.read_text().splitlines() if transcript.is_file() else ():
            try:
                event = json.loads(line)
            except ValueError:  # a line a stop cut short
                continue
            if isinstance(event, dict) and event.get("type") == "assistant":
                replies.add((event.get("message") or {}).get("id"))
        made += max(1, len(replies))
    return made


def used(run: Path) -> dict[str, Any]:
    """What a search's folder says it really used: the rollouts of the search itself and
    of each scoring after it (``rescore``), the model calls of its pipelines' steps (the
    exchanges its item records hold) and of its proposer (the calls its optimizer trace
    holds, and those its proposer sessions made: `session_calls`)."""
    search, scorings, last, scoring = 0, [], 0, False
    sessions = 0
    for event in journal(run):
        if event.get("event") == "rollouts":
            now = int(event.get("rollouts") or 0)
            if scoring:
                scorings.append(now - last)
            else:
                search += now - last
            last, scoring = now, False
        elif event.get("event") == "part_result":
            scoring = bool((event.get("result") or {}).get("rescore"))
        elif event.get("event") == "agentic_session":
            sessions += 1
    step_calls = 0
    for path in Path(run).rglob(".item_record.json"):
        try:
            step_calls += len(json.loads(path.read_text()).get("exchanges") or ())
        except (OSError, ValueError):
            pass
    trace = Path(run) / "optimizer_trace.jsonl"
    calls = trace.read_text().splitlines() if trace.is_file() else []
    # A line of the trace is one call when it holds what was asked (``prompt``). The others
    # say how something ended, and an agent session has one, however many calls it made.
    proposer = sum('"prompt": ' in line for line in calls) + session_calls(run)
    return {"search_rollouts": search, "scoring_rollouts": scorings,
            "step_model_calls": step_calls, "proposer_model_calls": proposer,
            "proposer_sessions": sessions,
            # The analyst stage's calls (`analysts` on), which are among the proposer's:
            # each attempt the trace holds, so one paid before a stop is counted.
            "analyst_model_calls": sum(1 for line in calls if '"kind": "analyst_' in line)}


def scorings(run: Path, candidate: str, part: str, items: Collection[str] | None = None,
             finished: bool = True) -> list[dict[str, Any]]:
    """Each accepted fresh scoring of ``candidate`` on ``part`` that ``run``'s journal
    holds (``rescore``), in order (`accepted`, of ``items`` when given); with
    ``finished`` False, every one."""
    return [e["result"] for e in journal(run)
            if e.get("event") == "part_result" and str(e.get("id")) == candidate
            and (e.get("result") or {}).get("rescore")
            and (e["result"].get("part") or e.get("part")) == part
            and (not finished or not accepted(e["result"], items))]


def accepted(result: Mapping[str, Any], items: Collection[str] | None = None) -> str:
    """Why a scoring is not accepted, or "" when it is. It is when it ended well and,
    with ``items`` (the part's items), holds a score for each of them and no other. An
    item its pipeline failed on has a score, 0: the platform records a wrong answer and
    a step that raised that way (`items.item_record`). An item has none when it was
    interrupted (a process killed, the wire down: `items.INTERRUPTED_MARKERS`) or a fault
    of the harness kept it from an outcome (``harness_incidents``): no evidence about
    the pipeline. So a scoring in which every item failed and none was interrupted is a
    finished one, all zeros (`all_failed`), though the platform ends it badly; any other
    scoring that ended badly is not accepted."""
    if result.get("budget_stopped"):
        return "a budget stopped it"
    if not result.get("exit_ok", True) and not all_failed(result):
        return str(result.get("error") or "it did not end well")
    if items is not None:
        scored = {str(entry[0]) for entry in result.get("item_scores") or ()}
        if scored != set(map(str, items)):
            missing, extra = sorted(set(map(str, items)) - scored), sorted(scored - set(map(str, items)))
            return (f"{len(missing)} item(s) have no score" if missing
                    else f"{len(extra)} item(s) are not of the part")
    return ""


def all_failed(result: Mapping[str, Any]) -> bool:
    """Whether a scoring ended with every item failed and none interrupted: the platform
    ends it badly (``exit_ok`` false, "all N items failed": `items.AllItemsFailedError`)
    with a score of 0 for each item. One whose items were interrupted never ends that
    way: it is retried, stopped, or recorded with what interrupted it
    (`loop.evaluate`, "interrupted N times")."""
    return (not result.get("exit_ok", True)
            and re.search(r": all \d+ items failed$", str(result.get("error") or "")) is not None)


def checker_verdicts(run: Path, candidate: str, added: Sequence[str],
                     items: Collection[str] | None = None) -> dict[str, dict[str, int]]:
    """Per step of ``added`` that answers a verdict: how many visits answered each, over
    the item passes of each finished scoring of ``candidate`` on val (`scorings`): never
    those of a scoring that was cut off, nor of the search's own evaluations."""
    counts: dict[str, dict[str, int]] = {}
    folder = Path(run) / "runs" / candidate / "occasions"
    for path in (path for result in scorings(run, candidate, "val", items)
                 for path in sorted((folder / f"val_{result['occasion']}").rglob(".item_record.json"))):
        try:
            steps = json.loads(path.read_text()).get("steps") or ()
        except (OSError, ValueError):
            continue
        for step in steps:
            if step.get("kind") == "gate" and step.get("node") in added:
                held = counts.setdefault(str(step["node"]), {})
                held[str(step.get("verdict"))] = held.get(str(step.get("verdict")), 0) + 1
    return counts


def cli_runner(args: Sequence[str], env: Mapping[str, str], cwd: Path) -> str:
    done = subprocess.run([sys.executable, "-m", "refactory_dsh.cli", *args], cwd=cwd,
                          env=dict(env), capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"refactory {' '.join(args[:2])} failed ({done.returncode}):\n"
                         f"{done.stderr[-2000:]}")
    return done.stdout


def put(path: Path, text: str) -> None:
    """Write a file other branches read while they run (a search's stamp, the void
    record) whole or not at all: a reader, or a kill, never meets half of it."""
    pending = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    pending.write_text(text)
    os.replace(pending, path)


@contextlib.contextmanager
def only_driver(root: Path):
    """One driver works on a root at a time: a second `run` or `test` would score what the
    first is scoring. The root folder itself is locked, so nothing is left in it or beside
    it, and a driver that was killed holds nothing (the lock goes with its process)."""
    root.mkdir(parents=True, exist_ok=True)
    held = os.open(root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another clean_run.py is working on {root}; wait for it to "
                             "end (nothing was run or changed here)") from None
        yield
    finally:
        os.close(held)


class Driver:
    def __init__(self, root: Path, runner: Runner | None = None) -> None:
        self.root = Path(root).resolve()
        self.project = self.root / "project"
        self.run_cli = runner or cli_runner
        self.s: dict[str, Any] = {}
        #: The environment the driver was started in: what every command inherits from.
        self.environ = dict(os.environ)
        #: Set when a branch failed while others ran: no branch starts another step.
        self.halt = threading.Event()
        self.lock = threading.Lock()

    # ── void ───────────────────────────────────────────────────────────────
    def void(self, why: str) -> None:
        with self.lock:  # of branches side by side, the first reason stands
            if not (self.root / VOID).is_file():
                put(self.root / VOID, json.dumps({"void": True, "why": why}, indent=2))
        raise Voided(f"VOID: {why}\nThis run is void for good ({self.root / VOID}); a new "
                     "run needs a new root.")

    def refuse_void(self) -> None:
        path = self.root / VOID
        if path.is_file():
            raise Voided(f"{self.root} is void: {json.loads(path.read_text()).get('why')}. "
                         "A void run never goes on; start a new root.")

    # ── settings ───────────────────────────────────────────────────────────
    def git(self, checkout: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True,
                              text=True, check=True).stdout.strip()

    def freeze(self, asked: Mapping[str, Any]) -> None:
        """Write the run's settings before anything runs, or take the ones it has: what
        is asked again must be what was frozen."""
        path = self.root / SETTINGS
        if path.is_file():
            self.s = json.loads(path.read_text())
            differ = sorted(k for k, v in asked.items() if v is not None
                            and json.loads(json.dumps(v, default=str)) != self.s["asked"].get(k))
            if differ:
                raise SystemExit(f"{path} froze other settings ({', '.join(differ)}); a run's "
                                 "settings are fixed for its life: use a new root")
            return
        if self.root.exists() and any(self.root.iterdir()):
            raise SystemExit(f"{self.root} is not empty and holds no {SETTINGS}: a run starts "
                             "in an empty root")
        missing = [k for k in ("arm", "seed", "mode", "profile", "from_project") if asked.get(k) is None]
        if missing:
            raise SystemExit(f"a new run needs --{', --'.join(m.replace('_', '-') for m in missing)}")
        from refactory_dsh import profiles

        asked = {"rounds": 2, "changes": 3, "tune_epochs": 1, "at_once": AT_ONCE,
                 **{k: v for k, v in asked.items()
                    if v is not None}}
        if int(asked["at_once"]) < 1:
            raise SystemExit("--at-once is at least 1")
        checkout = Path(self.git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel"))
        commit = self.git(checkout, "rev-parse", "HEAD")
        dirty = clean_run_check.code_problems(checkout, commit)
        if dirty:
            raise SystemExit("the code cannot be frozen: " + "; ".join(dirty))
        base = dict(profiles.load(Path(asked["from_project"]), asked["profile"])["settings"])
        if not base.get("parts_manifest"):
            raise SystemExit("the base profile names no parts manifest: a clean run needs its "
                             "train, val and test parts fixed")
        parts = json.loads(Path(base["parts_manifest"]).read_text())
        self.root.mkdir(parents=True, exist_ok=True)
        for folder in {"project", *ENV_SET.values()}:
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        (self.root / "parts.json").write_text(json.dumps(parts, indent=2, sort_keys=True))
        package = None
        if asked.get("package"):
            source = Path(asked["package"]).resolve()
            target = self.project / ".factory" / "packages" / source.name
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
            package = {"name": source.name, "files": self.files_hash(target)}
        # The model of each role: the pipelines' steps run on the run's route, a search's
        # optimizer (the proposer of a structure step, the tuner of a tuning search) on
        # its role route. A model asked for takes the place of the base profile's.
        if asked.get("model_steps"):
            base["model"] = asked["model_steps"]

        def optimizer(model: str | None) -> dict[str, Any]:
            routes = {name: dict(r) for name, r in (base.get("role_routes") or {}).items()}
            if model:
                routes["optimizer"] = {**routes.get("optimizer", {}), "model": model}
            return routes
        from refactory_dsh import optim, registry
        from refactory_dsh.loop.config import LoopConfig

        # The proposer of each kind of search: the base profile's for both, unless one is
        # asked for the propose search (`--proposer`, `--proposer-option`). The tuning
        # searches keep the base's in both arms.
        def proposer(name: str | None, options: Sequence[str]) -> dict[str, Any]:
            given = {}
            for pair in options:
                key, sep, value = str(pair).partition("=")
                try:
                    given[key] = json.loads(value)
                except ValueError:
                    sep = ""
                if not sep or not key:
                    raise ValueError(f"--proposer-option {pair!r} is not NAME=VALUE with a JSON value")
            held = {"name": name or base.get("optimizer") or LoopConfig.optimizer,
                    "options": given if name else {**(base.get("optimizer_options") or {}), **given}}
            optim.resolve(held["name"], self.project)
            optim.check_options(held["name"], held["options"], self.project)
            return held
        try:
            proposers = {"propose": proposer(asked.get("proposer"), asked.get("proposer_option") or ()),
                         "tune": proposer(None, ())}
        except (ValueError, registry.PackageError) as exc:
            shutil.rmtree(self.root)
            raise SystemExit(f"the proposer cannot be frozen: {exc}") from None
        _package, original = registry.resolve(self.project, asked["mode"])
        reads = clean_run_check.env_reads(Path(sys.modules[original.__module__].__file__).parent)
        loose = clean_run_check.unsealed_tool_steps(original().state_dict())
        if loose:
            shutil.rmtree(self.root)
            raise SystemExit(f"{asked['mode']} has step(s) with tools outside a sealed "
                             f"workspace: {', '.join(loose)}; a clean run needs each sealed "
                             "or without tools")
        # No search scores its winner again at its end (`holdout` 0: the audit would roll
        # it out on val once more, and the run scores every tuned winner fresh itself).
        common = {**base, "prior_runs": 0, "final_test": False, "seed_results": None, "max_rollouts": None,
                  "holdout": 0.0, "parts_manifest": str(self.root / "parts.json")}
        batch = int(common.get("batch_size", 4))
        searches = {
            "propose": {**common, "strategy": "structure_step", "epochs": 1,
                        "optimizer": proposers["propose"]["name"],
                        "optimizer_options": proposers["propose"]["options"],
                        "role_routes": optimizer(asked.get("model_proposer")),
                        # The analyst stage before the proposer, when asked for; the
                        # tuning searches keep the base's in both arms.
                        **({"analysts": True} if asked.get("analysts") else {}),
                        "strategy_options": {"variants": asked["changes"], "removals": 0}},
            "tune": {**common, "strategy": "default", "allowed_ops": ["set_knob"],
                     "role_routes": optimizer(asked.get("model_tuner")),
                     "selection": "checkpoint", "early_stop_patience": 0,
                     "epochs": asked["tune_epochs"],
                     "max_evaluations": asked["tune_epochs"] * batch + 2}}
        for kind, name in PROFILES.items():
            profiles.save(self.project, name, {"settings": searches[kind]})
        named = ("worker_backend", "provider", "model", "effort")

        def route(held: Mapping[str, Any]) -> dict[str, Any]:
            return {k: held.get(k) for k in named if held.get(k) not in (None, "")}

        def shown(settings: Mapping[str, Any]) -> dict[str, Any]:
            """The settings without what can hold an address or a key: of a provider's
            configuration only a short hash, of a route only what names the model."""
            out = dict(settings)
            if out.get("provider_config"):
                out["provider_config"] = {"hash": digest(out["provider_config"])[:12]}
            for kind in ("role_routes", "node_routes"):
                out[kind] = {name: route(r) for name, r in (out.get(kind) or {}).items()
                             if isinstance(r, Mapping)}
            return out
        self.s = {
            "version": 1, "asked": json.loads(json.dumps(asked, default=str)),
            "arm": asked["arm"], "seed": asked["seed"], "rounds": asked["rounds"],
            "changes": asked["changes"], "original": asked["mode"],
            "keep_rule": {"scorings": SCORINGS, "confirm": CONFIRM, "bar": BAR, "floor": FLOOR},
            "code": {"checkout": str(checkout), "commit": commit},
            "model": {**route(base), **{kind: shown(base)[kind]
                                        for kind in ("role_routes", "node_routes")}},
            "models": {"steps": clean_run_check.role_model(base, None),
                       "proposer": clean_run_check.role_model(searches["propose"], "optimizer"),
                       "tuner": clean_run_check.role_model(searches["tune"], "optimizer")},
            "efforts": {"steps": clean_run_check.role_effort(base, None),
                        "proposer": clean_run_check.role_effort(searches["propose"], "optimizer"),
                        "tuner": clean_run_check.role_effort(searches["tune"], "optimizer")},
            "proposers": proposers,
            "analysts": {kind: bool(held.get("analysts")) for kind, held in searches.items()},
            "parts": self.parts_frozen(parts),
            "package": package,
            "searches": {kind: shown(settings) for kind, settings in searches.items()},
            "profiles": {kind: {"name": name, "version": 1, "hash": clean_run_check.file_hash(
                self.project / ".factory" / "profiles" / name / "1.json")}
                for kind, name in PROFILES.items()},
            "env": {"set": dict(ENV_SET), "pythonpath": "checkout/refactory",
                    "dropped": "every other REFACTORY_* name", "package_reads": reads,
                    "python": interpreter(),
                    **self.inherited(reads)}}
        path.write_text(json.dumps(self.s, indent=2, sort_keys=True))

    def files_hash(self, folder: Path) -> str:
        return digest({str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(folder.rglob("*"))
                       if p.is_file() and "__pycache__" not in p.parts
                       and p.name not in (".adopted.json", ".smoke.json")})

    def settings_hash(self) -> str:
        return hashlib.sha256((self.root / SETTINGS).read_bytes()).hexdigest()

    def inherited(self, reads: Sequence[str] | None = None) -> dict[str, Any]:
        """The inherited environment a command gets, without a value: names, and a short
        hash for the names that hold neither an address to hide nor a key."""
        reads = list(self.s["env"]["package_reads"] if reads is None else reads)
        keys = [k for k in reads if clean_run_check.KEY_LIKE.search(k)]
        hashed = (*ENV_DIGESTED, *ENV_PLACES,
                  *(k for k in reads if k not in keys and k not in ENV_LOOSE))
        return {"inherited_names": sorted(k for k in self.environ
                                          if (k.startswith(ENV_NAMED) or k in keys)
                                          and k not in hashed),
                "inherited_hashes": {k: digest(self.environ[k])[:12] for k in dict.fromkeys(hashed)
                                     if self.environ.get(k)}}

    def env(self) -> dict[str, str]:
        env = {k: v for k, v in self.environ.items()
               if not k.startswith("REFACTORY_") or k in clean_run_check.ENV_KEPT}
        env.update({name: str(self.root / place) for name, place in self.s["env"]["set"].items()})
        env["PYTHONPATH"] = str(Path(self.s["code"]["checkout"]) / "refactory")
        return env

    def still_frozen(self) -> None:
        """Before each step: the settings are the ones every search of this run was
        started with, and the environment has the names it had."""
        self.refuse_void()
        now = self.settings_hash()
        for stamp in sorted(self.root.rglob(STAMP)):
            if json.loads(stamp.read_text()).get("settings") != now:
                self.void(f"{SETTINGS} is not what {stamp.parent} was started with")
        now_env = self.inherited()
        differ = sorted(
            set(now_env["inherited_names"]) ^ set(self.s["env"]["inherited_names"])
            | {k for k in set(now_env["inherited_hashes"]) | set(self.s["env"]["inherited_hashes"])
               if now_env["inherited_hashes"].get(k) != self.s["env"]["inherited_hashes"].get(k)})
        if differ:
            raise SystemExit("the environment is not the one the run was frozen with; set it "
                             f"back and run again (nothing ran): {', '.join(differ)}")
        python = self.s["env"].get("python")
        if python is not None and python != interpreter():
            raise SystemExit(f"this driver runs on {interpreter()}, and the run was frozen on "
                             f"{python}; start it with that Python (nothing ran)")
        if self.s.get("package"):
            folder = self.project / ".factory" / "packages" / self.s["package"]["name"]
            if self.files_hash(folder) != self.s["package"]["files"]:
                self.void(f"the original package {folder} was changed")
        if self.parts_frozen(self.read_parts()) != self.s["parts"]:
            self.void(f"{self.root / 'parts.json'} is not the parts the run froze")
        moved = clean_run_check.code_problems(Path(self.s["code"]["checkout"]), self.s["code"]["commit"])
        if moved:
            self.void("the code is not the frozen commit: " + "; ".join(moved))

    def read_parts(self) -> dict[str, Any]:
        try:
            parts = json.loads((self.root / "parts.json").read_text())
        except (OSError, ValueError):
            return {}
        return parts if isinstance(parts, dict) else {}

    @staticmethod
    def parts_frozen(parts: Mapping[str, Any]) -> dict[str, Any]:
        """What the settings hold of the parts: how many items each has, and their hash."""
        return {name: {"items": len(parts.get(name) or ()),
                       "hash": digest(sorted(map(str, parts.get(name) or ())))}
                for name in ("train", "val", "test")}

    # ── steps ──────────────────────────────────────────────────────────────
    def refactory(self, *args: str) -> str:
        if self.halt.is_set():
            raise Halted("another branch stopped the run")
        return self.run_cli(list(args), self.env(), self.project)

    def side_by_side(self, steps: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
        """Each branch's step, up to the frozen `at_once` of them at a time; their
        results by branch. A branch runs its own commands one after the other. When one
        fails, no branch starts another command, the commands in flight end, and the
        failure is raised: a void before any other, else the first branch's in order.
        What a branch finished is in its folder, so the run goes on from there."""
        at_once = int(self.s["asked"].get("at_once") or 1)
        if at_once == 1 or len(steps) < 2:
            return {name: step() for name, step in steps.items()}
        from concurrent.futures import ThreadPoolExecutor

        def guarded(step: Callable[[], Any]) -> Any:
            try:
                return step()
            except BaseException:
                self.halt.set()
                raise
        try:
            with ThreadPoolExecutor(max_workers=at_once) as pool:
                futures = {name: pool.submit(guarded, step) for name, step in steps.items()}
            failed = [f.exception() for f in futures.values() if f.exception() is not None]
            real = [e for e in failed if not isinstance(e, Halted)]
            for error in [e for e in real if isinstance(e, Voided)] + real + failed:
                raise error
            return {name: future.result() for name, future in futures.items()}
        finally:
            self.halt.clear()

    def search(self, kind: str, mode: str, run: Path, seed: int, *extra: str) -> Path:
        """Run a search to its end, or take one that ended; then the clean-run check on
        the config it wrote."""
        self.still_frozen()
        if not search_ended(run):
            if (run / "journal.jsonl").is_file() and not candidates(run):
                # Killed before its first candidate: a search has nothing to go on from
                # there. What it left is set aside and the search starts.
                os.rename(run, next(path for n in range(1, 10_000) if not (
                    path := run.with_name(f"{run.name}-not-begun-{n}")).exists()))
            run.mkdir(parents=True, exist_ok=True)
            put(run / STAMP, json.dumps({"settings": self.settings_hash(), "kind": kind,
                                                 "mode": mode, "seed": seed}))
            resume = ["--resume"] if (run / "journal.jsonl").is_file() else []
            try:
                self.refactory("optimize", mode, "--profile", PROFILES[kind], "--profile-version", "1",
                               "--project", str(self.project), "--runs-root", str(run),
                               "--seed", str(seed), *resume, *extra)
            except SystemExit:
                if not search_ended(run):  # one that ended says why in its report, below
                    raise
            if not search_ended(run):
                raise SystemExit(f"{run}: the search did not reach its end; run again to resume it")
        report = json.loads((run / "report.json").read_text())
        error = str(report.get("error") or "")
        proposer = report.get("proposer") or {}
        if kind == "propose" and proposer.get("all_failed"):
            # No session of the proposer gave a change. When each ran to its own end and
            # submitted nothing, that is the round's answer: it goes on with no change.
            # When a fault ended one, the search is no answer: it is set aside, and the
            # next start of the driver searches again.
            failures = [str(f) for f in proposer.get("failures") or ()]
            if (len(failures) != int(proposer.get("failure_count") or 0)
                    or not all(f.startswith("NothingSubmitted:") for f in failures)):
                aside = next(path for n in range(1, 10_000)
                             if not (path := run.with_name(f"{run.name}-failed-{n}")).exists())
                os.rename(run, aside)
                raise SystemExit(
                    f"{run}: no session of the proposer gave a change, and not each by its "
                    f"own end ({'; '.join(failures)[:600]}). The search is kept at {aside}; "
                    "run again to search once more")
        elif not report.get("exit_ok") and not error.startswith("the winner overfit"):
            raise SystemExit(f"{run} failed: {error or 'it reports exit_ok false'}")
        bad = self.check(run / "config.json")
        if bad:
            self.void(f"{run} is not clean: " + "; ".join(bad))
        return run

    def check(self, config: Path) -> list[str]:
        return clean_run_check.problems(
            config, self.root, self.project, self.s["original"], Path(self.s["code"]["checkout"]),
            self.s["code"]["commit"], self.root / SETTINGS, self.env())

    def adopt(self, run: Path, name: str, candidate: str | None) -> str:
        """``run``'s candidate (its winner when None) as the package ``name`` of this
        run's project; taken when this run already made it."""
        from refactory_dsh import registry

        self.still_frozen()
        target = self.project / ".factory" / "packages" / name
        record = target / ".adopted.json"
        if target.exists() and not record.is_file():
            shutil.rmtree(target)  # an adoption that was cut off: this run's own, made again
        if record.is_file():
            held = json.loads(record.read_text())
            if held.get("run") != str(run) or (candidate and held.get("candidate") != candidate):
                self.void(f"package {name} was adopted from {held.get('run')} candidate "
                          f"{held.get('candidate')}, not from {run} candidate {candidate}")
        else:
            args = ["adopt", "--run", str(run), "--as", name, "--project", str(self.project)]
            self.refactory(*args, *(["--candidate", candidate] if candidate else ["--allow-overfit"]))
        return f"{name}/{registry.load(name, self.project).modes[0].name}"

    def best(self, run: Path) -> str:
        from refactory_dsh.adopt import best

        return str(best(run)["candidate"])

    def scoring(self, run: Path, candidate: str, number: int, expect: Mapping[str, str],
                part: str = "val") -> dict[str, float]:
        """The ``number``-th fresh scoring of ``candidate`` on ``part``, as ``run``'s
        journal holds it (so one that finished is never run again); the candidate is
        checked to be the submitted graph first."""
        items = json.loads((self.root / "parts.json").read_text()).get(part) or ()

        def held() -> list[dict[str, Any]]:
            return scorings(run, candidate, part, items)

        self.same_graph(run, candidate, expect)
        tries = 0
        while len(held()) < number:
            self.still_frozen()
            before, ran = len(held()), len(scorings(run, candidate, part, finished=False))
            report = json.loads((run / "report.json").read_text())
            force = [] if ((report.get("run_record") or {}).get("git") or {}).get("commit") else ["--force"]
            self.refactory("rescore", "--run", str(run), "--candidate", candidate,
                           "--part", part, *force)
            if len(held()) != before + 1:
                # Not accepted: recorded, and scored again; it is no scoring of the run.
                last = scorings(run, candidate, part, finished=False)[ran:]
                why = accepted(last[-1], items) if last else "its journal holds no result"
                noted = run.parent.parent / NOT_ACCEPTED / f"{run.name}.jsonl"
                noted.parent.mkdir(exist_ok=True)
                with noted.open("a") as record:
                    record.write(json.dumps({
                        "run": str(run), "candidate": candidate, "part": part, "why": why,
                        "occasion": last[-1].get("occasion") if last else None}) + "\n")
                tries += 1
                if tries >= SCORING_TRIES:
                    raise SystemExit(f"{run}: {tries} scorings of {candidate} on {part} in a "
                                     f"row were not accepted ({why}); run again to go on")
        return {str(entry[0]): float(entry[1])
                for entry in held()[number - 1].get("item_scores") or ()}

    def start_ran(self, start: Mapping[str, Any]) -> None:
        """Stop (no void) when the round's tuned start failed on every val item in a
        scoring: nothing can be compared with a start that does not run."""
        items = json.loads((self.root / "parts.json").read_text()).get("val") or ()
        if any(all_failed(r) for r in scorings(start["run"], start["best"], "val", items)):
            raise SystemExit(f"{start['run']}: the round's start failed on every val item in "
                             "a scoring; nothing is compared with it. Look at its item "
                             "records before running again")

    def same_graph(self, run: Path, candidate: str, expect: Mapping[str, str],
                   knobs: bool = False) -> None:
        """Void unless ``candidate`` of ``run`` has the graph ``expect`` names (and, with
        ``knobs``, its knob values): a submitted change is tuned and scored as submitted."""
        event = candidates(run).get(candidate)
        if event is None:
            self.void(f"{run} holds no candidate {candidate}")
        got = pipeline_hashes(event.get("state") or {})
        if got["graph"] != expect["graph"] or (knobs and got["knobs"] != expect["knobs"]):
            self.void(f"candidate {candidate} of {run} is not the pipeline that was submitted "
                      f"({'graph' if got['graph'] != expect['graph'] else 'knob values'} differ)")

    # ── a round ────────────────────────────────────────────────────────────
    def seed(self, number: int, branch: int = 0) -> int:
        return int(self.s["seed"]) * 10000 + number * 100 + branch

    def submitted(self, rdir: Path, propose: Path) -> dict[str, Any]:
        """The changes a propose search submitted, with the hashes taken when it ended;
        on a later call the search's records must still give those hashes."""
        states = [e for e in journal(propose) if e.get("event") == "strategy_state"]
        state = states[-1]["state"] if states else {}  # none: no session gave a change
        found = candidates(propose)
        now = {"start": pipeline_hashes(found[seed_id(propose)].get("state") or {}),
               "wanted": self.s["changes"],
               "changes": {str(kept["candidate"]): {
                   "kind": kept.get("kind"), "anchor": kept.get("anchor"),
                   "edits": digest(found[str(kept["candidate"])].get("edits")),
                   **pipeline_hashes(found[str(kept["candidate"])].get("state") or {})}
                   for kept in state.get("kept") or ()}}
        for cid in now["changes"]:
            loose = clean_run_check.unsealed_tool_steps(found[cid].get("state") or {})
            if loose:
                self.void(f"the submitted change {cid} of {propose} has step(s) with tools "
                          f"outside a sealed workspace: {', '.join(loose)}")
        path = rdir / SUBMITTED
        if not path.is_file():
            path.write_text(json.dumps(now, indent=2, sort_keys=True))
        elif json.loads(path.read_text()) != json.loads(json.dumps(now)):
            self.void(f"{propose} no longer holds the changes that were submitted ({path})")
        return now

    def round(self, number: int, start: str, start_hash: Mapping[str, str] | None,
              memory: Sequence[Path]) -> dict[str, Any]:
        rdir = self.root / f"round-{number}"
        rdir.mkdir(exist_ok=True)
        structure = self.s["arm"] == "structure"
        branches: dict[str, dict[str, Any]] = {}
        result: dict[str, Any] = {"round": number, "arm": self.s["arm"], "start": start}
        propose = None
        if structure:
            extra = (["--strategy-option", "memory_from=" + ",".join(map(str, memory))]
                     if memory else [])
            propose = self.search("propose", start, rdir / "propose", self.seed(number), *extra)
            sub = self.submitted(rdir, propose)
            if start_hash and sub["start"] != dict(start_hash):
                self.void(f"round {number} did not start from the pipeline round {number - 1} kept")
            branches["start"] = {"mode": start, "expect": sub["start"], "seed": self.seed(number)}
            for cid, hashes in sub["changes"].items():
                branches[cid] = {"mode": self.adopt(propose, f"cr{number}_{cid}", cid),
                                 "expect": hashes, "seed": self.seed(number)}
            result["changes_wanted"], result["changes_submitted"] = sub["wanted"], len(sub["changes"])
            made = {cid: how for cid, how in reworked(propose).items() if cid in sub["changes"]}
            if made:  # a change that is not the proposer's first answer says so
                result["changes_reworked"] = made
        else:
            for n in range(self.s["changes"] + 1):
                branches["start" if n == 0 else f"start-{n + 1}"] = {
                    "mode": start, "expect": start_hash, "seed": self.seed(number, n)}
        tuned = self.side_by_side({
            name: (lambda name=name, branch=branch: self.search(
                "tune", branch["mode"], rdir / "tune" / name, branch["seed"]))
            for name, branch in branches.items()})
        for name, branch in branches.items():
            run = tuned[name]
            if branch["expect"] is None:  # round 1 of the tuning arm: the original, as found
                branch["expect"] = branches["start"].get("expect") or pipeline_hashes(
                    candidates(run)[seed_id(run)].get("state") or {})
            self.same_graph(run, seed_id(run), branch["expect"], knobs=True)
            branch.update(run=run, best=self.best(run))

        def scored(names: Sequence[str], first: int, count: int) -> dict[str, list[dict[str, float]]]:
            """``count`` scorings of each named branch from its ``first``-th: the
            branches side by side, a branch's own scorings one after the other."""
            return self.side_by_side({
                name: (lambda b=branches[name]: [
                    self.scoring(b["run"], b["best"], first + n, b["expect"])
                    for n in range(count)]) for name in names})

        val = scored(list(branches), 1, SCORINGS)
        self.start_ran(branches["start"])
        gains = {name: gain(val[name], val["start"]) for name in branches if name != "start"}
        win = winner(gains)
        confirm = None
        if win:
            fresh = scored([win, "start"], SCORINGS + 1, CONFIRM)
            self.start_ran(branches["start"])
            confirm = {"scores": [sum(s.values()) for s in fresh[win]],
                       "start_scores": [sum(s.values()) for s in fresh["start"]],
                       **gain(fresh[win], fresh["start"])}
        kept = win if confirm and confirm["above_noise"] else None
        result.update(
            start_scores=[sum(s.values()) for s in val["start"]], winner=win, kept=kept,
            branches={name: {"mode": b["mode"], "run": str(b["run"]), "tuned": b["best"],
                             "seed": b["seed"], "scores": [sum(s.values()) for s in val[name]],
                             **(gains.get(name) or {}),
                             "confirm": confirm if name == win else None}
                      for name, b in branches.items()},
            used={"propose": used(propose) if propose else None,
                  "tune": {name: used(b["run"]) for name, b in branches.items()}})
        # What the next round starts from, in both arms alike: the confirmed winner, else
        # the tuned start (what its search selected: the start itself when tuning found
        # nothing better). Tuned, either way, so no arm drops what its tuning gained.
        carried = branches[kept or "start"]
        run = carried["run"]
        result["carried"] = kept or "start"
        result["next_start"] = self.adopt(run, f"cr{number}_next", None)
        result["next_start_hash"] = pipeline_hashes(
            candidates(run)[carried["best"]].get("state") or {})
        result["final"] = {"run": str(run), "candidate": carried["best"]}
        tuned_start = pipeline_hashes(candidates(branches["start"]["run"])[
            branches["start"]["best"]].get("state") or {})
        result["tuned_start_differs_from_start"] = tuned_start != dict(branches["start"]["expect"])
        if structure:
            self.remember(rdir, propose, result, branches, val)
        (rdir / RESULT).write_text(json.dumps(result, indent=2, default=str))
        return result

    def remember(self, rdir: Path, propose: Path, result: Mapping[str, Any],
                 branches: Mapping[str, Mapping[str, Any]],
                 val: Mapping[str, Sequence[Mapping[str, float]]]) -> None:
        """Beside the propose search's journal, for the next round's proposer
        (`structure_memory.ROUND_RESULT`): each change's tuned result, as facts."""
        from refactory_dsh.optim import structure_memory as sm

        def train(run: Path, cid: str) -> dict[str, dict[str, Any]]:
            records = [e.get("records") or () for e in journal(run)
                       if e.get("event") == "train_records" and e.get("id") == cid]
            return sm.scored_items(records[-1] if records else (), ())

        states = candidates(propose)
        base = set((states[seed_id(propose)].get("state") or {}).get("graph", {}).get("nodes") or ())
        start = branches["start"]
        changes = {}
        for name, branch in branches.items():
            if name == "start":
                continue
            held = result["branches"][name]
            effect = sm.per_item_effect(train(start["run"], start["best"]),
                                        train(branch["run"], branch["best"]))
            added = sorted(set((states[name].get("state") or {}).get("graph", {}).get("nodes") or ()) - base)
            changes[name] = {
                "round": result["round"], "scores": held["scores"],
                "start_scores": result["start_scores"], "items": held["items"],
                "net_items": held["net_items"], "noise_items": held["noise_items"],
                "bar": BAR, "above_noise": held["above_noise"], "confirm": held["confirm"] and {
                    k: held["confirm"][k] for k in ("scores", "start_scores", "net_items",
                                                    "noise_items", "above_noise")},
                "kept": result["kept"] == name,
                "val_higher": len(held["higher"]), "val_lower": len(held["lower"]),
                "train_compared": effect["compared"], "train_fixed": effect["fixed"],
                "train_broken": effect["broken"],
                "checkers": checker_verdicts(
                    branch["run"], branch["best"], added,
                    json.loads((self.root / "parts.json").read_text()).get("val"))}
        pending = propose / (sm.ROUND_RESULT + ".tmp")
        pending.write_text(json.dumps({"round": result["round"], "changes": changes}, indent=2))
        os.replace(pending, propose / sm.ROUND_RESULT)

    # ── the run ────────────────────────────────────────────────────────────
    def run(self) -> dict[str, Any]:
        self.refuse_void()
        report: dict[str, Any] = {"arm": self.s["arm"], "seed": self.s["seed"], "rounds": [],
                                  "original": self.s["original"], "done": False}
        start, start_hash, memory = self.s["original"], None, []
        for number in range(1, int(self.s["rounds"]) + 1):
            result = self.round(number, start, start_hash, memory)
            report["rounds"].append(result)
            start, start_hash = result["next_start"], result["next_start_hash"]
            report["final"] = result["final"]
            if self.s["arm"] == "structure":
                memory = [*memory, self.root / f"round-{number}" / "propose"]
            (self.root / REPORT).write_text(json.dumps(report, indent=2, default=str))
        report["done"] = True
        report["final_start"] = start
        report["used_per_round"] = [self.totals(r) for r in report["rounds"]]
        (self.root / REPORT).write_text(json.dumps(report, indent=2, default=str))
        return report

    @staticmethod
    def totals(result: Mapping[str, Any]) -> dict[str, Any]:
        """What one round really used, by phase: rollouts and model calls."""
        tune = list(result["used"]["tune"].values())
        scored = [n for u in tune for n in u["scoring_rollouts"]]
        propose = result["used"]["propose"] or {}
        return {"round": result["round"],
                "propose": {"rollouts": propose.get("search_rollouts", 0),
                            "step_model_calls": propose.get("step_model_calls", 0),
                            "proposer_model_calls": propose.get("proposer_model_calls", 0),
                            "proposer_sessions": propose.get("proposer_sessions", 0),
                            "analyst_model_calls": propose.get("analyst_model_calls", 0)},
                "tune": {"searches": len(tune),
                         "rollouts": sum(u["search_rollouts"] for u in tune),
                         "proposer_model_calls": sum(u["proposer_model_calls"] for u in tune)},
                "score_and_confirm": {"scorings": len(scored), "rollouts": sum(scored)},
                "tune_and_score_step_model_calls": sum(u["step_model_calls"] for u in tune),
                "rollouts": propose.get("search_rollouts", 0)
                + sum(u["search_rollouts"] for u in tune) + sum(scored)}

    def test(self) -> dict[str, Any]:
        """Test: the original start and the run's final pipeline (what its last round
        carries on), one accepted scoring each; one in all when they are the same
        pipeline. Each scoring it starts is recorded first (`TEST_STARTED`). One that was
        cut off before a score was recorded is done again: nothing is selected on test and
        no number was seen. A pipeline that has its score is never scored again."""
        self.refuse_void()
        self.still_frozen()
        path = self.root / REPORT
        report = json.loads(path.read_text()) if path.is_file() else {}
        if not report.get("done"):
            raise SystemExit("the rounds are not finished: test is scored after the last round")
        if (self.root / TEST).is_file():
            raise SystemExit(f"test was scored for this run ({self.root / TEST}); it is scored once")
        first = Path(report["rounds"][0]["branches"]["start"]["run"])
        original = {"run": str(first), "candidate": seed_id(first)}
        final = report["final"]
        items = json.loads((self.root / "parts.json").read_text()).get("test") or ()

        def hashes(which: Mapping[str, Any]) -> dict[str, str]:
            return pipeline_hashes(
                candidates(Path(which["run"]))[str(which["candidate"])].get("state") or {})

        def score(name: str, which: Mapping[str, Any]) -> dict[str, float]:
            run, cid = Path(which["run"]), str(which["candidate"])
            if not scorings(run, cid, "test", items):
                started = self.root / TEST_STARTED
                held = json.loads(started.read_text()) if started.is_file() else []
                held.append({"pipeline": name, "run": str(run), "candidate": cid,
                             "start": 1 + sum(1 for h in held if h["pipeline"] == name)})
                started.write_text(json.dumps(held, indent=2))
            return self.scoring(run, cid, 1, hashes(which), part="test")

        def mean(scores: Mapping[str, float]) -> float | None:
            return round(statistics.fmean(scores.values()), 4) if scores else None

        def passed(which: Mapping[str, Any]) -> int:
            """The items the Task itself passed in that scoring (its own verdict, beside
            the score: a Task may score an item it does not pass)."""
            held = scorings(Path(which["run"]), str(which["candidate"]), "test", items)
            return sum(1 for _item, flag, _repeat in held[0].get("item_passed") or () if flag)

        same = hashes(original) == hashes(final)
        start_items = score("original", original)
        final_items = start_items if same else score("final", final)
        out: dict[str, Any] = {
            "original": {"mode": self.s["original"], "score": mean(start_items),
                         "items": len(start_items), "passed": passed(original)},
            "final": {"pipeline": report["final_start"], "score": mean(final_items),
                      "items": len(final_items), "passed": passed(original if same else final),
                      **({"same_as_original": True,
                          "note": "the final pipeline is the original start: scored once"}
                         if same else {})},
            "difference": (None if mean(start_items) is None or mean(final_items) is None
                           else round(mean(final_items) - mean(start_items), 4))}
        (self.root / TEST).write_text(json.dumps(out, indent=2))
        return out


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("run", "test"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=("structure", "tuning"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode")
    parser.add_argument("--profile")
    parser.add_argument("--from-project", dest="from_project")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--changes", type=int)
    parser.add_argument("--tune-epochs", dest="tune_epochs", type=int)
    parser.add_argument("--package")
    parser.add_argument("--proposer",
                        help="the proposer of the propose search (default: the base profile's "
                             "optimizer; the tuning searches always keep the base's)")
    parser.add_argument("--proposer-option", dest="proposer_option", action="append", metavar="K=V",
                        help="an option of that proposer, its value as JSON (repeatable)")
    parser.add_argument("--analysts", action="store_true", default=None,
                        help="run the analyst stage before the propose search's proposer "
                             "(default: as the base profile; the tuning searches keep the base's)")
    parser.add_argument("--at-once", dest="at_once", type=int,
                        help=f"how many branches of a round run side by side (default {AT_ONCE}; "
                             "1: one after the other)")
    for role in ("steps", "tuner", "proposer"):
        parser.add_argument(f"--model-{role}", dest=f"model_{role}",
                            help=f"the model of the {role} (default: the base profile's)")
    args = parser.parse_args(argv)
    driver = Driver(args.root, runner)
    asked = {k: v for k, v in vars(args).items() if k not in ("command", "root")}
    with only_driver(driver.root):
        try:
            driver.refuse_void()
            driver.freeze(asked)
            out = driver.run() if args.command == "run" else driver.test()
        except Voided as exc:
            print(exc, file=sys.stderr)
            return 3
    print(json.dumps(out.get("used_per_round") or out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
