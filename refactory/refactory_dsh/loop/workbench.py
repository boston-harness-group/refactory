"""What the loop lends a proposer that tries its change before proposing it.

The agentic proposer (`optim.agentic`) works out one change in a sandboxed workspace.
Everything it asks of the run goes through this one object, and each answer is the
loop's own:

- ``check``: whether a list of edits makes a candidate, by `Run.mechanics`: the checks
  every proposal of this run passes (the permitted operations, `Optimizer.attempt` with
  this run's invariants, frozen knobs, tried states, protected and grading steps, and a
  structure step's own check). Nothing is recorded: the proposal the session ends in is
  validated, refused and recorded by the loop as any other.
- ``try_items``: one trial of a candidate on train items it names, by `Loop._measure`
  with the loop's evaluator, the train part, the seed and the gold-feedback setting of
  the loop's own train runs (as the smoke check runs one). Its items count as rollouts,
  within ``max_rollouts``; it is no evaluation, no train record and no trace.
- ``results``: a candidate's train records as the loop holds them, with the folder each
  item's steps wrote in.
- ``facts``: what this run tried: its candidates (edits, train score) and its refusals.
- ``session_memory``: what earlier sessions tried and noted, of this run and of the runs
  ``memory_from`` names: train items by id, val items under the run's opaque keys.

Only the train part is ever named or read here: an id outside it is refused, and no
record or folder of another part is returned (``session_memory`` states a val score and
keyed val items, as the one-call request's memory of structural changes does).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from refactory_dsh import task as task_module
from refactory_dsh.items import PASS_MARKER
from refactory_dsh.optim import Candidate, Proposal

#: The journal event of one try (`Workbench.try_items`).
TRY_EVENT = "try"

#: Where the sessions of a proposer that works in a workspace are kept, under the run.
SESSIONS = Path("proposer") / "sessions"
#: Where a step run alone gets its folders for as long as it runs.
STEP_RUNS = Path("proposer") / "step_runs"


class TryRefused(ValueError):
    """A try that does not run; the message says why."""


class Workbench:
    """The loop's checks, train evaluation and records, for one proposer (module docstring)."""

    def __init__(self, loop: Any) -> None:
        self._loop = loop

    # ── the items ──────────────────────────────────────────────────────────
    def train_ids(self) -> list[str]:
        """The train part's item ids (`Loop._train_ids`)."""
        return list(self._loop._train_ids())  # noqa: SLF001 - the loop's own part

    # ── checking a change ──────────────────────────────────────────────────
    def check(self, edits: Sequence[dict[str, Any]], parent: Candidate) -> Candidate | list[str]:
        """The candidate ``edits`` make of ``parent``, or the reasons they are refused
        (`Run.mechanics`); records nothing."""
        from refactory_dsh.outerloop import Run

        return Run(_loop=self._loop).mechanics(
            Proposal(edits=tuple(edits), parent=parent.id), parent, record=False)

    # ── trying it ──────────────────────────────────────────────────────────
    def try_seed(self) -> int:
        """The seed a try made now runs with: the one the candidate's own train run will
        use (as the smoke check's). It changes only between epochs, and a session runs
        within one, so all its tries, the parent's among them, meet the same seed and
        compare like with like."""
        return self._loop._train_seed(self._loop.epoch + 1)  # noqa: SLF001

    def account(self, folder: Path, *, check: bool = True) -> dict[str, Any]:
        """Count the tokens a session has used so far toward the run's budget, from the
        worker receipts its model client keeps under ``folder``, and check the budget:
        raises `budgets.BudgetExhausted` when the run's ``max_tokens`` (or its time) is
        reached (``check`` False counts without checking). Returns ``{"tokens", "status"}``: the receipts' total and whether it is
        ``measured``, ``estimated`` or ``unavailable`` (no receipt reports any yet).

        A receipt's ``usage`` is its total across the worker's sessions (``session_usage``
        is the last one's own, `worker_observer.mjs`), so ``usage.tokens`` is what counts,
        measured or estimated: a native backend (``claude_code``) reports an estimate, and
        only when its session ends, so until then there is nothing to count. A total a
        delegated runtime left incomplete is counted as `workers.account_usage` counts it."""
        from refactory_dsh.workers import account_usage

        budget = getattr(self._loop, "budget", None)
        total, statuses = 0, set()
        for path in sorted((Path(folder) / ".refactory" / "workers").glob("*.json")):
            try:
                receipt = json.loads(path.read_text())
            except (OSError, ValueError):
                continue  # being written: read at the next check
            usage = receipt.get("usage") if isinstance(receipt, dict) else None
            if not isinstance(usage, dict) or not receipt.get("worker_id"):
                continue
            tokens, status = usage.get("tokens"), usage.get("status")
            if usage.get("incomplete_nested_usage"):
                tokens, status = usage.get("known_tokens"), "estimated"
                if budget is not None:
                    account_usage(budget, receipt)
            elif (status in ("measured", "estimated") and isinstance(tokens, int)
                  and not isinstance(tokens, bool)):
                if budget is not None:
                    budget.record_usage(str(receipt["worker_id"]), tokens, status=status,
                                        node_id=str(receipt.get("node_id") or ""))
            else:
                continue
            if isinstance(tokens, int):
                total += tokens
                statuses.add(status)
        if budget is not None and check:
            budget.checkpoint()
        if not statuses:
            return {"tokens": None, "status": "unavailable"}
        return {"tokens": total,
                "status": "estimated" if "estimated" in statuses else "measured"}

    def try_items(self, candidate: Candidate, parent: Candidate,
                  items: Sequence[str], until: float | None = None) -> dict[str, Any]:
        """Run ``candidate`` (the parent itself, for a baseline) once on the train items
        ``items`` at `try_seed` (module docstring):
        ``records`` (the loop's item records), ``folders`` (item id to the folder its
        steps wrote in), ``score``, ``exit_ok``, ``error`` and ``budget_stopped``.
        Raises `TryRefused` for an id that is not a train item, or when the run has no
        rollouts left for it.

        ``until`` (``time.monotonic()``) is when the session ends: the run's stop event
        is set then (`owned_process.StoppableGate`), so no further item starts, the
        items in flight finish, and the try answers ``timed_out`` with the records of
        the items that finished."""
        import threading
        import time

        from refactory_dsh.items import finished_pass_record, watching_steps
        from refactory_dsh.nn.mode import RunResult
        from refactory_dsh.owned_process import EvaluationStopped, StoppableGate

        loop = self._loop
        items = list(dict.fromkeys(str(item) for item in items))
        train = set(self.train_ids())
        outside = [item for item in items if item not in train]
        if not items or outside:
            raise TryRefused("not a training item of this run: " + ", ".join(outside)
                             if outside else "name at least one training item")
        with loop._state_lock:  # noqa: SLF001 - reserved as the smoke check reserves
            cap = loop.config.max_rollouts
            if cap is not None and loop.rollouts + len(items) > cap:
                raise TryRefused(f"the run has no rollouts left for {len(items)} item(s) "
                                 f"(max_rollouts {cap}, {loop.rollouts} spent)")
            loop.rollouts += len(items)
            tries = loop.__dict__.setdefault("_try_runs", {})
            number = tries[candidate.id] = tries.get(candidate.id, 0) + 1
        seed = self.try_seed()
        workdir = loop.root / "runs" / candidate.id / "occasions" / f"try_{number}"
        rolled = 0
        stop = threading.Event()
        timer = None
        if until is not None:
            timer = threading.Timer(max(0.0, until - time.monotonic()), stop.set)
            timer.daemon = True
            timer.start()
        gate = StoppableGate(getattr(loop, "_item_gate", None)
                             or threading.BoundedSemaphore(len(items)), stop)
        try:
            loop._archive_unfinished(candidate.id, workdir)  # noqa: SLF001
            task_module.make_manifest(workdir, train_ids=items)
            try:
                # What each step read and wrote is kept as it ran (`items.STEP_SNAPSHOTS`,
                # as the candidate's own train run keeps it): which steps ran on which
                # item is what a trial later reads (`Loop._reach_item`).
                with watching_steps(workdir, tuple(
                        (candidate.state.get("graph") or {}).get("nodes") or ())):
                    result, measurements = loop._measure(  # noqa: SLF001
                        candidate, workdir, task_module.TRAIN, seed=seed, items=items,
                        repeats=1, traces=False,
                        gold_feedback=loop._train_gold_feedback(),  # noqa: SLF001
                        item_gate=gate, stop_event=stop)
            except EvaluationStopped:
                # Stopped at the session's end: what finished is what the try has.
                kept = [finished_pass_record(folder)
                        for folder in item_folders(workdir, items).values()]
                result = RunResult(exit_ok=False, error="the session's time ran out",
                                   item_records=[record for record in kept if record])
                measurements = {"count": 1}
            rolled = ((len(result.item_records or ()) or 1)
                      if measurements.get("count") and not measurements.get("cached_from") else 0)
        finally:
            if timer is not None:
                timer.cancel()
            with loop._state_lock:  # noqa: SLF001
                loop.rollouts += rolled - len(items)
                loop._journal("rollouts", rollouts=loop.rollouts)  # noqa: SLF001
        records = [record for record in result.item_records or ()
                   if str(record.get("id")) in set(items)]
        stopped = bool(measurements.get("budget_stopped"))
        with loop._state_lock:  # noqa: SLF001
            loop._journal(  # noqa: SLF001
                TRY_EVENT, id=candidate.id, parent=parent.id, epoch=loop.epoch, items=items,
                seed=seed, rollouts=rolled, exit_ok=bool(result.exit_ok),
                score=result.score if result.exit_ok else None, error=result.error,
                workdir=loop._relative(workdir),  # noqa: SLF001
                **({"budget_stopped": True} if stopped else {}))
            loop._progress("try", candidate=candidate.id, parent=parent.id,  # noqa: SLF001
                           items=len(items), exit_ok=bool(result.exit_ok), error=result.error)
        return {"records": records, "folders": item_folders(workdir, items),
                "score": result.score if result.exit_ok else None,
                "exit_ok": bool(result.exit_ok), "error": result.error,
                "budget_stopped": stopped, "workdir": workdir, "seed": seed,
                "timed_out": stop.is_set()}

    # ── what the run holds ─────────────────────────────────────────────────
    def results(self, candidate: Candidate) -> tuple[list[dict[str, Any]], dict[str, Path]]:
        """``candidate``'s train records as the loop holds them, and the folder each train
        item's steps wrote in during its own train run; train items only."""
        loop = self._loop
        train = set(self.train_ids())
        held = loop._train_item_records.get(candidate.id) or ()  # noqa: SLF001
        records = [dict(record) for record in held if str(record.get("id")) in train]
        return records, item_folders(loop.root / "runs" / candidate.id, sorted(train))

    def facts(self) -> dict[str, Any]:
        """What this run tried so far: every candidate after the seed (its parent, its own
        edits, its train score, what its proposal said) and every refused proposal. Empty
        lists at the start of a run. Train-side only: no val or test score, no gate word."""
        loop = self._loop
        candidates = []
        for candidate in loop.population[1:]:
            said = loop.proposals.get(candidate.id) or {}
            candidates.append({
                "id": candidate.id, "parent": candidate.parent,
                "edits": candidate.own_edits(),
                "train_score": candidate.score if candidate.evaluated else None,
                "evaluated": bool(candidate.evaluated),
                **({"error": candidate.error} if candidate.error else {}),
                **({"rationale": said["rationale"]} if said.get("rationale") else {}),
                **({"prediction": said["prediction"]} if said.get("prediction") else {}),
            })
        refusals = [{"edit": rejection.edit, "reasons": list(rejection.reasons),
                     **({"became": rejection.repaired} if rejection.repaired else {})}
                    for rejection in loop.rejections]
        return json.loads(json.dumps({"candidates": candidates, "refusals": refusals},
                                     default=str))

    def session_memory(self) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """What the sessions before this one tried and noted (`optim.session_memory`):
        this run's, then those of the earlier runs ``memory_from`` names. What the run
        made of each submission is the loop's own memory (`Loop._structural_memory`, the
        changes that are not structural too), val items under this run's opaque keys;
        a try's rows are train items of this run only. An earlier run whose sessions
        could see an item that is not a train item of this run, or whose items cannot be
        read, is not carried at all (`session_memory.not_carried`): it is returned
        apart with why, journaled and said once in the run's output."""
        import sys

        from refactory_dsh.history import memory_paths
        from refactory_dsh.optim import session_memory

        loop = self._loop
        results = loop._structural_memory(every=True)  # noqa: SLF001
        train = set(self.train_ids())
        entries = session_memory.session_entries(
            loop.root, [entry for entry in results if not entry.get("run")], train)
        left_out = []
        for path in memory_paths(getattr(loop, "_memory_from", None) or ()):
            why = session_memory.not_carried(path, train)
            if why:
                left_out.append({"run": str(path), "why": why})
                continue
            entries += session_memory.session_entries(
                path, [entry for entry in results if entry.get("run") == str(path)], train,
                label=str(path))
        said = loop.__dict__.setdefault("_sessions_not_carried", set())
        for run in left_out:
            if run["run"] not in said:
                said.add(run["run"])
                self.journal("sessions_not_carried", **run)
                print(f"refactory: the sessions of the earlier run {run['run']} are not shown "
                      f"to this run's proposer: {run['why']}.", file=sys.stderr)
        return entries, left_out

    # ── where a session is kept, and the run's record of it ────────────────
    def session_dir(self) -> Path:
        """A new folder under the run for one session: ``proposer/sessions/<n>``."""
        root = self._loop.root / SESSIONS
        root.mkdir(parents=True, exist_ok=True)
        number = 1 + max((int(entry.name) for entry in root.iterdir() if entry.name.isdigit()),
                         default=0)
        folder = root / str(number)
        folder.mkdir()
        return folder

    def accepts_no_change(self) -> bool:
        """Whether a session may answer that no change it tried is worth judging, which
        the run records as that answer and not as a failed round: under a strategy's
        neutral rules (``StructureStep.neutral_rules``)."""
        return bool(getattr(self._loop, "neutral_rules", False))

    def items_at_once(self, candidate: Candidate) -> int:
        """How many items a run of ``candidate`` works on at once: the most its data
        nodes declare (a ``parallelism_knob`` honoured), under the run's
        ``max_items_in_flight`` when one is set (as `Loop._init_item_gate` reads them)."""
        loop = self._loop
        mode = loop.mode_class(state=candidate.state)
        knobs = mode.values()
        most = max((node.effective_parallelism(knobs) for node in mode.graph().nodes.values()
                    if node.kind == "data"), default=1)
        cap = loop.config.max_items_in_flight
        return max(1, min(most, int(cap)) if cap else most)

    def step_run_dir(self) -> Path:
        """A new folder under the run for one run of a step alone (`optim.step_run`):
        ``proposer/step_runs/<random>``. Whoever asks removes it."""
        import tempfile

        root = self._loop.root / STEP_RUNS
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(dir=root))

    def relative(self, path: Path) -> str:
        return str(self._loop._relative(Path(path)))  # noqa: SLF001

    def session_file(self, session: str, name: str) -> Path:
        """The file ``name`` the run kept of ``session`` (its folder as `relative` gave it)."""
        return self._loop.root / session / name

    def journal(self, event: str, **fields: Any) -> None:
        """One event of the run's journal, with the epoch it belongs to."""
        self._loop._journal(event, epoch=self._loop.epoch, **fields)  # noqa: SLF001


def item_folders(run_dir: Path, items: Sequence[str]) -> dict[str, Path]:
    """Each of ``items``' pass folder under ``run_dir`` (``passes/<data node>/<item>``, the
    folder its steps read and wrote in), by item id as the pass recorded it."""
    wanted = {str(item) for item in items}
    found: dict[str, Path] = {}
    root = Path(run_dir) / "passes"
    if not root.is_dir():
        return found
    for folder in sorted(path for node in sorted(root.iterdir()) if node.is_dir()
                         for path in node.iterdir() if path.is_dir()):
        try:
            item = str(json.loads((folder / PASS_MARKER).read_text()).get("item"))
        except (OSError, ValueError, AttributeError):
            continue
        if item in wanted:
            found.setdefault(item, folder)
    return found
