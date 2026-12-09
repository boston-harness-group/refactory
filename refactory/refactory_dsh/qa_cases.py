"""The QA director's own live runs (C62, X29): QA chooses the inputs, the platform runs them.

QA's shell has no model and no DSH profile (`workspace.in_tool_shell`), and a mode a model
wrote may run only behind the shield (`run_confine`). So QA does not run the pipeline
itself: as its first act it writes one or two cases of its own in the run directory, and
the check beside the reviews runs the built mode on each, end to end, through the call the
success author's cases take (`create_ops.run_adversarial` -> `sandbox.smoke` ->
`run_confine.mark`), and through no other. QA reads the results in the same session and
judges them in its report.

**What QA writes.** ``qa-cases/<id>/case.json`` and the case's ``input/``, then
``qa-cases/ready``::

    {"id": "readme-command", "knobs": {"input_dir": "input/plates"},
     "expect": "one CSV row per plate, the A1 value 0.1"}

``knobs`` are the mode's knobs: a path value is relative to the case folder and lies in
its ``input/``; a plain value (no ``/``) is given as it is. ``mode`` names another mode
of the package when the case is not for the smoke's. At most `MAX_CASES` cases.

**What the check writes.** `RECEIPT` in the run directory, its ``status`` one of
``waiting`` and ``running`` while it works, then ``ran`` (at least one case ran to its
end), ``timed_out`` (every case hit its limit), ``none`` (no cases this round),
``refused`` (no shield here, so nothing ran), ``invalid`` (the case folders were
refused, with the reason) or ``error``. Each case's row names its run ``folder`` under
`RUNS`, kept until the next round's check starts.

**When.** The check waits for ``ready`` at most `QA_CASES_WAIT_S`, and stops waiting as
soon as QA's report is written without it. Only files written this round count: a case or
a ``ready`` older than the round's `invocations.CHECK_PREP` is a past round's.

**Advisory.** Nothing here sends the build back by itself: QA reads the results and the
judge reads QA's report and the receipt. A write into the person's input is the one
exception, as for every run of the check (`package_check.STAGES`).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable

#: The cases' folder in the run directory, which QA writes.
FOLDER = "qa-cases"
#: What QA writes in `FOLDER` once its cases are complete.
READY = "ready"
#: The receipt the check writes in the run directory.
RECEIPT = "qa-live-runs.json"
#: Where each case's run goes, in the run directory.
RUNS = "qa-live-runs"
#: QA's report: once it is written this round, QA is done and no case will come.
REPORT = "reviews/qa.md"
#: The most cases QA may give: one or two live runs (C62), not a test suite.
MAX_CASES = 2
#: How long the check waits for QA's cases (``ready``). QA writes them first, at about
#: two minutes in two measured runs (c2_g1_1209_1710: +122 s, d1_w19a_1209_1000: +113 s).
QA_CASES_WAIT_S = 300
#: How often the check looks for ``ready``.
POLL_S = 5.0
#: A case's input folder, inside its case folder.
INPUT = "input"

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class CaseError(ValueError):
    """QA's case folders cannot be run as written; the message says why."""


def round_start(run_dir: Path) -> float:
    """When this round's review fork began: `invocations.CHECK_PREP`, which `prepare_check`
    writes just before it (0 when it is missing, so nothing is taken as stale)."""
    from refactory_dsh.invocations import CHECK_PREP

    try:
        return (Path(run_dir) / CHECK_PREP).stat().st_mtime
    except OSError:
        return 0.0


def _fresh(path: Path, since: float) -> bool:
    try:
        return path.stat().st_mtime >= since
    except OSError:
        return False


def _inside(path: Path, folder: Path) -> bool:
    return path == folder or path.is_relative_to(folder)


def _links_out(case_dir: Path) -> list[str]:
    """Symbolic links under ``case_dir`` whose target lies outside it."""
    found = []
    root = case_dir.resolve()
    for folder, dirs, files in os.walk(case_dir, followlinks=False):
        for name in (*dirs, *files):
            path = Path(folder) / name
            if path.is_symlink() and not _inside(path.resolve(), root):
                found.append(str(path.relative_to(case_dir)))
    return found


def _knob(case_dir: Path, knob: str, value: Any) -> str:
    """A case's knob value as the run is given it: a path into the case's input, made
    absolute, or a plain value as it is."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        if isinstance(value, bool):
            return "true" if value else "false"
        raise CaseError(f"knob {knob!r}: a value is text or a number, not {type(value).__name__}")
    text = str(value)
    if not isinstance(value, str):
        return text
    if text.startswith(INPUT + "/"):
        target = (case_dir / text).resolve()
        if not _inside(target, (case_dir / INPUT).resolve()):
            raise CaseError(f"knob {knob!r}: {text} leaves the case's {INPUT}/ folder")
        if not target.exists():
            raise CaseError(f"knob {knob!r}: {text} does not exist in the case folder")
        return str(target)
    if "/" in text or text.startswith(("~", ".")):
        raise CaseError(f"knob {knob!r}: {text!r} is a path outside the case's {INPUT}/ "
                        f"folder; copy what the run needs into {INPUT}/ and name it there")
    return text


def load(run_dir: Path, *, since: float = 0.0) -> list[dict[str, Any]]:
    """QA's cases written this round (``case.json`` at or after ``since``), as
    `create_ops.run_adversarial` runs them. Raises `CaseError` when they cannot run as
    written: more than `MAX_CASES`, a knob outside the case's ``input/``, a link out of
    the case folder, or a ``case.json`` that is not one."""
    folder = Path(run_dir) / FOLDER
    if folder.is_symlink():
        raise CaseError(f"{FOLDER}/ is a link; write the case folders there")
    if not folder.is_dir():
        return []
    cases: list[dict[str, Any]] = []
    for case_dir in sorted(folder.iterdir()):
        if case_dir.name == READY or case_dir.name.startswith("."):
            continue
        if case_dir.is_symlink():
            raise CaseError(f"{FOLDER}/{case_dir.name} is a link; write the case folder itself")
        spec_path = case_dir / "case.json"
        if not case_dir.is_dir() or not _fresh(spec_path, since):
            continue  # a stray file, or a past round's case
        if spec_path.is_symlink():
            raise CaseError(f"{FOLDER}/{case_dir.name}/case.json is a link")
        try:
            spec = json.loads(spec_path.read_text())
        except (OSError, ValueError) as exc:
            raise CaseError(f"{FOLDER}/{case_dir.name}/case.json is not JSON: {exc}") from exc
        if not isinstance(spec, dict):
            raise CaseError(f"{FOLDER}/{case_dir.name}/case.json is not an object")
        name = str(spec.get("id") or case_dir.name)
        if not _ID.match(name):
            raise CaseError(f"{FOLDER}/{case_dir.name}: id {name!r} is not a plain name")
        knobs = spec.get("knobs") or {}
        if not isinstance(knobs, dict):
            raise CaseError(f"{FOLDER}/{case_dir.name}: knobs is an object of knob values")
        expect = str(spec.get("expect") or "").strip()
        if not expect:
            raise CaseError(f"{FOLDER}/{case_dir.name}: expect says, in words, what a right "
                            "result is")
        mode = str(spec.get("mode") or "")
        if mode and not _ID.match(mode):
            raise CaseError(f"{FOLDER}/{case_dir.name}: mode {mode!r} is a mode of the "
                            "package, by name")
        links = _links_out(case_dir)
        if links:
            raise CaseError(f"{FOLDER}/{case_dir.name}: links out of the case folder: "
                            + ", ".join(links))
        values = {str(knob): _knob(case_dir, str(knob), value) for knob, value in knobs.items()}
        cases.append({"name": name, "family": "qa", "expect": expect, "knobs": values,
                      **({"mode": mode} if mode else {}), "path": str(case_dir)})
    if len(cases) > MAX_CASES:
        raise CaseError(f"{len(cases)} cases in {FOLDER}/; give at most {MAX_CASES} live runs")
    if len({case["name"] for case in cases}) != len(cases):
        raise CaseError(f"two cases in {FOLDER}/ share an id")
    return cases


def shield_problem(ctx: Any) -> str:
    """Why the mode's runs could not run behind the shield here, or "" when they can
    (`run_confine.shield_unavailable` for the route the smoke's model calls take)."""
    from refactory_dsh import create_ops, run_confine

    route = create_ops._model_context(ctx)  # noqa: SLF001 - the route the smoke is given
    return run_confine.shield_unavailable(route)


def _write(ctx: Any, receipt: dict[str, Any]) -> dict[str, Any]:
    ctx.write_json(RECEIPT, receipt)
    return receipt


def _row(case: dict[str, Any], result: dict[str, Any], outcome: dict[str, Any]) -> dict[str, Any]:
    from refactory_dsh import create_ops

    ran = outcome["result"]
    folder = Path(result["workdir"])
    if outcome.get("setup_failed"):
        status, ok, error, score = "not_run", False, ran.stdout, None
    else:
        ok, error, score = create_ops.case_outcome(ran, folder)
        status = "timed_out" if ran.timed_out else "ran"
    from refactory_dsh.run_confine import RECORD

    return {"id": case["name"], "expect": case["expect"], "mode": result.get("mode"),
            "status": status, "ok": ok, "error": error, "score": score,
            "elapsed_s": result.get("elapsed_s"), "model_calls": result.get("model_calls"),
            "folder": str(folder), "confined": (folder / RECORD).is_file(),
            "case": case["path"]}


def run(ctx: Any, *, project: Path | None, guard: Path, identifier: str, described: Any,
        agent_nodes: list[str] | None, wait_s: float = QA_CASES_WAIT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Wait for QA's cases (`READY`), run the built mode on each as the success author's
    cases run (`success_author.run_cases`), and write `RECEIPT`. Advisory: what the runs
    do is QA's to judge; only a budget run out, or a write into the person's input (the
    guard's window ``qa``, checked by the package check), stops the check."""
    from refactory_dsh import create_ops, input_guard, reach_scan, sandbox
    from refactory_dsh.budgets import BudgetExhausted

    run_dir = Path(ctx.workdir)
    since = round_start(run_dir)
    shutil.rmtree(run_dir / RUNS, ignore_errors=True)  # the last round's, read by its QA
    if ctx.facts.get("fix_round") and not ctx.facts.get("fix_for_qa_director"):
        return _write(ctx, {"status": "none", "cases": [],
                            "reason": "a fix round with no QA item: QA writes no cases"})
    problem = shield_problem(ctx)
    if problem:
        return _write(ctx, {"status": "refused", "cases": [],
                            "reason": f"nothing ran: the mode may run only behind the "
                                      f"shield, and it is not available here ({problem})"})
    _write(ctx, {"status": "waiting", "cases": [],
                 "reason": f"waiting for {FOLDER}/{READY}"})
    ready, report = run_dir / FOLDER / READY, run_dir / REPORT
    deadline = clock() + wait_s
    cancel = sandbox.CANCEL.get()
    while not _fresh(ready, since):
        if _fresh(report, since):
            return _write(ctx, {"status": "none", "cases": [],
                                "reason": f"QA wrote its report without {FOLDER}/{READY}"})
        if cancel is not None and cancel.is_set():
            return _write(ctx, {"status": "none", "cases": [],
                                "reason": "the check stopped its runs before QA's cases "
                                          "were ready"})
        if clock() >= deadline:
            return _write(ctx, {"status": "none", "cases": [],
                                "reason": f"no {FOLDER}/{READY} within {int(wait_s)} s"})
        sleep(POLL_S)
    try:
        cases = load(run_dir, since=since)
    except CaseError as exc:
        return _write(ctx, {"status": "invalid", "cases": [], "reason": str(exc)})
    if not cases:
        return _write(ctx, {"status": "none", "cases": [],
                            "reason": f"{FOLDER}/{READY} was written with no case folder"})
    _write(ctx, {"status": "running", "cases": [{"id": case["name"], "expect": case["expect"]}
                                                for case in cases]})
    try:
        ran = create_ops.run_adversarial(
            ctx, project=project, guard=guard / "qa", identifier=identifier,
            described=described, check_input=False, agent_nodes=agent_nodes, cases=cases,
            output_root=run_dir / RUNS, receipt_name=RECEIPT,
            timeout_s=int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S)))
    except (BudgetExhausted, input_guard.InputChanged):
        raise
    except (input_guard.InputCopyChanged, reach_scan.ReachedOutside) as exc:
        found = ctx.read_json(RECEIPT, {}) or {}
        return _write(ctx, {**found, "status": "finding", "reason": str(exc)})
    except Exception as exc:  # noqa: BLE001 - advisory: QA is told, the check goes on
        return _write(ctx, {"status": "error", "cases": [],
                            "reason": f"{type(exc).__name__}: {exc}"})
    if ran is None:
        return _write(ctx, {"status": "none", "cases": [], "reason": "nothing to run"})
    rows = [_row(plan["case"], result, outcome) for plan, result, outcome
            in zip(ran["planned"], ran["results"], ran["outcomes"])]
    statuses = {row["status"] for row in rows}
    status = ("ran" if "ran" in statuses else "timed_out" if "timed_out" in statuses
              else "error")
    return _write(ctx, {"status": status, "mode": identifier, "cases": rows})
