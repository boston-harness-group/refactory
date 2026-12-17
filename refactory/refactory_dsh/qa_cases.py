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

**What runs is the platform's copy.** Once ``ready`` is there, the case folders are copied
into a folder of the platform's (0700, under refactory's own store, which no agent's
workspace policy may write; `snapshot`), without following a link: a symbolic link, a hard-linked file or anything but a plain file or folder is
refused, and so is more than `SNAPSHOT_MAX_BYTES`. Each run's own copy of it is made the
same way (`copy_own`), so a case QA changes after ``ready``, or a change to the platform's
copy (a file swapped for a link to a key, say), brings nothing in.

**What the check writes.** `RECEIPT` in the run directory, its ``status`` one of
``waiting`` and ``running`` while it works, then ``ran`` (at least one case ran to its
end), ``timed_out`` (every case hit its limit), ``none`` (no cases this round),
``refused`` (no shield here, so nothing ran: said as a run warning too, and on the pull
request as QA's live run that did not happen), ``invalid`` (the case folders were refused,
with the reason) or ``error``. Each case's row names its run ``folder`` under `RUNS`, kept
until the next round's check starts.

**When.** The check waits for ``ready`` at most `QA_CASES_WAIT_S`, and stops waiting as
soon as QA's report is written without it, or at once in a fix round with no QA item. Only files written this round count: a case or
a ``ready`` older than the round's `invocations.CHECK_PREP` is a past round's.

**Advisory.** What a run produced is QA's to judge: nothing here sends the build back
for it; QA reads the results and the judge reads QA's report and the receipt. What every
run of the check is held to still holds here, as for the other stages
(`package_check.STAGES`): a write into the person's input, a write into a run's copy of its
input, or a run that reached outside its folder goes back to the builder.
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
#: How long the check waits for QA's cases (``ready``): about twice the latest measured.
#: QA's first live-run attempt came at +113 s and +122 s (d1_w19a_1209_1000,
#: c2_g1_1209_1710); with this change QA wrote ``ready`` at +197 s and +433 s (two
#: replays of c2_g1_1209_1710). The wait ends at once when QA's report is written first,
#: and QA's own session runs 11-26 min, so a longer cap costs no time when QA is quick.
QA_CASES_WAIT_S = 900
#: How often the check looks for ``ready``.
POLL_S = 5.0
#: A case's input folder, inside its case folder.
INPUT = "input"
#: The most a round's cases may hold, in bytes and in files (`snapshot`).
SNAPSHOT_MAX_BYTES = 200 << 20
SNAPSHOT_MAX_FILES = 20_000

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


#: Opening a copied file: never through a link, and never waiting (a FIFO put in its place
#: would block the open forever without ``O_NONBLOCK``).
_OPEN_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_OPEN_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

#: For tests only: called with each file's folder descriptor and name after the file is
#: listed and before it is opened (`_copy_file`), where a swap would land.
_BEFORE_OPEN: Callable[[int, str], None] | None = None


def _copy_file(dir_fd: int, name: str, dest: Path, path: str, budget: list[int]) -> None:
    """Copy the plain file ``name`` of the folder ``dir_fd`` to ``dest``: opened without
    following a link or waiting, and refused unless the opened file is a regular file with
    one link that is the one listed; every byte counted against ``budget``."""
    import stat

    listed = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    if stat.S_ISLNK(listed.st_mode):
        raise CaseError(f"{path} is a link; copy the file itself into the case")
    if not stat.S_ISREG(listed.st_mode):
        raise CaseError(f"{path} is not a plain file")
    if listed.st_nlink > 1:
        raise CaseError(f"{path} is a hard link; copy the file itself into the case")
    budget[1] -= 1
    if budget[1] < 0:
        raise CaseError(f"more than {SNAPSHOT_MAX_FILES} files in {FOLDER}/")
    if _BEFORE_OPEN is not None:
        _BEFORE_OPEN(dir_fd, name)
    try:
        ffd = os.open(name, _OPEN_FILE, dir_fd=dir_fd)
    except OSError as exc:
        raise CaseError(f"{path} could not be opened as a plain file ({exc.strerror})") from None
    with os.fdopen(ffd, "rb") as source:
        opened = os.fstat(source.fileno())
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink > 1
                or (opened.st_dev, opened.st_ino) != (listed.st_dev, listed.st_ino)):
            raise CaseError(f"{path} changed while it was copied")
        with open(dest, "wb") as target:
            while chunk := source.read(1 << 20):
                budget[0] -= len(chunk)
                if budget[0] < 0:
                    raise CaseError(f"the cases in {FOLDER}/ hold more than "
                                    f"{SNAPSHOT_MAX_BYTES >> 20} MB")
                target.write(chunk)
        mode = stat.S_IMODE(listed.st_mode) & 0o0777 | stat.S_IWUSR
        os.chmod(dest, mode)


def _copy_dir(parent_fd: int, name: str, dest: Path, where: str, budget: list[int]) -> None:
    """Copy the folder ``name`` (opened through ``parent_fd``, never through a link) to
    ``dest``: plain files and folders only (`_copy_file`)."""
    import stat

    try:
        fd = os.open(name, _OPEN_DIR, dir_fd=parent_fd)
    except OSError as exc:
        raise CaseError(f"{where} is not a plain folder ({exc.strerror})") from None
    try:
        dest.mkdir(parents=True)
        for entry in sorted(os.listdir(fd)):
            path = f"{where}/{entry}"
            listed = os.stat(entry, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(listed.st_mode):
                _copy_dir(fd, entry, dest / entry, path, budget)
            else:
                _copy_file(fd, entry, dest / entry, path, budget)
    finally:
        os.close(fd)


def _open_parent(path: Path) -> tuple[int, str]:
    """A descriptor of ``path``'s folder, reached from ``/`` one component at a time with
    no link followed, and ``path``'s own name."""
    parts = Path(os.path.abspath(path)).parts
    fd = os.open("/", _OPEN_DIR)
    try:
        for part in parts[1:-1]:
            next_fd = os.open(part, _OPEN_DIR, dir_fd=fd)
            os.close(fd)
            fd = next_fd
    except OSError:
        os.close(fd)
        raise
    return fd, parts[-1]


def copy_own(source: Path, dest: Path) -> Path:
    """Copy one of QA's inputs from the platform's copy (`snapshot`) into a run's own
    input copies, as `create_ops.run_adversarial` copies a case's input, but with no link
    followed anywhere on the way and the same refusals as `snapshot`, so a change made to
    the platform's copy after it was taken (it is the platform's alone, 0700) still cannot
    bring a link's target in. Returns the copied path (``dest``, or the file in it)."""
    import stat

    budget = [SNAPSHOT_MAX_BYTES, SNAPSHOT_MAX_FILES]
    try:
        parent, name = _open_parent(Path(source))
        try:
            listed = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISDIR(listed.st_mode):
                _copy_dir(parent, name, Path(dest), str(source), budget)
                return Path(dest)
            Path(dest).mkdir(parents=True, exist_ok=True)
            _copy_file(parent, name, Path(dest) / name, str(source), budget)
            return Path(dest) / name
        finally:
            os.close(parent)
    except OSError as exc:
        raise CaseError(f"QA's input {source} changed while it was copied for its run "
                        f"({type(exc).__name__}: {exc.strerror or exc})") from None


def snapshot(run_dir: Path, into: Path, *, since: float = 0.0) -> Path:
    """The platform's own copy of this round's case folders (a ``case.json`` written at or
    after ``since``), in ``into``, which QA's shell never writes: no link followed, and a
    link, a hard link, a special file or more than `SNAPSHOT_MAX_BYTES` refused
    (`CaseError`, and so is a folder that changes under the copy). Returns ``into``,
    which holds one folder per case."""
    try:
        return _snapshot(Path(run_dir), Path(into), since)
    except OSError as exc:
        # The folders changed under the copy (a file gone between listing and opening):
        # QA's doing, never the builder's, so the cases are refused, not the check.
        raise CaseError(f"{FOLDER}/ changed while it was copied ({type(exc).__name__}: "
                        f"{exc.strerror or exc}); write the cases, then {READY}, and leave "
                        "them") from None


def _snapshot(run_dir: Path, into: Path, since: float) -> Path:
    import stat

    # Only the platform's: readable by its own user alone.
    into.mkdir(parents=True, exist_ok=True, mode=0o700)
    into.chmod(0o700)
    try:
        top = os.open(run_dir / FOLDER, _OPEN_DIR)
    except FileNotFoundError:
        return into
    except OSError as exc:
        raise CaseError(f"{FOLDER}/ is not a plain folder ({exc.strerror}); write the case "
                        "folders there") from None
    budget = [SNAPSHOT_MAX_BYTES, SNAPSHOT_MAX_FILES]
    try:
        for entry in sorted(os.listdir(top)):
            if entry == READY or entry.startswith("."):
                continue
            listed = os.stat(entry, dir_fd=top, follow_symlinks=False)
            if stat.S_ISLNK(listed.st_mode):
                raise CaseError(f"{FOLDER}/{entry} is a link; write the case folder itself")
            if not stat.S_ISDIR(listed.st_mode):
                continue  # a stray file
            try:
                case_fd = os.open(entry, _OPEN_DIR, dir_fd=top)
            except OSError:
                continue
            try:
                spec = os.stat("case.json", dir_fd=case_fd, follow_symlinks=False)
            except OSError:
                continue  # no case.json: not a case
            finally:
                os.close(case_fd)
            if spec.st_mtime < since:
                continue  # a past round's case
            _copy_dir(top, entry, into / entry, f"{FOLDER}/{entry}", budget)
    finally:
        os.close(top)
    return into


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


def load(cases: Path) -> list[dict[str, Any]]:
    """The cases in ``cases`` (the platform's copy, `snapshot`), as
    `create_ops.run_adversarial` runs them. Raises `CaseError` when they cannot run as
    written: more than `MAX_CASES`, a knob outside the case's ``input/``, or a
    ``case.json`` that is not one."""
    cases_dir = Path(cases)
    found: list[dict[str, Any]] = []
    for case_dir in sorted(p for p in cases_dir.iterdir() if p.is_dir()) if cases_dir.is_dir() else ():
        where = f"{FOLDER}/{case_dir.name}"
        try:
            spec = json.loads((case_dir / "case.json").read_text())
        except (OSError, ValueError) as exc:
            raise CaseError(f"{where}/case.json is not JSON: {exc}") from exc
        if not isinstance(spec, dict):
            raise CaseError(f"{where}/case.json is not an object")
        name = str(spec.get("id") or case_dir.name)
        if not _ID.match(name):
            raise CaseError(f"{where}: id {name!r} is not a plain name")
        knobs = spec.get("knobs") or {}
        if not isinstance(knobs, dict):
            raise CaseError(f"{where}: knobs is an object of knob values")
        expect = str(spec.get("expect") or "").strip()
        if not expect:
            raise CaseError(f"{where}: expect says, in words, what a right result is")
        mode = str(spec.get("mode") or "")
        if mode and not _ID.match(mode):
            raise CaseError(f"{where}: mode {mode!r} is a mode of the package, by name")
        values = {str(knob): _knob(case_dir, str(knob), value) for knob, value in knobs.items()}
        found.append({"name": name, "family": "qa", "expect": expect, "knobs": values,
                      **({"mode": mode} if mode else {}), "path": str(case_dir)})
    if len(found) > MAX_CASES:
        raise CaseError(f"{len(found)} cases in {FOLDER}/; give at most {MAX_CASES} live runs")
    if len({case["name"] for case in found}) != len(found):
        raise CaseError(f"two cases in {FOLDER}/ share an id")
    return found


#: The most of one case's error a reason or a pull request line carries (`brief`).
BRIEF_LIMIT = 300


def _homes() -> list[str]:
    """The person's home folder, as the environment and the account spell it."""
    import pwd

    found = [os.environ.get("HOME") or "", pwd.getpwuid(os.getuid()).pw_dir]
    return [home.rstrip("/") for home in dict.fromkeys(found) if home.strip("/")]


def brief(text: Any, run_dir: Path, limit: int = BRIEF_LIMIT) -> str:
    """``text`` on one line for a reason or the pull request: paths inside the run folder
    written relative to it, the home folder as ``~``, and, past about ``limit``
    characters, its head and its tail around an ellipsis. Head and tail, not the head
    alone: a timed-out run's text (`sandbox.SandboxResult.problem`) says what stopped it
    first and ends with its last stderr lines, the cause."""
    said = " ".join(str(text or "").split())
    for root in dict.fromkeys((str(Path(run_dir)), str(Path(run_dir).resolve()))):
        said = said.replace(root.rstrip("/") + "/", "")
    for home in _homes():
        said = said.replace(home + "/", "~/")
    if len(said) <= limit:
        return said
    head = said[:limit // 3].rsplit(" ", 1)[0]
    tail = said[-(limit - len(head) - 3):]
    tail = tail.split(" ", 1)[1] if " " in tail[:40] else tail
    return f"{head} … {tail}"


def shield_problem(ctx: Any) -> str:
    """Why the mode's runs could not run behind the shield here, or "" when they can
    (`run_confine.shield_unavailable` for the route the smoke's model calls take)."""
    from refactory_dsh import create_ops, run_confine

    route = create_ops._model_context(ctx)  # noqa: SLF001 - the route the smoke is given
    return run_confine.shield_unavailable(route)


def _write(ctx: Any, receipt: dict[str, Any]) -> dict[str, Any]:
    ctx.write_json(RECEIPT, receipt)
    return receipt


def _missing_inputs(declared: tuple[str, ...],
                    resolved: list[Any]) -> list[str]:
    """Declared input names the case did not provide a value for."""
    resolved_names = {inp.name for inp in resolved if inp.kind == "knob"}
    return [name for name in declared if name not in resolved_names]


def _row(case: dict[str, Any], result: dict[str, Any], outcome: dict[str, Any],
         *, declared: tuple[str, ...] = (),
         resolved_inputs: list[Any] | None = None) -> dict[str, Any]:
    from refactory_dsh import create_ops

    ran = outcome["result"]
    folder = Path(result["workdir"])
    if outcome.get("setup_failed"):
        status, ok, error, score = "not_run", False, ran.stdout, None
    else:
        ok, error, score = create_ops.case_outcome(ran, folder)
        if not ok and resolved_inputs is not None:
            missing = _missing_inputs(declared, resolved_inputs)
            if missing:
                status, score = "not_run", None
                error = (f"the case does not provide {', '.join(repr(n) for n in missing)} "
                         f"the mode requires; re-run with "
                         f"{'it' if len(missing) == 1 else 'them'}")
            else:
                status = "timed_out" if ran.timed_out else "ran"
        else:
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
    """Wait for QA's cases (`READY`), copy them (`snapshot`), run the built mode on the
    copy as the success author's cases run (`success_author.run_cases`), and write
    `RECEIPT`. What the runs produce is QA's to judge; what every run of the check is held
    to (the person's input, the run's copies of its input, its own folder) raises here as
    it does for the other stages, and so does a budget run out."""
    import uuid

    from refactory_dsh import create_ops, sandbox, target_guard

    run_dir = Path(ctx.workdir)
    since = round_start(run_dir)
    shutil.rmtree(run_dir / RUNS, ignore_errors=True)  # the last round's, read by its QA
    if ctx.facts.get("fix_round") and not ctx.facts.get("fix_for_qa_director"):
        return _write(ctx, {"status": "none", "cases": [],
                            "reason": "a fix round with no QA item: QA writes no cases"})
    problem = shield_problem(ctx)
    if problem:
        # C62 skipped: said to QA (the receipt, at once), to the person (a run warning)
        # and to the judges (`design_ops.gate_judges` lists it on the pull request).
        reason = (f"nothing ran: the mode may run only behind the shield, and it is not "
                  f"available here ({problem})")
        target_guard.warn(f"QA's live runs did not happen: {reason}")
        return _write(ctx, {"status": "refused", "cases": [], "reason": reason})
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
    # The platform's copy, outside the run directory: only it is run.
    # Under refactory's own store (`run_confine.inputs_store`): outside the run, outside the
    # temporary area an agent's workspace policy lets it write (QA's shell may write /tmp),
    # denied by the run fence and covered by the shield. 0700 as well.
    import hashlib

    from refactory_dsh import run_confine

    area = (run_confine.inputs_store() / "qa-cases"
            / hashlib.sha256(str(run_dir.resolve()).encode()).hexdigest()[:16])
    area.mkdir(parents=True, exist_ok=True, mode=0o700)
    area.chmod(0o700)
    copied = area / uuid.uuid4().hex
    try:
        try:
            cases = load(snapshot(run_dir, copied, since=since))
        except CaseError as exc:
            return _write(ctx, {"status": "invalid", "cases": [], "reason": str(exc)})
        if not cases:
            return _write(ctx, {"status": "none", "cases": [],
                                "reason": f"{FOLDER}/{READY} was written with no case folder"})
        _write(ctx, {"status": "running",
                     "cases": [{"id": case["name"], "expect": case["expect"]} for case in cases]})
        ran = create_ops.run_adversarial(
            ctx, project=project, guard=guard / "qa", identifier=identifier,
            described=described, check_input=False, agent_nodes=agent_nodes, cases=cases,
            output_root=run_dir / RUNS, receipt_name=RECEIPT, own_inputs=copied,
            copy_own=copy_own,
            timeout_s=int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S)))
    finally:
        shutil.rmtree(copied, ignore_errors=True)
    if ran is None:
        return _write(ctx, {"status": "none", "cases": [], "reason": "nothing to run"})
    brief_data = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief_data.get("requires_input")
                     or create_ops.declared_inputs(ctx.knob("requires_input", "")))
    rows = [_row(plan["case"], result, outcome,
                 declared=declared, resolved_inputs=plan.get("inputs"))
            for plan, result, outcome
            in zip(ran["planned"], ran["results"], ran["outcomes"])]
    statuses = {row["status"] for row in rows}
    status = ("ran" if "ran" in statuses else "timed_out" if "timed_out" in statuses
              else "error")
    reason = {} if status == "ran" else {
        "reason": "no case ran to its end: " + "; ".join(
            f"{row['id']}: {row['status']}: {brief(row['error'], run_dir)}" for row in rows)}
    return _write(ctx, {"status": status, "mode": identifier, "cases": rows, **reason})
