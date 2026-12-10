"""What a package check spent its time on, stage by stage: observability only.

`package_check.check` runs its stages at once (`package_check._run_stages`), so its time
is the slowest stage's, not their sum. This records, for each stage that ran, when it
started and ended (UTC), its seconds, the model requests its mode runs made (each run's
own count, as `sandbox.smoke` reports it, or the spine's worker receipts in the run's
folder when the run reported none), and whether it was the critical path: the stage whose
end set the check's end. The record goes in the self-check's entry of
``self-check-record.jsonl`` and in ``check-record.json`` beside the reviews.

After a pass, the critical-path stage's case folder is kept. The platform's cases and the
success author's runs are removed once recorded (`platform_cases.judge`,
`success_author.run_cases`); while a check records, their folders are held instead
(`release`), and only the critical one is kept, as the folder `KEPT` in the run's cases
folder (`platform_cases.cases_root`, outside the run directory, as the cases are),
replacing the last one kept, so a run keeps at most one. One over `CAP_BYTES` keeps only
its logs, its result files, its ``.refactory/events.jsonl`` and its receipts. A stage
whose runs go in the run directory (the smoke, the empty-input run, the builder's cases)
leaves them there already, and the record names the critical case's folder in place.

Nothing here changes what the check finds or says: every hook swallows its own errors,
and a check with the recording off (`Off`) runs and removes as before.
"""
from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

#: The most a kept folder may hold whole; one over it keeps only what `_wanted` names.
CAP_BYTES = 50 * 1024 * 1024

#: The kept folder, under the run's cases folder (`platform_cases.cases_root`).
KEPT = "critical-case"

#: Where folders wait, under the cases folder, until the check knows its critical path.
HELD = ".held"

#: Folders a capped copy leaves out whatever they hold.
LEFT_OUT_DIRS = frozenset({"node_modules", ".venv", "venv", "site-packages", "worktrees",
                           "worktree", ".git", "__pycache__", "input-copies"})

_RECORDER: contextvars.ContextVar[Any] = contextvars.ContextVar("check_timings", default=None)
_STAGE: contextvars.ContextVar[Any] = contextvars.ContextVar("check_timings_stage",
                                                              default=None)


def _iso(wall: float) -> str:
    return (_dt.datetime.fromtimestamp(wall, _dt.timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"))


class _Stage:
    def __init__(self, name: str, parallel: bool):
        self.name, self.parallel = name, parallel
        self.wall, self.start = time.time(), time.monotonic()
        self.end: float | None = None
        self.requests = self.runs = 0
        self.lock = threading.Lock()

    def close(self) -> None:
        if self.end is None:
            self.end = time.monotonic()


class Recorder:
    """One package check's record (`start`)."""

    def __init__(self, workdir: Path, *, cases: Path, receipts: dict[str, str],
                 remove: Callable[[Path], None]):
        self.workdir, self.cases = Path(workdir), Path(cases)
        self.receipts, self.remove = dict(receipts), remove
        self.stages: list[_Stage] = []
        self.held: dict[str, list[tuple[Path, Path, list[dict[str, Any]]]]] = {}
        self.lock = threading.Lock()

    def begin(self, name: str, *, parallel: bool = False) -> _Stage:
        stage = _Stage(name, parallel)
        with self.lock:
            self.stages.append(stage)
        return stage

    @contextlib.contextmanager
    def stage(self, name: str, *, parallel: bool = False) -> Iterator[None]:
        """Time the block as the stage ``name``; mode runs in it count toward it."""
        stage = self.begin(name, parallel=parallel)
        token = _STAGE.set(stage)
        try:
            yield
        finally:
            _STAGE.reset(token)
            stage.close()

    def wrap(self, name: str, job: Callable[[], Any]) -> Callable[[], Any]:
        """``job`` as one of the stages run at once; it returns and raises as before."""
        def timed() -> Any:
            with self.stage(name, parallel=True):
                return job()
        return timed

    def hold(self, stage: str, folder: Path, cases: list[dict[str, Any]]) -> bool:
        """Move ``folder`` aside until the check ends (`finish`); False when it cannot,
        and the caller removes it as before."""
        folder = Path(folder)
        if not folder.is_dir() or folder.is_symlink():
            return False
        target = self.cases / HELD / uuid.uuid4().hex
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(folder, target)
        with self.lock:
            self.held.setdefault(stage, []).append((folder, target, list(cases)))
        return True

    def finish(self, ctx: Any, *, passed: bool) -> list[dict[str, Any]]:
        """Close the record: every stage's entry, the critical path marked, and after a
        pass its case folder kept. Every held folder is gone after it."""
        now = time.monotonic()
        for stage in self.stages:
            if stage.end is None:
                stage.end = now
        entries = [{"stage": s.name, "start": _iso(s.wall),
                    "end": _iso(s.wall + (s.end - s.start)),
                    "seconds": round(s.end - s.start, 3), "model_requests": s.requests,
                    "runs": s.runs, "parallel": s.parallel, "critical_path": False}
                   for s in self.stages]
        try:
            if entries:
                pool = [i for i, s in enumerate(self.stages) if s.parallel] or [
                    i for i, s in enumerate(self.stages) if s.name != "verdicts"] or [0]
                critical = max(pool, key=lambda i: self.stages[i].end or 0.0)
                entries[critical]["critical_path"] = True
                if passed:
                    try:
                        kept = self._keep(ctx, self.stages[critical].name)
                    except Exception as exc:  # noqa: BLE001 - the timings still stand
                        kept = {"error": f"{type(exc).__name__}: {exc}"}
                    if kept:
                        entries[critical]["kept"] = kept
        finally:
            self._drop_held()
        return entries

    def _drop_held(self) -> None:
        for held in self.held.values():
            for _folder, target, _cases in held:
                with contextlib.suppress(OSError):
                    self.remove(target)
        self.held.clear()

    def _keep(self, ctx: Any, stage: str) -> dict[str, Any] | None:
        held = self.held.get(stage)
        if held:
            return self._keep_held(held)
        return _in_place(ctx, self.receipts.get(stage))

    def _keep_held(self, held: list[tuple[Path, Path, list[dict[str, Any]]]]
                   ) -> dict[str, Any] | None:
        source, case_name = None, ""
        slowest = _slowest([case for _f, _t, cases in held for case in cases])
        if slowest is not None:
            path = Path(str(slowest.get("workdir") or ""))
            for folder, target, _cases in held:
                if path.is_relative_to(folder) and (target / path.relative_to(folder)).is_dir():
                    source = target / path.relative_to(folder)
                    case_name = str(slowest.get("name") or slowest.get("family") or "")
                    break
        if source is None:
            source = held[-1][1]
        kept = self.cases / KEPT
        if kept.exists() or kept.is_symlink():
            self.remove(kept)
        size = _size(source)
        record: dict[str, Any] = {"path": str(kept), "bytes": size, "how": "moved",
                                  **({"case": case_name} if case_name else {})}
        if size <= CAP_BYTES:
            os.rename(source, kept)
            return record
        copied, left_out = _copy_capped(source, kept)
        return {**record, "how": "capped", "bytes": copied, "folder_bytes": size,
                "left_out_files": left_out}


def _slowest(cases: list[dict[str, Any]]) -> dict[str, Any] | None:
    timed = [case for case in cases if case.get("workdir")]
    if not timed:
        return None
    return max(timed, key=lambda case: float(case.get("elapsed_s") or 0.0))


def _in_place(ctx: Any, name: str | None) -> dict[str, Any] | None:
    """The critical case's folder where its stage left it, in the run directory, as its
    receipt ``name`` says."""
    receipt = (ctx.read_json(name, {}) or {}) if name and ctx.exists(name) else {}
    cases = receipt.get("cases") if isinstance(receipt.get("cases"), list) else []
    slowest = _slowest([case for case in cases if isinstance(case, dict)])
    found = slowest or receipt
    folder = Path(str(found.get("workdir") or "")) if found.get("workdir") else None
    if folder is None or not folder.is_dir():
        return None
    return {"path": str(folder), "bytes": _size(folder), "how": "in_place",
            **({"case": str(slowest.get("name"))} if slowest and slowest.get("name") else {})}


def _size(folder: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(folder):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(dirpath, name)).st_size
    return total


def _wanted(relative: Path) -> int | None:
    """Which of a capped folder's files it keeps, by priority (lower first); None for
    the rest: the events and receipts, then logs, then result files."""
    if any(part in LEFT_OUT_DIRS for part in relative.parts[:-1]):
        return None
    name = relative.name
    if relative.parts[:1] == (".refactory",) and (
            name == "events.jsonl" or "workers" in relative.parts or "receipt" in name):
        return 0
    if name.endswith(".log") or name in ("stdout.txt", "stderr.txt"):
        return 1
    if relative.suffix in (".json", ".jsonl", ".txt", ".md", ".csv"):
        return 2
    return None


def _copy_capped(source: Path, target: Path) -> tuple[int, int]:
    """Copy what `_wanted` keeps of ``source`` into ``target``, within `CAP_BYTES`."""
    picked: list[tuple[int, int, Path]] = []
    left_out = 0
    for dirpath, _dirs, files in os.walk(source):
        for name in files:
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file():
                left_out += 1
                continue
            rank = _wanted(path.relative_to(source))
            if rank is None:
                left_out += 1
                continue
            picked.append((rank, path.stat().st_size, path))
    copied = 0
    target.mkdir(parents=True)
    for _rank, size, path in sorted(picked):
        if copied + size > CAP_BYTES:
            left_out += 1
            continue
        dest = target / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        copied += size
    return copied, left_out


class _NoStage:
    def close(self) -> None:
        return None


class Off:
    """No record: the check runs, and removes its case folders, as without this module."""

    def begin(self, name: str, *, parallel: bool = False) -> Any:
        return _NoStage()

    @contextlib.contextmanager
    def stage(self, name: str, *, parallel: bool = False) -> Iterator[None]:
        yield

    def wrap(self, name: str, job: Callable[[], Any]) -> Callable[[], Any]:
        return job

    def hold(self, stage: str, folder: Path, cases: list[dict[str, Any]]) -> bool:
        return False

    def finish(self, ctx: Any, *, passed: bool) -> list[dict[str, Any]]:
        return []


_OFF = Off()


def start(workdir: Path, *, cases: Path, receipts: dict[str, str],
          remove: Callable[[Path], None]) -> Recorder | Off:
    """A new check's record (tests replace this to turn the recording off): ``cases`` is
    the run's cases folder, where a folder is held and kept; ``receipts`` each stage's
    receipt in the run directory; ``remove`` how a folder is removed."""
    return Recorder(workdir, cases=cases, receipts=receipts, remove=remove)


def current() -> Recorder | Off:
    return _RECORDER.get() or _OFF


@contextlib.contextmanager
def recording(recorder: Recorder | Off) -> Iterator[Recorder | Off]:
    token = _RECORDER.set(recorder)
    try:
        yield recorder
    finally:
        _RECORDER.reset(token)


def begin(name: str) -> Any:
    """Start the current check's sequential stage ``name``, with no mode run of its own;
    `close` it, or the check's end does."""
    try:
        return current().begin(name)
    except Exception:  # noqa: BLE001 - the record never stops the check
        return _NoStage()


@contextlib.contextmanager
def stage(name: str) -> Iterator[None]:
    """The current check's stage ``name`` (`Recorder.stage`); nothing when none records."""
    try:
        block = current().stage(name)
        block.__enter__()
    except Exception:  # noqa: BLE001 - the record never stops the check
        block = None
    try:
        yield
    finally:
        if block is not None:
            with contextlib.suppress(Exception):
                block.__exit__(None, None, None)


def wrap(name: str, job: Callable[[], Any]) -> Callable[[], Any]:
    try:
        return current().wrap(name, job)
    except Exception:  # noqa: BLE001 - the record never stops the check
        return job


def count_run(result: Any, workdir: Path) -> None:
    """Count one mode run's model requests toward the stage it ran in: its own count, or
    the spine's worker receipts it left when it reported none."""
    try:
        cell = _STAGE.get()
        if cell is None:
            return
        calls = (getattr(result, "payload", None) or {}).get("model_calls")
        if not isinstance(calls, int) or isinstance(calls, bool):
            from refactory_dsh.dsh_runtime import spine_model_calls

            calls = spine_model_calls(Path(workdir))
        with cell.lock:
            cell.requests += int(calls)
            cell.runs += 1
    except Exception:  # noqa: BLE001 - the record never stops the check
        pass


def release(stage: str, folder: Path, remove: Callable[[Path], None], *,
            cases: list[dict[str, Any]] | None = None) -> None:
    """Where a stage removed its recorded case folder: hold it for the check's record
    (`Recorder.hold`), or, when none records or it cannot be held, ``remove`` it as
    before."""
    try:
        held = current().hold(stage, Path(folder), cases or [])
    except Exception:  # noqa: BLE001 - the record never stops the check
        held = False
    if not held:
        remove(Path(folder))
