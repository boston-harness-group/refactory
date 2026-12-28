"""Reading a finished run: the past an optimizer is allowed to learn from.

A run leaves everything it did on disk. This module turns a run directory back
into objects, so an optimizer can consult a *previous* run — "the last three runs
all plateaued at grid=18" is a real prior, and it is only available if the
artifacts are readable rather than merely present.

It reads `report.json` when there is one and falls back to the per-candidate run
directories when there is not, so a run that crashed before writing its report is
still partly usable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

#: The file every complete run writes, and the marker of a readable run.
REPORT = "report.json"

#: The run directory's layout version. Bumped when a field is added, renamed or
#: removed, so a reader fails loudly instead of reading an older report as if it
#: were current. The state dict already works this way; this is the same rule.
RUN_VERSION = 1

#: Where a run records its own version.
RUN_FILE = "run.json"

#: The append-only event log a run is replayed from, and the only place a
#: candidate's whole state is written down.
JOURNAL = "journal.jsonl"


class RunVersionError(ValueError):
    """A run directory was written by a different layout."""

#: How many candidates a summary keeps, so a prior cannot become a payload.
DEFAULT_LIMIT = 40

#: Wording that names a held-out part. A summary an optimizer reads states train facts
#: only, so a text that mentions one of these is left out of it whole.
_HELD_OUT = re.compile(r"(?i)(?<![a-z])(test|h(?:o|e)ld[\s_-]*out)")


def _train_only(text: Any) -> str:
    """``text``, or empty when it mentions a held-out part (a strategy's free-text bound
    such as "seed scored on train, val and test")."""
    text = "" if text is None else str(text)
    return "" if _HELD_OUT.search(text) else text


@dataclass(frozen=True)
class RunArchive:
    """A finished run, as much of it as is worth carrying forward."""

    path: Path
    mode: str = ""
    optimizer: str = ""
    bound: str = ""
    evaluations: int = 0
    seed_score: float | None = None
    best_score: float | None = None
    candidates: tuple[dict[str, Any], ...] = ()
    rejection_codes: dict[str, int] = field(default_factory=dict)
    accepted_op_mix: dict[str, int] = field(default_factory=dict)
    knob_attribution: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False

    def summary(self) -> dict[str, Any]:
        """The bounded form an optimizer prompt receives: train facts only. Its scores are
        train scores (`_from_report`), and a text that names a held-out part (test,
        holdout) is left out, so no test number or test wording reaches the optimizer."""
        return {
            "path": str(self.path),
            "mode": self.mode,
            "optimizer": self.optimizer,
            "bound": _train_only(self.bound),
            "evaluations": self.evaluations,
            "seed_score": self.seed_score,
            "best_score": self.best_score,
            "improved": (
                self.best_score > self.seed_score
                if self.best_score is not None and self.seed_score is not None
                else None
            ),
            "best_edits": self.candidates[0].get("edits") if self.candidates else None,
            "rejection_codes": self.rejection_codes,
            "accepted_op_mix": self.accepted_op_mix,
            "knob_attribution": self.knob_attribution,
            "candidates": len(self.candidates),
            "candidates_truncated": self.truncated,
            "structural_history": self._structural_history(),
        }

    def _structural_history(self) -> list[dict[str, Any]]:
        """Every structural candidate from this run, with per-item effects where scored.

        Each entry carries: kind, edits_summary, refused, refusal_text, and when
        scored: per_item_effect (fixed/broken/unchanged counts with item ids) and val.
        Missing fields in older report.json produce empty values."""
        history: list[dict[str, Any]] = []
        for candidate in self.candidates:
            edits = candidate.get("edits") or candidate.get("own") or []
            structural_ops = [e for e in edits if isinstance(e, dict)
                              and e.get("op") in _STRUCTURAL_OPS]
            if not structural_ops:
                continue
            entry: dict[str, Any] = {
                "kind": structural_ops[0].get("op", "unknown"),
                "edits_summary": [{"op": e.get("op"), "step": e.get("step") or e.get("after")}
                                  for e in structural_ops],
                "refused": bool(candidate.get("refused")),
                "refusal_text": candidate.get("refusal_text") or candidate.get("reason", ""),
            }
            parent_items = candidate.get("parent_item_results") or {}
            own_items = candidate.get("item_results") or {}
            if own_items and parent_items:
                fixed, broken, unchanged = [], [], []
                all_ids = sorted(set(parent_items) | set(own_items))
                for item_id in all_ids:
                    parent_ok = parent_items.get(item_id, {}).get("passed", False)
                    own_ok = own_items.get(item_id, {}).get("passed", False)
                    if own_ok and not parent_ok:
                        fixed.append(item_id)
                    elif parent_ok and not own_ok:
                        broken.append(item_id)
                    else:
                        unchanged.append(item_id)
                entry["per_item_effect"] = {
                    "fixed": fixed, "broken": broken, "unchanged": unchanged,
                }
            entry["val"] = candidate.get("val_score") or candidate.get("score")
            history.append(entry)
        return history


_STRUCTURAL_OPS = {"insert", "remove", "parallelize", "serialize", "branch", "rewire",
                   "loop", "route", "split", "merge", "fallback", "map"}


def read_run(path: Path, *, limit: int = DEFAULT_LIMIT) -> RunArchive:
    """Read one run directory. Raises when there is nothing readable there."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is not a run directory")
    _check_version(path)

    report_path = path / REPORT
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text())
        except json.JSONDecodeError:
            report = None
        if isinstance(report, dict):
            return _from_report(path, report, limit=limit)
    candidates = _from_run_dirs(path, limit=limit)
    if not candidates:
        raise FileNotFoundError(f"{path} holds no report and no candidate runs")
    return RunArchive(path=path, candidates=tuple(candidates), truncated=len(candidates) >= limit)


def _check_version(path: Path) -> None:
    """Refuse a run written by a different layout, rather than half-read it.

    A directory with no ``run.json`` predates versioning, so its layout is unknown
    and reading it would be a guess.
    """
    version_file = path / RUN_FILE
    if not version_file.exists():
        if (path / REPORT).exists() or (path / "runs").is_dir():
            raise RunVersionError(
                f"{path} has no {RUN_FILE}, so it was written before runs were "
                "versioned and its layout cannot be assumed"
            )
        return
    try:
        payload = json.loads(version_file.read_text())
    except json.JSONDecodeError as exc:
        raise RunVersionError(f"{version_file} is not readable: {exc}") from exc
    version = payload.get("version") if isinstance(payload, dict) else None
    if version != RUN_VERSION:
        raise RunVersionError(
            f"{path} was written by layout version {version!r}, not {RUN_VERSION}"
        )


def _from_report(path: Path, report: dict[str, Any], *, limit: int) -> RunArchive:
    board = list(report.get("leaderboard") or ())
    return RunArchive(
        path=path,
        mode=str(report.get("mode", "")),
        optimizer=str(report.get("optimizer", "")),
        bound=str(report.get("bound", "")),
        evaluations=int(report.get("evaluations") or 0),
        seed_score=_number(report.get("seed_score")),
        # A validation-gated run's report gives its winner's val score as best_score
        # (best_score_basis); an optimizer is never shown a held-out number, so the
        # train score it reports beside it is carried forward instead. Any basis other
        # than train (val, test, a holdout) is treated the same way.
        best_score=_number(report.get("best_train_score")
                           if str(report.get("best_score_basis") or "train").strip()
                           .lower().split(":")[0] != "train"
                           else report.get("best_score")),
        candidates=tuple(board[:limit]),
        rejection_codes=dict(report.get("rejection_codes") or {}),
        accepted_op_mix=dict(report.get("accepted_op_mix") or {}),
        knob_attribution=dict(report.get("knob_attribution") or {}),
        truncated=len(board) > limit,
    )


def _from_run_dirs(path: Path, *, limit: int) -> list[dict[str, Any]]:
    """Fall back to the per-candidate files a partial run still left behind."""
    found: list[dict[str, Any]] = []
    runs = path / "runs"
    if not runs.is_dir():
        return found
    for candidate_path in sorted(runs.glob("*/candidate.json")):
        try:
            payload = json.loads(candidate_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(payload, dict):
            found.append(payload)
    found.sort(key=lambda row: -(row.get("score") or 0.0))
    return found[:limit]


def find_runs(root: Path, *, limit: int = 3, exclude: Path | None = None) -> list[RunArchive]:
    """Readable runs under ``root``, newest first, excluding one directory.

    Sibling run directories, not nested ones: a run root is one run, and the
    previous runs a caller cares about are the ones beside it.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    exclude = Path(exclude).resolve() if exclude else None
    found: list[tuple[float, Path]] = []
    for entry in root.iterdir():
        if not entry.is_dir() or entry.name == "runs":
            continue
        if exclude is not None and entry.resolve() == exclude:
            continue
        if not (entry / REPORT).exists() and not (entry / "runs").is_dir():
            continue
        found.append((entry.stat().st_mtime, entry))
    found.sort(reverse=True)

    archives: list[RunArchive] = []
    for _mtime, path in found[:limit]:
        try:
            archives.append(read_run(path))
        except (FileNotFoundError, RunVersionError):
            # A run we cannot read is not a prior we can use, and is not an error:
            # an older layout is expected to be sitting next to a newer one.
            continue
    return archives


def prior_summaries(root: Path, *, limit: int = 3, exclude: Path | None = None) -> list[dict[str, Any]]:
    """The bounded summaries an optimizer prompt carries."""
    return [archive.summary() for archive in find_runs(root, limit=limit, exclude=exclude)]


def memory_paths(paths: Sequence[str | Path]) -> list[Path]:
    """The ``memory_from`` run folders, each checked to be a folder holding a
    ``journal.jsonl``: a missing one is an error (``FileNotFoundError``), never skipped."""
    found = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_dir():
            raise FileNotFoundError(
                f"memory_from path does not exist or is not a directory: {path}")
        if not (path / "journal.jsonl").is_file():
            raise FileNotFoundError(
                f"memory_from path has no journal.jsonl: {path}")
        found.append(path)
    return found


def structural_history_from_paths(paths: Sequence[str | Path], *,
                                  every: bool = False) -> list[dict[str, Any]]:
    """The structural changes earlier runs tried, from explicit run folders
    (``memory_from``): `optim.structure_memory.structural_entries` of each folder's
    ``journal.jsonl``, each entry naming its folder under ``run`` and, where the folder
    holds the result of tuning its changes (`structure_memory.tuned_results`), that
    result under ``tuned`` (item ids as
    journaled: `structure_memory.key_val_items` before a proposer sees them). A missing folder or
    journal (`memory_paths`) and a journal line that is not a JSON object
    (``ValueError``, with its line number) are errors, never skipped. ``every`` is
    `structural_entries`' own: the changes that are not structural too."""
    entries: list[dict[str, Any]] = []
    for path in memory_paths(paths):
        entries += [{**entry, "run": str(path)}
                    for entry in _structural_entries_from_journal(path / "journal.jsonl",
                                                                  every=every)]
    return entries


def _structural_entries_from_journal(journal_path: Path, *,
                                     every: bool = False) -> list[dict[str, Any]]:
    """`structural_entries` from a run's journal: its ``candidate``, ``rejection``,
    ``train_records``, ``part_result`` and ``smoke`` events, as the loop that wrote
    them held them; its strategy from ``start``, and the candidates its val gate
    applied from ``checkpoint``."""
    from refactory_dsh.optim import structure_memory
    from refactory_dsh.optim.types import Candidate, Rejection

    candidates: dict[str, Candidate] = {}
    rejections: list[Rejection] = []
    train_records: dict[str, list[dict[str, Any]]] = {}
    part_results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    trials: dict[str, dict[str, Any]] = {}
    strategy, applied = "", set()
    with open(journal_path) as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{journal_path}: line {number} is not readable JSON "
                                 f"({exc.msg}); memory_from reads whole journals only") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{journal_path}: line {number} is not a JSON object; "
                                 "memory_from reads whole journals only")
            event, cid = record.get("event"), str(record.get("id") or "")
            if event == "candidate" and cid:
                candidates.setdefault(cid, Candidate(
                    id=cid, parent=record.get("parent"), state=dict(record.get("state") or {}),
                    edits=list(record.get("edits") or ()),
                    step_edits=int(record.get("step_edits", 1))))
            elif event == "rejection":
                rejections.append(Rejection(
                    attempt=int(record.get("attempt") or 0), edit=record.get("edit") or {},
                    reasons=list(record.get("reasons") or ()),
                    repaired=str(record.get("repaired") or "")))
            elif event == "train_records" and cid:
                train_records[cid] = list(record.get("records") or ())
            elif event == "part_result" and cid:
                part_results.setdefault(cid, {}).setdefault(
                    str(record.get("part")), []).append(dict(record.get("result") or {}))
            elif event == "smoke" and cid:
                trials[cid] = record
            elif event == "start":
                strategy = str((record.get("config") or {}).get("strategy") or "")
            elif event == "checkpoint" and record.get("applied"):
                applied.add(str(record["applied"]))
    entries = structure_memory.structural_entries(
        list(candidates.values()), rejections, train_records, part_results, trials,
        applied=applied, every=every,
        kept=(structure_memory.KEPT_BY_STRUCTURE_STEP if strategy == "structure_step"
              else structure_memory.IN_POPULATION))
    # What its changes scored once each and its start were tuned (`ROUND_RESULT`).
    tuned = structure_memory.tuned_results(journal_path.parent)
    return [{**entry, "tuned": tuned[entry["candidate"]]}
            if entry.get("candidate") in tuned else entry for entry in entries]


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
