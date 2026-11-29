"""Declared-input protection for create-mode smoke runs (C18).

The smoke must never alter the person's real files. This module resolves,
baselines, copies, and checks declared inputs — the same code paths for knob
inputs and data-node sources — so that ``smoke()`` runs on copies and any
modification of the originals is caught.

``resolve`` → ``baseline`` → ``copy`` → (run the smoke) → ``check``

The baseline is written once per run (at ``<ctx.workdir>/input-baseline.json``),
not per attempt, so a mode that rewrites the original with the same content
does not pass its retry.  Copies go per attempt under ``<attempt>/input-copies/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class InputCopyFailed(RuntimeError):
    """The person's input could not be copied for a protected run (C18).

    Not the created mode's defect, so it is never sent to repair, and its text quotes
    the person's paths, so it is never classified by its words.
    """


class InputChanged(ValueError):
    """The smoke run modified the person's input files (C18)."""

    def __init__(
        self, changes: list[str], *,
        receipt: dict[str, Any] | None = None,
        repeated: bool = False,
    ):
        self.changes = changes
        self.receipt = receipt or {}
        self.repeated = repeated
        summary = "; ".join(changes[:5])
        if len(changes) > 5:
            summary += f" (and {len(changes) - 5} more)"
        if repeated:
            super().__init__(
                f"the created mode wrote into your input again after a fix: {summary}; "
                "restore it from your own copy and rerun"
            )
        else:
            super().__init__(f"input folder was modified: {summary}")


@dataclass(frozen=True)
class DeclaredInput:
    kind: str  # "knob" | "source"
    name: str
    path: Path
    source_format: str = ""


BASELINE_FILE = "input-baseline.json"
_CHANGES_FILE = "input-changes.json"
#: Every change any check of this run found, in order, kept for the run's ending:
#: the person restores these files from their own copy.
DAMAGE_FILE = "input-damage.json"
_SKIP_NAMES = frozenset({".factory", ".git"})


def resolve(
    identifier: str,
    project: Path,
    described: dict[str, Any] | None,
    *,
    samples: dict[str, str] | None = None,
    declared: tuple[str, ...] = (),
) -> list[DeclaredInput]:
    """Every declared input as (kind, name, resolved path).

    Covers knob defaults, samples, ``brief.json`` inputs, and data-node
    sources from the describe payload.
    """
    from refactory_dsh.empty_input import _as_path

    samples = samples or {}
    values = dict((described or {}).get("values") or {})
    seen: set[str] = set()
    inputs: list[DeclaredInput] = []

    for name in dict.fromkeys(declared):
        value = samples.get(name) or values.get(name) or ""
        real = _as_path(value, project)
        if real is None:
            continue
        resolved = real.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        inputs.append(DeclaredInput(kind="knob", name=name, path=resolved))

    for node in (described or {}).get("data_nodes") or ():
        source_path = node.get("source_path")
        if not source_path or node.get("task_ref"):
            continue
        node_id = str(node["node"])
        source_format = str(node.get("source_format") or "directory")
        real = _as_path(source_path, project)
        if real is None:
            continue
        resolved = real.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        inputs.append(DeclaredInput(kind="source", name=node_id, path=resolved,
                                    source_format=source_format))

    return inputs


def _hash_path(
    path: Path,
    *,
    skip_names: frozenset[str] = _SKIP_NAMES,
    run_dir: Path | None = None,
) -> dict[str, str]:
    """SHA-256 of every file under *path* (or of *path* itself).

    Skips the same entries that ``copy()`` skips (``.factory``, ``.git``, and
    the run folder) so the baseline never includes files that won't be copied.
    """
    hashes: dict[str, str] = {}
    path = Path(path)
    if not path.exists():
        return hashes
    if path.is_file():
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while chunk := fh.read(65536):
                h.update(chunk)
        hashes[str(path)] = f"{h.hexdigest()}@{path.stat().st_mtime_ns}"
        return hashes
    run_resolved = run_dir.resolve() if run_dir is not None else None

    def _skip_dir(dirpath: str, entry: str) -> bool:
        if entry in skip_names:
            return True
        if run_resolved is not None:
            full = (Path(dirpath) / entry).resolve()
            if full == run_resolved or full.is_relative_to(run_resolved):
                return True
        return False

    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(path, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            # A symlink back into a folder already walked (a loop, or a second link to
            # the same folder): its files are hashed once, under the first path.
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames[:] = [d for d in dirnames if not _skip_dir(dirpath, d)]
        for name in filenames:
            full = Path(dirpath) / name
            if full.is_symlink() and not full.exists():
                # A dangling link has no content; record where it points, so that
                # retargeting or replacing it still counts as a change.
                hashes[str(full)] = "symlink:" + os.readlink(full)
                continue
            try:
                h = hashlib.sha256()
                with open(full, "rb") as fh:
                    while chunk := fh.read(65536):
                        h.update(chunk)
                hashes[str(full)] = f"{h.hexdigest()}@{full.stat().st_mtime_ns}"
            except OSError:
                pass
    return hashes


def baseline(
    run_dir: Path,
    inputs: list[DeclaredInput],
) -> dict[str, str]:
    """Hash the REAL paths once per run; later calls load the stored file.

    The baseline file lives at ``<run_dir>/input-baseline.json`` and stores
    both the resolved inputs and their hashes, so ``check(run_dir)`` can
    reconstruct the inputs without being passed them.
    """
    bf = run_dir / BASELINE_FILE
    if bf.is_file():
        stored = json.loads(bf.read_text())
        return dict(stored["hashes"] if "hashes" in stored else stored)
    combined: dict[str, str] = {}
    for inp in inputs:
        combined.update(_hash_path(inp.path, run_dir=run_dir))
    record = {
        "inputs": [
            {"kind": inp.kind, "name": inp.name, "path": str(inp.path),
             "source_format": inp.source_format}
            for inp in inputs
        ],
        "hashes": combined,
    }
    bf.parent.mkdir(parents=True, exist_ok=True)
    bf.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return combined


def _load_inputs(run_dir: Path) -> list[DeclaredInput]:
    """Read the declared inputs back from the stored baseline file."""
    bf = run_dir / BASELINE_FILE
    if not bf.is_file():
        return []
    stored = json.loads(bf.read_text())
    entries = stored.get("inputs") or []
    return [
        DeclaredInput(
            kind=e["kind"], name=e["name"], path=Path(e["path"]),
            source_format=e.get("source_format", ""),
        )
        for e in entries
    ]


def copy(
    inputs: list[DeclaredInput],
    dest: Path,
    *,
    run_dir: Path,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Copy declared inputs into *dest*, return (knob_overrides, source_overrides).

    Skips ``.factory``, ``.git`` and the run folder itself to prevent recursion
    when the input is ``.`` or contains the run folder. Deletes the previous
    attempt's copies before writing new ones.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    run_resolved = run_dir.resolve()
    knob_overrides: dict[str, str] = {}
    source_overrides: dict[str, dict[str, str]] = {}

    def _ignore(directory: str, entries: list[str]) -> set[str]:
        ignored: set[str] = set()
        d = Path(directory).resolve()
        for entry in entries:
            full = (d / entry).resolve()
            if entry in _SKIP_NAMES:
                ignored.add(entry)
            elif full == run_resolved or full.is_relative_to(run_resolved):
                ignored.add(entry)
            elif (d / entry).is_symlink() and not (d / entry).exists():
                # A dangling link has nothing to copy (the hash records its target).
                ignored.add(entry)
            elif (d / entry).is_symlink() and full.is_dir() and d.is_relative_to(full):
                # A link back into one of its own ancestors would copy forever.
                ignored.add(entry)
        return ignored

    for inp in inputs:
        prefix = "knob" if inp.kind == "knob" else "data"
        copy_dest = dest / f"{prefix}-{inp.name}"
        try:
            if inp.path.is_dir():
                shutil.copytree(
                    inp.path, copy_dest, symlinks=False, dirs_exist_ok=True,
                    ignore=_ignore,
                )
            else:
                copy_dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(inp.path, copy_dest / inp.path.name)
                copy_dest = copy_dest / inp.path.name
        except (shutil.Error, OSError) as exc:
            raise InputCopyFailed(
                f"could not copy your input {inp.path} for a protected run: {exc}"
            ) from exc

        if inp.kind == "knob":
            knob_overrides[inp.name] = str(copy_dest)
        else:
            override: dict[str, str] = {"source_path": str(copy_dest)}
            if inp.source_format:
                override["source_format"] = inp.source_format
            source_overrides[inp.name] = override

    return knob_overrides, source_overrides


def check(
    run_dir: Path,
    inputs: list[DeclaredInput] | None = None,
    *,
    receipt: dict[str, Any] | None = None,
) -> None:
    """Compare current hashes against the stored baseline; raise on change.

    When *inputs* is ``None``, reads the declared inputs from the baseline file,
    so callers like ``gate_qa`` can call ``check(ctx.workdir)`` with nothing else.

    If the same set of changes was already detected on a previous attempt,
    ``InputChanged.repeated`` is set so the caller can stop instead of
    sending it to repair again.
    """
    if inputs is None:
        inputs = _load_inputs(run_dir)
    if not inputs:
        return
    before = baseline(run_dir, inputs)
    after: dict[str, str] = {}
    for inp in inputs:
        after.update(_hash_path(inp.path, run_dir=run_dir))
    diffs = _changes(before, after)
    cf = run_dir / _CHANGES_FILE
    if not diffs:
        # A clean check ends any streak: the same damage later is new, not repeated.
        cf.unlink(missing_ok=True)
        return
    previous: list[str] = []
    if cf.is_file():
        try:
            previous = json.loads(cf.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    repeated = diffs == previous
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(diffs) + "\n")
    _record_damage(run_dir, diffs)
    from refactory_dsh import target_guard
    target_guard.warn(
        f"a run of the created mode wrote into your input: {'; '.join(diffs[:3])}"
        f"{' (and more)' if len(diffs) > 3 else ''}. Restore it from your own copy; "
        "the build goes back for a fix and the run's ending lists every file")
    # Later checks look for NEW writes only, so a mode the repair fixed can pass; the
    # damage found here stays in `DAMAGE_FILE` for the run's ending.
    _rebaseline(run_dir, after)
    raise InputChanged(diffs, receipt=receipt, repeated=repeated)


def _record_damage(run_dir: Path, changes: list[str]) -> None:
    known = damage(run_dir)
    known += [change for change in changes if change not in known]
    (run_dir / DAMAGE_FILE).write_text(json.dumps(known, indent=2) + "\n")


def _rebaseline(run_dir: Path, hashes: dict[str, str]) -> None:
    bf = run_dir / BASELINE_FILE
    record = json.loads(bf.read_text()) if bf.is_file() else {}
    record["hashes"] = hashes
    bf.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def damage(run_dir: Path) -> list[str]:
    """Every change to the person's input this run found (empty when none)."""
    df = Path(run_dir) / DAMAGE_FILE
    try:
        found = json.loads(df.read_text()) if df.is_file() else []
    except (json.JSONDecodeError, OSError):
        return []
    return [str(item) for item in found] if isinstance(found, list) else []


def damage_notice(run_dir: Path) -> str:
    """The run's ending line naming every input file to restore, or ''."""
    found = damage(run_dir)
    if not found:
        return ""
    shown = "; ".join(found[:10]) + (f" (and {len(found) - 10} more)" if len(found) > 10 else "")
    return (f"a run of the created mode wrote into your input during this run: {shown}. "
            "Restore these files from your own copy")


def _differs(old: str, new: str) -> bool:
    """A record is ``<sha256>@<mtime_ns>`` (a rewrite of the same bytes still counts); a
    baseline written before write times were recorded holds the digest alone."""
    if "@" in old and "@" in new:
        return old != new
    return old.split("@", 1)[0] != new.split("@", 1)[0]


def _changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    changed: list[str] = []
    for path in sorted(before.keys() | after.keys()):
        if path not in before:
            changed.append(f"added: {path}")
        elif path not in after:
            changed.append(f"removed: {path}")
        elif _differs(before[path], after[path]):
            changed.append(f"modified: {path}")
    return changed
