"""Declared-input protection for create-mode smoke runs (C18).

The smoke must never alter the person's real files. This module resolves,
baselines, copies, and checks declared inputs — the same code paths for knob
inputs and data-node sources — so that ``smoke()`` runs on copies and any
modification of the originals is caught.

``resolve`` → ``baseline`` → ``copy`` → (run the smoke) → ``check``
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class InputChanged(ValueError):
    """The smoke run modified the person's input files (C18)."""

    def __init__(self, changes: list[str], *, receipt: dict[str, Any] | None = None):
        self.changes = changes
        self.receipt = receipt or {}
        summary = "; ".join(changes[:5])
        if len(changes) > 5:
            summary += f" (and {len(changes) - 5} more)"
        super().__init__(f"input folder was modified: {summary}")


@dataclass(frozen=True)
class DeclaredInput:
    kind: str  # "knob" | "source"
    name: str
    path: Path


BASELINE_FILE = "input-baseline.json"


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
        real = _as_path(source_path, project)
        if real is None:
            continue
        resolved = real.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        inputs.append(DeclaredInput(kind="source", name=node_id, path=resolved))

    return inputs


def _hash_path(path: Path) -> dict[str, str]:
    """SHA-256 of every file under *path* (or of *path* itself)."""
    hashes: dict[str, str] = {}
    path = Path(path)
    if not path.exists():
        return hashes
    if path.is_file():
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while chunk := fh.read(65536):
                h.update(chunk)
        hashes[str(path)] = h.hexdigest()
        return hashes
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=True):
        here = Path(dirpath)
        for name in filenames:
            full = here / name
            try:
                h = hashlib.sha256()
                with open(full, "rb") as fh:
                    while chunk := fh.read(65536):
                        h.update(chunk)
                hashes[str(full)] = h.hexdigest()
            except OSError:
                pass
    return hashes


def baseline(run_dir: Path, inputs: list[DeclaredInput]) -> dict[str, str]:
    """Hash the REAL paths once per run; later calls load the stored file."""
    bf = run_dir / BASELINE_FILE
    if bf.is_file():
        return dict(json.loads(bf.read_text()))
    combined: dict[str, str] = {}
    for inp in inputs:
        combined.update(_hash_path(inp.path))
    bf.parent.mkdir(parents=True, exist_ok=True)
    bf.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n")
    return combined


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
    from refactory_dsh.empty_input import _as_path  # noqa: F811 — used for consistency

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    run_resolved = run_dir.resolve()
    skip_names = {".factory", ".git"}
    knob_overrides: dict[str, str] = {}
    source_overrides: dict[str, dict[str, str]] = {}

    def _ignore(directory: str, entries: list[str]) -> set[str]:
        ignored: set[str] = set()
        d = Path(directory).resolve()
        for entry in entries:
            full = (d / entry).resolve()
            if entry in skip_names:
                ignored.add(entry)
            elif full == run_resolved or full.is_relative_to(run_resolved):
                ignored.add(entry)
            elif run_resolved.is_relative_to(full):
                pass
        return ignored

    for inp in inputs:
        prefix = "knob" if inp.kind == "knob" else "data"
        copy_dest = dest / f"{prefix}-{inp.name}"
        if inp.path.is_dir():
            shutil.copytree(
                inp.path, copy_dest, symlinks=False, dirs_exist_ok=True,
                ignore=_ignore,
            )
        else:
            copy_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(inp.path, copy_dest / inp.path.name)
            copy_dest = copy_dest / inp.path.name

        if inp.kind == "knob":
            knob_overrides[inp.name] = str(copy_dest)
        else:
            source_overrides[inp.name] = {
                "source_path": str(copy_dest),
            }

    return knob_overrides, source_overrides


def check(
    run_dir: Path,
    inputs: list[DeclaredInput],
    *,
    receipt: dict[str, Any] | None = None,
) -> None:
    """Compare current hashes against the stored baseline; raise on change."""
    before = baseline(run_dir, inputs)
    after: dict[str, str] = {}
    for inp in inputs:
        after.update(_hash_path(inp.path))
    diffs = _changes(before, after)
    if diffs:
        raise InputChanged(diffs, receipt=receipt)


def _changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    changed: list[str] = []
    for path in sorted(before.keys() | after.keys()):
        if path not in before:
            changed.append(f"added: {path}")
        elif path not in after:
            changed.append(f"removed: {path}")
        elif before[path] != after[path]:
            changed.append(f"modified: {path}")
    return changed
