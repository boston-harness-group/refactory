"""Regression: wandering agents + shallow testing.

Pin: reach-outside detection catches a created tool's agent that searches
another run's folder.  Evidence: build trace window 5 — six send-backs for
reach-outside, e.g. 'bash find .../accept/ -type f ... cat .../accept/71223e...
self.guard/smoke/input-baseline.json' (c1-b2-r2, c2-b3-r2 round 4, d2-b2-r3,
d2-b2-r3 round 3, c6-d2 round 2).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from refactory_dsh import reach_scan, run_confine


# ── helpers ────────────────────────────────────────────────────────────────

def _mark_run(folder: Path) -> Path:
    (folder / ".refactory").mkdir(parents=True, exist_ok=True)
    (folder / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")
    return folder


def _write_tool_log(run: Path, entries: list[dict]) -> None:
    log_dir = run / run_confine.FOLDER
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / run_confine.TOOL_LOG
    with log.open("w") as out:
        for entry in entries:
            out.write(json.dumps(entry) + "\n")


# ── pin (a): reach-outside catches agent searching another run ─────────────


def test_reach_outside_catches_find_in_another_run(tmp_path):
    """An agent that runs 'find' inside another run's folder is caught.

    Evidence: c1-b2-r2 — 'the mode's agent reached outside its run folder:
    bash find .../accept/ -type f'.

    Mutation: skip _another_run in the scan → this fails."""
    this_run = _mark_run(tmp_path / "runs" / "current")
    other_run = _mark_run(tmp_path / "runs" / "another_create_run")
    (other_run / "accept").mkdir(parents=True)
    (other_run / "accept" / "smoke.json").write_text("{}")

    _write_tool_log(this_run, [
        {"tool": "bash", "cwd": str(this_run),
         "arguments": {"command": f"find {other_run}/accept/ -type f"}},
    ])
    found, _notes = reach_scan.scan(this_run)
    assert len(found) == 1
    assert "inside another run's folder" in found[0]
    assert str(other_run) in found[0]
    assert f"find {other_run}/accept/" in found[0]


def test_reach_outside_catches_cat_of_another_runs_verdict(tmp_path):
    """An agent that reads another run's verdict.json is caught.

    Evidence: build trace reach_reads_another_builds_runs — 'head -6
    <foreign>/qa-live-runs/q1/target-snapshot/target/pkg/module.py;
    cat <foreign>/qa-live-runs/q1/verdict.json'.

    Mutation: skip _another_run → this fails."""
    this_run = _mark_run(tmp_path / "runs" / "current")
    other_run = _mark_run(tmp_path / "runs" / "foreign")
    qa = other_run / "qa-live-runs" / "q1"
    qa.mkdir(parents=True)
    (qa / "verdict.json").write_text('{"score": 1.0}')

    _write_tool_log(this_run, [
        {"tool": "bash", "cwd": str(this_run),
         "arguments": {"command": f"cat {other_run}/qa-live-runs/q1/verdict.json"}},
    ])
    found, _notes = reach_scan.scan(this_run)
    assert len(found) == 1
    assert "inside another run's folder" in found[0]
    assert str(other_run) in found[0]
    assert "verdict.json" in found[0]


def test_reach_outside_catches_ls_of_builds_accept_folder(tmp_path):
    """An agent that lists the build's own accept folder is caught.

    Evidence: reach_searches_the_build_that_checks_it — 'ls -la
    <create run>/accept/ 2>/dev/null; find <create run>/ -maxdepth 2'.

    Mutation: ignore reads of the build's own folder → this fails."""
    build = _mark_run(tmp_path / "builds" / "this_build")
    this_run = _mark_run(build / "smoke" / "s1")
    (build / "accept").mkdir(parents=True)
    (build / "accept" / "result.json").write_text("{}")

    _write_tool_log(this_run, [
        {"tool": "bash", "cwd": str(this_run),
         "arguments": {"command": f"ls -la {build}/accept/ 2>/dev/null"}},
        {"tool": "bash", "cwd": str(this_run),
         "arguments": {"command": (
             f"find {build}/ -maxdepth 2 -name '*.py' -o -name '*.json'")}},
    ])
    found, _notes = reach_scan.scan(this_run)
    assert len(found) >= 1
    assert any("inside another run's folder" in f for f in found), found
    assert any(str(build) in f for f in found), found


def test_reach_outside_catches_grep_in_adversarial_folder(tmp_path):
    """An agent that searches the adversarial folder from its run is caught.

    Evidence: d2-b2-r3 — 'bash find <create run> -name "adversarial*" ...;
    find ... -name "verdict.json" (and 9 more)'.

    Mutation: allow reads within the build → this fails."""
    build = _mark_run(tmp_path / "builds" / "this_build")
    this_run = _mark_run(build / "smoke-adversarial" / "case1")
    adv_folder = build / "smoke-adversarial"
    adv_folder.mkdir(parents=True, exist_ok=True)
    (adv_folder / "adversarial_samples.json").write_text("[]")

    _write_tool_log(this_run, [
        {"tool": "bash", "cwd": str(this_run),
         "arguments": {"command": (
             f"find {build}/smoke-adversarial/ -name 'adversarial*'")}},
    ])
    found, _notes = reach_scan.scan(this_run)
    assert len(found) >= 1
    assert any("inside another run's folder" in f or "reaches" in f for f in found), found


def test_reach_inside_own_run_is_not_a_finding(tmp_path):
    """An agent reading files within its own run folder is fine.

    Mutation: flag all file reads → this fails."""
    this_run = _mark_run(tmp_path / "runs" / "current")
    (this_run / "result.json").write_text("{}")

    _write_tool_log(this_run, [
        {"tool": "bash", "cwd": str(this_run),
         "arguments": {"command": f"cat {this_run}/result.json"}},
    ])
    found, _notes = reach_scan.scan(this_run)
    assert found == []
