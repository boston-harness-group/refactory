"""Measure whether the playbook helps: replay merged PRs under four conditions.

Each case is a merged PR whose own new or changed tests fail at its parent (with the
PR's test files applied) and pass at the PR: those tests are the oracle. Every trial
starts a fresh detached worktree at the parent, strips every agent guide the parent
had, overlays one condition from the playbook being measured, asks an agent to do the
task (the PR's own message), then restores the PR's test files and runs its tests.

Conditions: ``none`` (no guide at all), ``l0`` (the root guide), ``l0-l2`` (plus the area
guides, their rule copies and the skills), ``all`` (plus the lessons, and the query's
answer in the prompt). In ``all`` the query gets only the paths the task text names,
never the files the PR changed, and a lesson is left out unless its evidence and anchors
resolve at the parent, so no condition learns the answer from the future.

This is not `replay_harness`: that scores a verifier's findings against a recorded log
and has no test oracle, conditions, seeds, turns, tokens or time. Only its pattern of a
throwaway worktree per commit is shared, through `detached_worktree`.

Turns, tokens and wall time come from the worker receipt; usage is measured only on the
dsh backend (`workers.capabilities`), and a missing value is reported ``unavailable`` and
left out of the means, never counted as 0.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from refactory_dsh import detached_worktree
from refactory_dsh.changed_functions import changed_functions
from refactory_dsh.playbook_anchors import resolve
from refactory_dsh.playbook_items import (
    BANK_DIR, CONDITIONS, SKILLS_DIR, evidence_kind, l1_sources, load_bank,
)
from refactory_dsh.playbook_propose import NotAMergedPR, pr_number
from refactory_dsh.playbook_query import format_result, query
from refactory_dsh.playbook_render import RULES_DIR
from refactory_dsh.playbook_verify import evidence_resolves

TESTS_DIR = "refactory/tests/"
DEFAULT_PREFIX = "uv run --frozen python -m pytest -q -p no:cacheprovider"
_AGENT_FILES = ("AGENTS.md", "CLAUDE.md")
_AGENT_DIRS = (".claude", ".agents")
_PATHLIKE = re.compile(r"(?<![\w/.-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.[A-Za-z0-9]+|"
                       r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)")

AgentFn = Callable[[str, Path], dict[str, Any]]
TestRunner = Callable[[Path, list[str]], bool]


class EvalRefused(ValueError):
    """The evaluation cannot run as asked (no model, or a personal guide in the model home)."""


@dataclass(frozen=True)
class ReplayCase:
    sha: str
    parent: str
    pr: int
    task: str
    test_ids: tuple[str, ...]
    test_files: tuple[str, ...]
    task_paths: tuple[str, ...]


@dataclass(frozen=True)
class Trial:
    sha: str
    condition: str
    seed: int
    resolved: bool
    turns: int | None
    tokens: int | None
    wall_s: float | None
    backend: str


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=120)


def named_paths(root: Path, text: str, rev: str) -> tuple[str, ...]:
    """The repository files at *rev* that *text* names, by path or by file name."""
    listed = _git(root, "ls-tree", "-r", "--name-only", rev)
    files = listed.stdout.splitlines() if listed.returncode == 0 else []
    known = set(files)
    found: set[str] = set()
    for token in _PATHLIKE.findall(text):
        token = token.strip(".").removeprefix("./")
        if not token:
            continue
        if token in known:
            found.add(token)
        elif "/" not in token:
            found.update(path for path in files if path.rsplit("/", 1)[-1] == token)
        else:
            found.update(path for path in files if path.startswith(token.rstrip("/") + "/"))
    return tuple(sorted(found))


def _test_id(function: str) -> str:
    path, qualname = function.split("::", 1)
    return f"{path}::{qualname.replace('.', '::')}"


def select_cases(root: Path, shas: list[str], *, run_tests: TestRunner) -> list[ReplayCase]:
    """The merged PRs among *shas* whose own tests fail at the parent and pass at the PR."""
    root = Path(root)
    cases = []
    for sha in shas:
        try:
            number = pr_number(root, sha)
        except NotAMergedPR:
            continue
        full = _git(root, "rev-parse", "--verify", f"{sha}^{{commit}}").stdout.strip()
        parent = _git(root, "rev-parse", "--verify", f"{full}^").stdout.strip()
        if not parent:
            continue
        diff = _git(root, "diff", parent, full).stdout
        with detached_worktree.detached(root, full) as head:
            entries = changed_functions(diff, head, parent) if diff.strip() else []
            tests = sorted({entry["function"] for entry in entries
                            if entry.get("test") and entry["file"].startswith(TESTS_DIR)
                            and "::" in entry["function"]
                            and entry["function"].rsplit("::", 1)[1].split(".")[-1].startswith("test")
                            and resolve(head, entry["function"]) is not None})
        if not tests:
            continue
        test_ids = tuple(_test_id(function) for function in tests)
        test_files = tuple(sorted({function.split("::", 1)[0] for function in tests}))
        task = _git(root, "log", "-1", "--format=%B", full).stdout.strip()
        with detached_worktree.detached(root, parent) as before:
            _git(before, "checkout", full, "--", *test_files)
            if run_tests(before, list(test_ids)):
                continue
        with detached_worktree.detached(root, full) as after:
            if not run_tests(after, list(test_ids)):
                continue
        cases.append(ReplayCase(sha=full, parent=parent, pr=number, task=task, test_ids=test_ids,
                                test_files=test_files, task_paths=named_paths(root, task, parent)))
    return cases


def _strip(checkout: Path) -> None:
    for folder, dirs, files in os.walk(checkout, topdown=True):
        if ".git" in dirs:
            dirs.remove(".git")
        for name in list(dirs):
            if name in _AGENT_DIRS:
                shutil.rmtree(Path(folder) / name)
                dirs.remove(name)
        for name in files:
            if name in _AGENT_FILES:
                (Path(folder) / name).unlink()
    shutil.rmtree(checkout / "playbook", ignore_errors=True)


def _copy(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    elif source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _usable_at_parent(checkout: Path, lessons: list, parent: str) -> list:
    usable = []
    for lesson in lessons:
        if lesson.status != "active":
            continue
        if not all(evidence_resolves(checkout, entry, rev=parent)
                   for entry in lesson.evidence if evidence_kind(entry) != "url"):
            continue
        if not all(resolve(checkout, anchor, rev=parent) is not None for anchor in lesson.anchors):
            continue
        usable.append(lesson)
    return usable


def prepare(checkout: Path, condition: str, playbook_root: Path, case: ReplayCase) -> str:
    """Make *checkout* hold exactly *condition*'s layers; the extra prompt text (``all``)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; known: {', '.join(CONDITIONS)}")
    checkout, playbook_root = Path(checkout), Path(playbook_root)
    _strip(checkout)
    if condition == "none":
        return ""
    for name in _AGENT_FILES:
        _copy(playbook_root / name, checkout / name)
    if condition == "l0":
        return ""
    for source in l1_sources(playbook_root):
        folder = source.rsplit("/", 1)[0]
        if (checkout / folder).is_dir():
            for name in _AGENT_FILES:
                _copy(playbook_root / folder / name, checkout / folder / name)
    _copy(playbook_root / RULES_DIR, checkout / RULES_DIR)
    _copy(playbook_root / SKILLS_DIR, checkout / SKILLS_DIR)
    if condition == "l0-l2":
        return ""
    lessons, _problems = load_bank(playbook_root)
    usable = _usable_at_parent(checkout, lessons, case.parent)
    for lesson in usable:
        target = checkout / BANK_DIR / f"{lesson.id}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(lesson.to_json(), encoding="utf-8")
    answer = query(checkout, list(case.task_paths), phase="implement", lessons=usable)
    return ("Before you start, the playbook's answer for the files the task names "
            f"({', '.join(case.task_paths) or 'none named'}):\n" + format_result(answer))


def prompt_for(case: ReplayCase, extra: str) -> str:
    text = ("You are working in a checkout of this repository. Make the change the task below "
            "describes, in this checkout, and stop when it is done.\n\nTask:\n" + case.task + "\n")
    return text + ("\n" + extra if extra else "")


def _seconds(receipt: dict[str, Any]) -> float | None:
    try:
        started = datetime.fromisoformat(str(receipt["started"]))
        finished = datetime.fromisoformat(str(receipt["finished"]))
    except (KeyError, TypeError, ValueError):
        return None
    return max(0.0, (finished - started).total_seconds())


def measures(receipt: dict[str, Any]) -> tuple[int | None, int | None, float | None]:
    """``(turns, tokens, wall_s)`` from a worker receipt; None where it was not measured."""
    usage = receipt.get("usage") if isinstance(receipt.get("usage"), dict) else {}
    calls = usage.get("calls")
    turns = calls if isinstance(calls, int) and not isinstance(calls, bool) else None
    tokens = usage.get("tokens") if usage.get("status") == "measured" else None
    tokens = tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else None
    return turns, tokens, _seconds(receipt)


def _stats(values: list[float | int | None]) -> dict[str, Any]:
    known = [value for value in values if value is not None]
    if not known:
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {"n": len(known), "mean": statistics.fmean(known), "min": min(known), "max": max(known)}


def summarize(trials: list[Trial], conditions: tuple[str, ...]) -> dict[str, Any]:
    summary = {}
    for condition in conditions:
        rows = [trial for trial in trials if trial.condition == condition]
        summary[condition] = {
            "n": len(rows),
            "resolve_rate": (sum(trial.resolved for trial in rows) / len(rows)) if rows else None,
            "turns": _stats([trial.turns for trial in rows]),
            "tokens": _stats([trial.tokens for trial in rows]),
            "wall_s": _stats([trial.wall_s for trial in rows]),
        }
    return summary


def run_eval(root: Path, cases: list[ReplayCase], *, conditions: tuple[str, ...] = CONDITIONS,
             seeds: int = 3, agent_fn: AgentFn, run_tests: TestRunner, backend: str,
             playbook_root: Path | None = None) -> dict[str, Any]:
    """Every case under every condition, *seeds* times; the trials and a per-condition summary."""
    root = Path(root)
    source = Path(playbook_root or root)
    trials: list[Trial] = []
    for case in cases:
        for condition in conditions:
            for seed in range(seeds):
                with detached_worktree.detached(root, case.parent) as checkout:
                    extra = prepare(checkout, condition, source, case)
                    receipt = agent_fn(prompt_for(case, extra), checkout) or {}
                    _git(checkout, "checkout", case.sha, "--", *case.test_files)
                    resolved = bool(run_tests(checkout, list(case.test_ids)))
                turns, tokens, wall = measures(receipt)
                trials.append(Trial(sha=case.sha, condition=condition, seed=seed, resolved=resolved,
                                    turns=turns, tokens=tokens, wall_s=wall, backend=backend))
    return {"backend": backend, "conditions": list(conditions), "seeds": seeds,
            "cases": [asdict(case) for case in cases],
            "trials": [asdict(trial) for trial in trials],
            "summary": summarize(trials, tuple(conditions))}


def _cell(stats: dict[str, Any], digits: int = 1) -> str:
    if not stats["n"]:
        return "unavailable"
    return (f"{stats['mean']:.{digits}f} [{stats['min']:.{digits}f}-{stats['max']:.{digits}f}] "
            f"n={stats['n']}")


def format_summary(report: dict[str, Any]) -> str:
    lines = [f"backend: {report['backend']} (turns and tokens are measured only on dsh; "
             "unavailable values are left out of the means)",
             f"{len(report['cases'])} case(s), {report['seeds']} seed(s)",
             "condition | n | resolve rate | turns | tokens | wall s"]
    for condition, row in report["summary"].items():
        rate = "unavailable" if row["resolve_rate"] is None else f"{row['resolve_rate']:.2f}"
        lines.append(f"{condition} | {row['n']} | {rate} | {_cell(row['turns'], 0)} | "
                     f"{_cell(row['tokens'], 0)} | {_cell(row['wall_s'])}")
    return "\n".join(lines) + "\n"


def model_agent(model: str, provider: str = "", *, home: str | Path | None = None) -> AgentFn:
    """An agent function backed by DSH. Refuses before any call when *model* is empty or the
    model home holds an ``AGENTS.md`` (a personal guide would join every condition)."""
    if not (model or "").strip():
        raise EvalRefused("eval needs a model: give --model")
    from refactory_dsh.dsh_profile import model_home

    guide = model_home(home) / "AGENTS.md"
    if guide.exists():
        raise EvalRefused(f"{guide} exists: a personal guide in the model home would be loaded in "
                          "every condition; move it aside for the evaluation")

    def run(prompt: str, cwd: Path) -> dict[str, Any]:
        from refactory_dsh.model import DshModelClient

        trial = Path(tempfile.mkdtemp(prefix="refactory-playbook-trial-"))
        try:
            DshModelClient(model=model, provider=provider, dsh_home=home).complete(
                prompt, workdir=trial, cwd=Path(cwd), confine=True)
            receipts = sorted((trial / ".refactory" / "workers").glob("*.json"),
                              key=lambda path: path.stat().st_mtime)
            return json.loads(receipts[-1].read_text()) if receipts else {}
        finally:
            shutil.rmtree(trial, ignore_errors=True)

    return run


def pytest_runner(prefix: str = DEFAULT_PREFIX, *, timeout_s: int = 1800) -> TestRunner:
    """Run the given test ids in a checkout; True when they all pass."""
    def run(checkout: Path, test_ids: list[str]) -> bool:
        try:
            result = subprocess.run([*shlex.split(prefix), *test_ids], cwd=str(checkout),
                                    capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0

    return run


def recent_prs(root: Path, last: int) -> list[str]:
    """The newest *last* first-parent commits titled ``(#N)``."""
    listed = _git(root, "log", "--first-parent", "--format=%H %s", "-n", str(max(last * 5, 50)), "HEAD")
    shas = [line.split(" ", 1)[0] for line in listed.stdout.splitlines()
            if re.search(r"\(#\d+\)\s*$", line)]
    return shas[:last]
