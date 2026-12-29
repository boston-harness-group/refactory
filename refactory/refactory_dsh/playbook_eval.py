"""Measure whether the playbook helps: replay merged PRs under four conditions.

Each case is a merged PR whose own new or changed tests fail at its parent (with the
PR's test files applied) and pass at the PR: those tests are the oracle. Every trial
starts from the parent's files alone (`git archive`, in a fresh repository of one
commit, so no history or ref in the agent's checkout holds the PR it replays), strips
every agent guide the parent had, overlays one condition from the playbook being
measured, asks an agent to do the task (the PR's own message), then restores every test
file the PR changed (fixtures and ``conftest.py`` too) and runs its tests. A trial that
raises (a provider error, a failed restore) is recorded with its error and left out of
the resolve rate; the other trials go on.

Conditions: ``none`` (no guide at all), ``l0`` (the root guide), ``l0-l2`` (plus the area
guides, their rule copies and the skills), ``all`` (plus the lessons, and the query's
answer in the prompt). In ``all`` the query gets only the paths the task text names,
never the files the PR changed, and a lesson is left out unless its evidence resolves
offline at the parent (a link-only lesson cannot be dated, so it is left out too) and its
anchors resolve there, so no lesson brings the answer from the future.

The guides (L0 to L2) are today's, not the parent's: a guide changed after the parent
can state the replayed PR's own rule. Each case records those files
(``guides_after_parent``) and the summary counts the cases, so a reader can keep only
the clean ones; replaying PRs merged after the guides' last change avoids it.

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
import tarfile
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from refactory_dsh import detached_worktree
from refactory_dsh.changed_functions import changed_functions, git_stdout, is_test_path
from refactory_dsh.git_hooks import NO_HOOKS
from refactory_dsh.playbook_anchors import resolve
from refactory_dsh.playbook_items import (
    BANK_DIR, CONDITIONS, PR_TITLE, SKILLS_DIR, evidence_kind, l1_sources, load_bank,
)
from refactory_dsh.playbook_propose import NotAMergedPR, pr_number
from refactory_dsh.playbook_query import format_result, query
from refactory_dsh.playbook_render import RULES_DIR
from refactory_dsh.playbook_verify import evidence_resolves, is_ancestor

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
    #: Why the trial could not finish (``Type: message``); None when it did.
    error: str | None = None


def named_paths(root: Path, text: str, rev: str) -> tuple[str, ...]:
    """The repository files at *rev* that *text* names, by path or by file name."""
    files = (git_stdout(Path(root), "ls-tree", "-r", "--name-only", rev) or "").splitlines()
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


def _test_paths(root: Path, parent: str, sha: str) -> tuple[str, ...]:
    """Every test file the PR changed, added or removed (fixtures, ``conftest.py``, helpers)."""
    listed = git_stdout(Path(root), "diff", "--name-only", "--no-renames", parent, sha) or ""
    return tuple(sorted(path for path in (line.strip() for line in listed.splitlines())
                        if path and (path.startswith(TESTS_DIR) or is_test_path(path))))


def _apply_files(root: Path, sha: str, files: tuple[str, ...] | list[str], checkout: Path) -> None:
    """Make each of *files* in *checkout* what it is at *sha*: written, or removed when absent."""
    for rel in files:
        target = Path(checkout) / rel
        shown = subprocess.run(["git", "-C", str(root), "show", f"{sha}:{rel}"],
                               capture_output=True, timeout=60)
        if shown.returncode == 0:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(shown.stdout)
        else:
            target.unlink(missing_ok=True)


@contextmanager
def _isolated(root: Path, commit: str) -> Iterator[Path]:
    """*commit*'s files in a new folder with an empty repository, removed after the block."""
    parent = Path(tempfile.mkdtemp(prefix="refactory-playbook-trial-"))
    checkout = parent / "checkout"
    checkout.mkdir()
    try:
        archive = subprocess.Popen(["git", "-C", str(root), "archive", "--format=tar", commit],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            with tarfile.open(fileobj=archive.stdout, mode="r|") as tar:
                tar.extractall(checkout, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        finally:
            archive.stdout.close()
            if archive.wait(timeout=300) != 0:
                raise RuntimeError(f"git archive {commit[:12]} failed")
        _git_here(checkout, "init", "-q")
        yield checkout
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def _git_here(checkout: Path, *args: str) -> None:
    from refactory_dsh.worktree import COMMITTER

    subprocess.run(["git", *NO_HOOKS, "-c", "commit.gpgsign=false", "-C", str(checkout), *args],
                   check=True, capture_output=True, timeout=300, env={**os.environ, **COMMITTER})


def _commit_start(checkout: Path) -> None:
    """Commit the prepared files, so the agent's ``git diff`` shows only its own change."""
    _git_here(checkout, "add", "-A")
    _git_here(checkout, "commit", "-q", "--no-verify", "--allow-empty", "-m", "The task's starting point")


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
        full = (git_stdout(root, "rev-parse", "--verify", f"{sha}^{{commit}}") or "").strip()
        parent = (git_stdout(root, "rev-parse", "--verify", f"{full}^") or "").strip()
        if not parent:
            continue
        diff = git_stdout(root, "diff", parent, full) or ""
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
        test_files = _test_paths(root, parent, full)
        task = (git_stdout(root, "log", "-1", "--format=%B", full) or "").strip()
        with detached_worktree.detached(root, parent) as before:
            _apply_files(root, full, test_files, before)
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
        dated = [entry for entry in lesson.evidence if evidence_kind(entry) != "url"]
        if not dated or not all(evidence_resolves(checkout, entry, rev=parent) for entry in dated):
            continue
        if not all(resolve(checkout, anchor, rev=parent) is not None for anchor in lesson.anchors):
            continue
        usable.append(lesson)
    return usable


def prepare(checkout: Path, condition: str, playbook_root: Path, case: ReplayCase, *,
            history: Path | None = None) -> str:
    """Make *checkout* hold exactly *condition*'s layers; the extra prompt text (``all``).

    *history* is a repository holding the parent (default: *checkout* itself), where a
    lesson's evidence and anchors are dated.
    """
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
    usable = _usable_at_parent(Path(history or checkout), lessons, case.parent)
    for lesson in usable:
        target = checkout / BANK_DIR / f"{lesson.id}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(lesson.to_json(), encoding="utf-8")
    answer = query(checkout, list(case.task_paths), phase="implement", lessons=usable)
    return ("Before you start, the playbook's answer for the files the task names "
            f"({', '.join(case.task_paths) or 'none named'}):\n" + format_result(answer))


def guide_files(playbook_root: Path) -> list[str]:
    """The L0 to L2 files the ``l0`` and ``l0-l2`` conditions overlay."""
    root = Path(playbook_root)
    files = [name for name in _AGENT_FILES if (root / name).is_file()]
    for source in l1_sources(root):
        folder = source.rsplit("/", 1)[0]
        files += [f"{folder}/{name}" for name in _AGENT_FILES if (root / folder / name).is_file()]
    for folder in (RULES_DIR, SKILLS_DIR):
        files += sorted(path.relative_to(root).as_posix() for path in (root / folder).rglob("*")
                        if path.is_file()) if (root / folder).is_dir() else []
    return files


def guides_after_parent(playbook_root: Path, case: ReplayCase) -> list[str]:
    """The overlaid guide files last changed after *case*'s parent (or not committed)."""
    root = Path(playbook_root)
    late = []
    for rel in guide_files(root):
        last = (git_stdout(root, "log", "-1", "--format=%H", "HEAD", "--", rel) or "").strip()
        changed = git_stdout(root, "status", "--porcelain", "--", rel)
        if not last or (changed or "").strip() or not is_ancestor(root, last, case.parent):
            late.append(rel)
    return late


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
        # A trial that raised did not measure anything: left out of the rate, as an
        # unmeasured usage value is left out of its mean.
        finished = [trial for trial in rows if trial.error is None]
        summary[condition] = {
            "n": len(rows),
            "errors": len(rows) - len(finished),
            "resolve_rate": (sum(trial.resolved for trial in finished) / len(finished)) if finished else None,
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
                receipt: dict[str, Any] = {}
                resolved, error = False, None
                try:
                    with _isolated(root, case.parent) as checkout:
                        extra = prepare(checkout, condition, source, case, history=root)
                        _commit_start(checkout)
                        receipt = agent_fn(prompt_for(case, extra), checkout) or {}
                        _apply_files(root, case.sha, case.test_files, checkout)
                        resolved = bool(run_tests(checkout, list(case.test_ids)))
                except Exception as exc:  # one trial's failure is that trial's result
                    error = f"{type(exc).__name__}: {exc}"
                turns, tokens, wall = measures(receipt)
                runtime = receipt.get("runtime") if isinstance(receipt.get("runtime"), dict) else {}
                trials.append(Trial(sha=case.sha, condition=condition, seed=seed, resolved=resolved,
                                    turns=turns, tokens=tokens, wall_s=wall,
                                    backend=str(runtime.get("backend") or backend), error=error))
    return {"backend": backend, "conditions": list(conditions), "seeds": seeds,
            "cases": [{**asdict(case), "guides_after_parent": guides_after_parent(source, case)}
                      for case in cases],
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
             f"{len(report['cases'])} case(s), {report['seeds']} seed(s); "
             f"{sum(1 for case in report['cases'] if case.get('guides_after_parent'))} case(s) "
             "replayed with guides newer than their parent (see guides_after_parent)",
             "condition | n | resolve rate | turns | tokens | wall s"]
    errors = sum(row.get("errors", 0) for row in report["summary"].values())
    if errors:
        lines.insert(2, f"{errors} trial(s) raised and are left out of the resolve rate "
                        "(see trials[].error)")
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
    listed = git_stdout(Path(root), "log", "--first-parent", "--format=%H %s", "-n",
                        str(max(last * 5, 50)), "HEAD") or ""
    shas = [line.split(" ", 1)[0] for line in listed.splitlines()
            if PR_TITLE.search(line)]
    return shas[:last]
