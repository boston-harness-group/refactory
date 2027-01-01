"""Helpers and fixtures the team-design tests share (``test_team_design*.py``,
akashgit/refactory#14).

A design run's folder on a worktree of a fixture repository -- a calculator whose two
tests fail -- with its brief and test command (``python3 -m unittest``), a scripted model
whose build sessions edit their clone as a builder's shell would, and what a single
builder's emit would write for a change. Nothing here is collected.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable

import pytest

from refactory_dsh import clones, seal, worktree
from refactory_dsh.strategy_trace import current_call_key
from refactory_dsh.workspace import derive_emission
from shield_support import need

COMMAND = "python3 -m unittest"
SEED_CALC = "def add(a, b):\n    return 0\n\n\ndef mul(a, b):\n    return 0\n"
TESTS = ("import unittest\n\nfrom calc import add, mul\n\n\nclass Calc(unittest.TestCase):\n"
         "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\n"
         "    def test_mul(self):\n        self.assertEqual(mul(2, 3), 6)\n")
FIXED = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"
HALF = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return 0\n"
#: An approved new test (``team/tests/test_sub.py``): ``calc.sub``, which no seed has.
SUB_TEST = ("import unittest\n\nfrom calc import sub\n\n\nclass Sub(unittest.TestCase):\n"
            "    def test_sub(self):\n        self.assertEqual(sub(5, 3), 2)\n")
SUB = "\n\ndef sub(a, b):\n    return a - b\n"
RUBRIC = "PRIVATE-RUBRIC: prefer the candidate that marks its code tidy."
REASON = "JUDGE-REASON: B is tidier."
TIDY = "# tidy"
REPLIES = {
    "research": lambda task: {"notes": [{"title": f"Note of task {task}",
                                         "body": "The tests call add and mul."}]},
    "strategize": lambda task: {"title": f"Strategy of task {task}",
                                "approach": "Write add and mul.", "rationale": "Tests pass.",
                                "differs_from": "No strategy yet."},
    "review": lambda task: {"diagnosis": f"Diagnosis of task {task}.", "keep": "The names.",
                            "next_steps": ["Mark it tidy."]},
}


#: The variables a model route takes its credentials from. ``no_real_model`` only deletes
#: them; their values are never read.
CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_VERTEX_PROJECT_ID", "CLAUDE_CODE_USE_VERTEX",
               "CLOUD_ML_REGION", "GOOGLE_APPLICATION_CREDENTIALS")


@pytest.fixture(autouse=True)
def no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("refactory_dsh.strategy_trace._sleep", lambda _s: None)


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory):
    """No team test can reach a real model: the route's credentials are gone from the
    environment (which every child process inherits), so a real client fails instead of
    spending, and the model's scratch is a folder of the test's own, where by the end no
    worker's receipt may show a provider answering (a route it reached, or tokens it
    measured). A scripted DSH (``DSH_CLI``) leaves receipts with neither."""
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    scratch = tmp_path_factory.mktemp("model-scratch")
    monkeypatch.setenv("REFACTORY_MODEL_SCRATCH", str(scratch))
    yield
    found = answered(scratch / "refactory-model")
    assert found == [], f"a real model answered these workers: {found}"


def answered(folder: Path) -> list[str]:
    """The worker receipts under ``folder`` that show a provider answering: a route it
    reached, or tokens it measured. A scripted DSH leaves receipts with neither."""
    found = []
    for path in sorted(Path(folder).rglob("worker-*.json")):
        receipt = json.loads(path.read_text())
        if receipt.get("actual_route") or (receipt.get("usage") or {}).get("tokens"):
            found.append(path.name)
    return found


@pytest.fixture
def sealed() -> None:
    ok, why = seal.available()
    need(ok, f"no seal here: {why}")


def git(repo: Path, *args: str) -> str:
    return worktree.git(repo, *args, env={**worktree.os.environ, **worktree.COMMITTER})


@pytest.fixture
def run(tmp_path: Path) -> Path:
    """A design run's folder on a worktree of a target whose tests fail, with its brief
    (``brief.json``, as design's prepare writes it)."""
    return make_run(tmp_path)


def make_run(tmp_path: Path, *, calc: str = SEED_CALC,
             files: dict[str, str] | None = None) -> Path:
    """``run``'s folder, its target's ``calc.py`` holding ``calc`` (``FIXED``: a seed
    that passes its tests), and ``files`` (each path to its text) beside it."""
    target = tmp_path / "target"
    target.mkdir()
    git(target, "init", "-q", "-b", "main")
    (target / "calc.py").write_text(calc)
    (target / "test_calc.py").write_text(TESTS)
    (target / "notes.txt").write_text("scratch notes\n")
    for name, text in (files or {}).items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_text(text)
    git(target, "add", ".")
    git(target, "commit", "-q", "-m", "a calculator")
    folder = tmp_path / "run"
    folder.mkdir()
    worktree.create(target, "HEAD", "team0001", folder)
    (folder / "brief.json").write_text(json.dumps(
        {"name": "calc", "brief": "Make add and mul in calc.py add and multiply.",
         "check": COMMAND}))
    return folder


def make_scratch_run(tmp_path: Path) -> Path:
    """A design run's folder on a worktree of a target that holds only a README: a project
    built from scratch, with the brief to write the calculator and the test command."""
    target = tmp_path / "target"
    target.mkdir()
    git(target, "init", "-q", "-b", "main")
    (target / "README.md").write_text("# calc\n\nA calculator, to be written.\n")
    git(target, "add", ".")
    git(target, "commit", "-q", "-m", "a README")
    folder = tmp_path / "run"
    folder.mkdir()
    worktree.create(target, "HEAD", "team0001", folder)
    (folder / "brief.json").write_text(json.dumps(
        {"name": "calc", "brief": "Write calc.py with add and mul that add and multiply.",
         "check": COMMAND}))
    return folder


class Scripted:
    """A scripted model: each stage answers ``REPLIES`` for its task; a build session
    edits its clone with ``write(task, clone)`` and replies with a rationale; a judge call
    prefers the candidate whose change says ``TIDY``. Each call is recorded (its key,
    system, prompt and session); ``before(key, calls)`` runs first and may raise."""

    def __init__(self, write: Callable[[int, Path], None],
                 before: Callable[[tuple, int], None] | None = None) -> None:
        self.write = write
        self.before = before
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        key = current_call_key()
        with self._lock:
            self.calls.append({"key": key, "system": system, "prompt": prompt,
                               "session": session})
            count = len(self.calls)
        if self.before is not None:
            self.before(key, count)
        if key[0] == "judge_val":
            first, second = prompt.split("## Candidate B")
            winner = "A" if TIDY in first else "B" if TIDY in second else "tie"
            return json.dumps({"winner": winner, "reason": REASON})
        if key[0] == "build":
            self.write(key[1], Path(session["cwd"]))
            return f"why build of task {key[1]}"
        return json.dumps(REPLIES[key[0]](key[1]))

    def prompts(self, stage: str) -> list[str]:
        return [call["prompt"] for call in self.calls if call["key"][0] == stage]


def fix_all(task: int, clone: Path) -> None:
    """Every build fixes what is broken, and says which task it was (so no two builds make
    the same files)."""
    (clone / "calc.py").write_text(f"{FIXED}\n\n# built by task {task}\n")


def single_agent_emission(run: Path, files: dict[str, str | None]) -> str:
    """What a single builder's emit would write for the same change: its clone
    (``clones.clone_shared`` at the run's attempt), the files changed there, and
    ``derive_emission`` against the attempt, as ``workspace.collect`` takes it."""
    found = worktree.recorded(run)
    clone = run.parent / "single-agent-clone"
    clones.clone_shared(Path(found.target), clone, found.head)
    for name, text in files.items():
        if text is None:
            (clone / name).unlink()
        else:
            (clone / name).parent.mkdir(parents=True, exist_ok=True)
            (clone / name).write_text(text)
    emission, refused, _ = derive_emission(clone, found.head)
    assert refused == []
    return emission
