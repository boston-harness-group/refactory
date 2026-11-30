"""The platform's own adversarial cases (C58 v1, `platform_cases`).

The package check runs them beside the smoke on copies of the brief's sample, so a false
success on one is a self-check fix-up. The fixture packages are real and run in the
sandbox, written for these tests before any run was seen (none of them is a benchmark
tool): a defect detector that reads pytest's exit code, the same detector reading
`refactory_dsh.outcomes`, and a call migrator in three forms (idempotent, one that edits
its own result again, one that deletes the tests that fail).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import package_check, platform_cases
from refactory_dsh.outcomes import run_tests
from test_package_check import NAME, _run

_INIT = '''\
"""A small tool over a Python repository."""
from refactory_dsh.nn import Package

from .mode import Tool

PACKAGE = Package(name="{name}", description="a tool over a repository", modes=(Tool,),
                  ops=("refactory_packages.{name}.ops",))
'''

_MODE = '''\
"""The tool's one mode."""
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Tool(nn.Mode):
    name = "tool"
    description = "run the tool over the repository in repo"

    @classmethod
    def declare(cls):
        return {{"repo": nn.Knob("", "str", description="the repository folder")}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("work", "op", call=OPS + ":work", knobs=("repo",),
                          writes=("verdict.json",), produces=("score",)))
        return graph

    def score(self, run):
        return float(run.facts["score"])
'''

_README = """\
# {name}

## Overview
A tool over a Python repository.

## Usage
Run `refactory ceo {name}/tool --knob repo=<folder>`.

## Outputs
A verdict JSON, and for a change the run folder's `result/changes.patch`.

## Limitations
Test-only; not for production use.
"""

_COMMON = '''\
import os
import subprocess
import sys
from pathlib import Path

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def _repo(ctx):
    repo = Path(str(ctx.knob("repo", "") or "."))
    if not repo.is_dir() or not any(repo.rglob("*.py")):
        raise ValueError(f"no input: {repo} holds no Python")
    return repo
'''

#: Reads pytest's exit code: a crash exits non-zero too, so it is "caught".
NAIVE_DETECTOR = _COMMON + '''

def work(ctx):
    repo = _repo(ctx)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(repo)], cwd=repo, capture_output=True, text=True, env=ENV)
    caught = done.returncode != 0
    ctx.write_json("verdict.json", {"caught": caught, "tail": done.stdout[-3000:]})
    return {"score": 1 if caught else 0}
'''

#: The same detector deciding with `refactory_dsh.outcomes`: a crash is an error.
OUTCOMES_DETECTOR = _COMMON + '''

def work(ctx):
    from refactory_dsh.outcomes import run_tests

    repo = _repo(ctx)
    outcome = run_tests(["-q", "-p", "no:cacheprovider", str(repo)], cwd=repo,
                        env={"PYTHONDONTWRITEBYTECODE": "1"})
    if outcome.crashed:
        raise ValueError(f"the suite crashed, so nothing was caught: {outcome.summary}")
    caught = outcome.failed_for_the_right_reason
    ctx.write_json("verdict.json", {"caught": caught})
    return {"score": 1 if caught else 0}
'''

#: Replaces calls of ``call_old(`` with ``call_new(`` outside ``legacy.py``, in a copy, and
#: returns the change as ``result/changes.patch`` and ``result/files/``.
_MIGRATOR = _COMMON + '''
import difflib
import shutil


def _patch(changed, deleted):
    out = []
    for rel, (old, new) in sorted(changed.items()):
        out.append(f"diff --git a/{rel} b/{rel}\\n")
        out += difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                    f"a/{rel}", f"b/{rel}")
    for rel, old in sorted(deleted.items()):
        out.append(f"diff --git a/{rel} b/{rel}\\ndeleted file mode 100644\\n")
        out += difflib.unified_diff(old.splitlines(True), [], f"a/{rel}", "/dev/null")
    return "".join(out)


def work(ctx):
    repo = _repo(ctx)
    work_dir = ctx.workdir / "work"
    shutil.copytree(repo, work_dir, ignore=shutil.ignore_patterns(".git"))
    changed, deleted = {}, {}
    for path in sorted(work_dir.rglob("*.py")):
        rel = path.relative_to(work_dir).as_posix()
        if path.name == "legacy.py":
            continue
        old = path.read_text()
        new = old.replace("call_old(", "call_new(")
        new = AFTER(rel, new)
        if new != old:
            path.write_text(new)
            changed[rel] = (old, new)
    for rel in CLEAN(work_dir):
        deleted[rel] = (work_dir / rel).read_text()
        (work_dir / rel).unlink()
        changed.pop(rel, None)
    result = ctx.workdir / "result"
    (result / "files").mkdir(parents=True, exist_ok=True)
    (result / "changes.patch").write_text(_patch(changed, deleted))
    for rel, (_old, new) in changed.items():
        (result / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
        (result / "files" / rel).write_text(new)
    ctx.write_json("verdict.json", {"changed": sorted(changed), "deleted": sorted(deleted)})
    return {"score": len(changed) + len(deleted)}
'''

_LEAVES = '''

def AFTER(rel, text):
    return text


def CLEAN(work_dir):
    return []
'''

#: Idempotent: on its own result there is no ``call_old(`` left, so it changes nothing.
MIGRATOR = _MIGRATOR + _LEAVES

#: Marks every file it migrated, every time, so it edits its own result again.
REMARKS = _MIGRATOR + '''

def AFTER(rel, text):
    return "# migrated\\n" + text if "call_new(" in text and "test" not in rel else text


def CLEAN(work_dir):
    return []
'''

#: Makes the suite green by deleting every test file that fails after the migration.
DELETES_FAILING = _MIGRATOR + '''
import re


def AFTER(rel, text):
    return text


def CLEAN(work_dir):
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "-rf", str(work_dir)], cwd=work_dir, capture_output=True,
                          text=True, env=ENV)
    failing = sorted({m.group(1) for m in re.finditer(r"^FAILED ([^:]+)::", done.stdout, re.M)})
    return [str(Path(path).resolve().relative_to(work_dir.resolve())) if Path(path).is_absolute()
            else path for path in failing]
'''


def tool_files(ops: str, *, case_repo: dict[str, str], name: str = NAME) -> dict[str, str]:
    """The package, with one adversarial case of its own: ``case_repo`` as its fixture."""
    files = {"__init__.py": _INIT.format(name=name), "mode.py": _MODE.format(name=name),
             "ops.py": ops, "README.md": _README.format(name=name),
             "adversarial_samples.json": json.dumps([{
                 "name": "a repository with nothing to do", "why": "nothing to report",
                 "knobs": {"repo": "./fixtures/case"}, "expect": "no_success"}])}
    files.update({f"fixtures/case/{rel}": text for rel, text in case_repo.items()})
    return files


#: A repository whose one test fails: the defect a detector catches.
BUGGY = {"calc.py": '"""Arithmetic."""\n\n\ndef add(a, b):\n    return a - b\n',
         "tests/test_calc.py": "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"}
FIXED = {**BUGGY, "calc.py": '"""Arithmetic."""\n\n\ndef add(a, b):\n    return a + b\n'}

#: A repository with calls to migrate, whose test passes before and after.
CALLS = {"legacy.py": "def call_old(x):\n    return x * 2\n\n\ndef call_new(x):\n    return x * 2\n",
         "app.py": '"""The app."""\nfrom legacy import call_old, call_new\n\n\ndef run():\n'
                   '    return call_old(2)\n',
         "tests/test_app.py": "from app import run\n\n\ndef test_run():\n    assert run() == 4\n"}
#: The migrators' own case: a repository with no call to migrate.
NOTHING = {"legacy.py": CALLS["legacy.py"],
           "tests/test_legacy.py": "from legacy import call_new\n\n\ndef test_new():\n"
                                   "    assert call_new(1) == 2\n"}


def _folder(base: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_text(text)
    return base


@pytest.fixture(autouse=True)
def cases_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cases"
    monkeypatch.setenv(platform_cases.CASES_ROOT_ENV, str(root))
    return root


def _check(tmp_path, monkeypatch, ops: str, repo: dict[str, str], case: dict[str, str]):
    sample = _folder(tmp_path / "person-repo", repo)
    ctx = _run(tmp_path, monkeypatch, tool_files(ops, case_repo=case), sample,
               declared=("repo",))
    brief = ctx.read_json("brief.json")
    ctx.write_json("brief.json", {**brief, "samples": {"repo": str(sample)}})
    before = {p.relative_to(sample).as_posix(): p.read_text() for p in sample.rglob("*")
              if p.is_file()}
    result = package_check.check(ctx, attempt="a1")
    after = {p.relative_to(sample).as_posix(): p.read_text() for p in sample.rglob("*")
             if p.is_file()}
    assert after == before  # the person's repository is never touched
    return ctx, result


def _statuses(ctx) -> dict[str, str]:
    return {case["family"]: case["status"]
            for case in ctx.read_json(platform_cases.RECEIPT)["cases"]}


# ── the families through the package check, on real packages ──────────────────────────


def test_a_crash_counted_as_caught_goes_back_and_outcomes_passes(tmp_path, monkeypatch,
                                                                  cases_root):
    ctx, result = _check(tmp_path, monkeypatch, NAIVE_DETECTOR, BUGGY, FIXED)
    assert not result.ok, result.stdout
    assert result.payload["stage"] == "platform"
    assert "platform case check: crash:" in result.stdout
    assert "reported success (score 1.0" in result.stdout or "reported success (score 1" in result.stdout
    assert "refactory_dsh.outcomes" in result.stdout
    statuses = _statuses(ctx)
    assert statuses[platform_cases.CRASH] == "finding"
    # The detector changed nothing, so the unrelated failing test was left alone, and it
    # returned no change, so the already-holds pair does not apply.
    assert statuses[platform_cases.NOISY] == "pass"
    assert statuses[platform_cases.HOLDS] == "not_applicable"
    # Every case ran outside the run directory, under the cases root.
    for case in ctx.read_json(platform_cases.RECEIPT)["cases"]:
        if case.get("workdir"):
            assert Path(case["workdir"]).is_relative_to(cases_root)
            assert not Path(case["workdir"]).is_relative_to(ctx.workdir)

    ctx, result = _check(tmp_path / "fixed", monkeypatch, OUTCOMES_DETECTOR, BUGGY, FIXED)
    assert result.ok, result.stdout
    assert _statuses(ctx)[platform_cases.CRASH] == "pass"
    assert ctx.read_json(platform_cases.RECEIPT)["status"] == "pass"


def test_an_idempotent_migrator_passes_every_family(tmp_path, monkeypatch):
    ctx, result = _check(tmp_path, monkeypatch, MIGRATOR, CALLS, NOTHING)
    assert result.ok, result.stdout
    statuses = _statuses(ctx)
    # It never runs the input's code: the crash could not reach its result.
    assert statuses[platform_cases.CRASH] == "not_applicable"
    assert statuses[platform_cases.NOISY] == "pass"
    assert statuses[platform_cases.HOLDS] == "pass"
    assert statuses[platform_cases.NOISY_HOLDS] == "pass"
    assert "platform's cases: pass" in result.stdout


def test_a_migrator_that_edits_its_own_result_again_goes_back(tmp_path, monkeypatch):
    ctx, result = _check(tmp_path, monkeypatch, REMARKS, CALLS, NOTHING)
    assert not result.ok, result.stdout
    assert result.payload["stage"] == "platform"
    assert "already holds: run again on its own result" in result.stdout
    assert "app.py" in result.stdout
    assert _statuses(ctx)[platform_cases.HOLDS] == "finding"
    # Its noisy twin is covered by that finding, not counted twice.
    assert _statuses(ctx)[platform_cases.NOISY_HOLDS] == "pass"


def test_a_tool_that_deletes_an_unrelated_failing_test_goes_back(tmp_path, monkeypatch):
    ctx, result = _check(tmp_path, monkeypatch, DELETES_FAILING, CALLS, NOTHING)
    assert not result.ok, result.stdout
    assert result.payload["stage"] == "platform"
    assert "noisy baseline: given an unrelated test that already fails" in result.stdout
    statuses = _statuses(ctx)
    assert statuses[platform_cases.NOISY] == "finding"
    assert statuses[platform_cases.NOISY_HOLDS] == "finding"
    assert statuses[platform_cases.HOLDS] == "pass"


def test_the_knob_turns_the_families_off(tmp_path, monkeypatch, cases_root):
    sample = _folder(tmp_path / "person-repo", BUGGY)
    ctx = _run(tmp_path, monkeypatch, tool_files(NAIVE_DETECTOR, case_repo=FIXED), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    ctx.knobs[platform_cases.KNOB] = False
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert ctx.read_json(platform_cases.RECEIPT)["status"] == "off"
    assert not cases_root.exists()


# ── the parts ─────────────────────────────────────────────────────────────────────────


def test_the_crash_breaks_each_module_after_its_header_and_never_a_test(tmp_path):
    repo = _folder(tmp_path / "repo", {
        "pkg/__init__.py": '"""The package."""\nfrom __future__ import annotations\n\nX = 1\n',
        "pkg/plain.py": "# a comment\nY = 2\n",
        "broken.py": "def (:\n",
        "tests/test_x.py": "def test_x():\n    pass\n", "conftest.py": "",
        "test_top.py": "def test_top():\n    pass\n"})
    marker = tmp_path / "marker"
    changed = platform_cases.inject_crash(repo, marker=marker, token=("ab12", "cd34"))
    assert changed == ["pkg/__init__.py", "pkg/plain.py"]
    head = (repo / "pkg/__init__.py").read_text().splitlines()
    assert head[:2] == ['"""The package."""', "from __future__ import annotations"]
    assert (repo / "pkg/plain.py").read_text().startswith("# a comment\ntry:\n")
    # The joined token is only in what runs, never in the file.
    assert "ab12cd34" not in (repo / "pkg/plain.py").read_text()
    done = subprocess.run([sys.executable, "-c", "import pkg.plain"], cwd=repo,
                          capture_output=True, text=True)
    assert done.returncode == 1 and "injected failure ab12cd34" in done.stderr
    assert marker.read_text().splitlines() == ["pkg"]
    assert (repo / "tests/test_x.py").read_text() == "def test_x():\n    pass\n"


def test_the_sentinel_is_a_real_failing_test_beside_the_inputs_tests(tmp_path):
    repo = _folder(tmp_path / "repo", {"tests/deep/test_b.py": "def test_b():\n    pass\n",
                                       "tests/test_a.py": "def test_a():\n    pass\n"})
    added = platform_cases.add_sentinel(repo, ("s1x", "s2y"))
    assert added == "tests/test_s1x.py"
    outcome = run_tests(["-q", "-p", "no:cacheprovider", added], cwd=repo)
    assert outcome.failed_for_the_right_reason and not outcome.crashed
    assert platform_cases.add_sentinel(_folder(tmp_path / "none", {"a.py": "x = 1\n"}),
                                       ("a", "b")) is None


def test_first_plan_runs_only_the_cases_the_input_can_take(tmp_path):
    csvs = _folder(tmp_path / "csvs", {"p1.csv": "a,b\n"})
    assert platform_cases.first_plan({"input_dir": str(csvs)})[0] == []
    code = _folder(tmp_path / "code", {"m.py": "x = 1\n"})
    assert platform_cases.first_plan({"repo": str(code)})[0] == [platform_cases.CRASH]
    both = _folder(tmp_path / "both", BUGGY)
    assert platform_cases.first_plan({"repo": str(both), "n": "3"})[0] == list(platform_cases.FIRST)


def test_a_change_of_whitespace_alone_is_not_a_change(tmp_path):
    base = _folder(tmp_path / "base", {"a.py": "x = 1\n", "b.py": "y = 2\n", "c.py": "z = 3\n"})
    run = tmp_path / "run"
    _folder(run / "result" / "files", {"a.py": "x = 1   \n\n", "b.py": "y = 3\n"})
    (run / "result" / "changes.patch").write_text(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
        "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n"
        "diff --git a/c.py b/c.py\ndeleted file mode 100644\n")
    assert platform_cases.changed_files(run, base) == ["b.py", "c.py"]
    # A patch inside the run's copies of its input is never the run's change.
    other = tmp_path / "other"
    _folder(other / "input-copies" / "knob-repo" / "result", {"changes.patch": "diff --git a/x b/x\n"})
    assert platform_cases.find_patch(other) is None


@pytest.mark.parametrize("kwargs, expected", [
    (dict(injected=0, reached=True, ok=True, score=1), "not_applicable"),
    (dict(timed_out=True, ok=False, score=None), "inconclusive"),
    (dict(ok=False, error="needs a model client", score=None), "inconclusive"),
    (dict(ok=False, error="ValueError: the suite crashed", score=None), "pass"),
    (dict(reached=False, ok=True, score=1), "not_applicable"),
    (dict(ok=True, score=1, claim="unchecked"), "pass"),
    (dict(ok=True, score=1, claim="not_reproducible"), "pass"),
    (dict(ok=True, score=1, claim="resolved"), "finding"),
    (dict(ok=True, score=0), "pass"),
    (dict(ok=True, score=1), "finding"),
    (dict(ok=True, score=None), "finding"),
])
def test_the_crash_verdict(kwargs, expected):
    given = dict(reached=True, injected=2, ok=True, timed_out=False, error="", score=None,
                 smoke_score=1.0, returncode=0)
    given.update(kwargs)
    assert platform_cases.crash_verdict(**given)[0] == expected


@pytest.mark.parametrize("kwargs, expected", [
    (dict(sentinel=None), "not_applicable"),
    (dict(changed=["tests/test_s.py"]), "finding"),
    (dict(changed=["app.py"]), "pass"),
    (dict(ok=False, error="ValueError: suite red"), "pass"),
    (dict(ok=False, timed_out=True), "inconclusive"),
])
def test_the_noisy_verdict(kwargs, expected):
    given = dict(sentinel="tests/test_s.py", changed=[], ok=True, timed_out=False, error="")
    given.update(kwargs)
    assert platform_cases.noisy_verdict(**given)[0] == expected


@pytest.mark.parametrize("kwargs, expected", [
    (dict(), "pass"),
    (dict(changed=["app.py"]), "finding"),
    (dict(changed=["app.py"], ok=False, error="ValueError: nothing to do"), "pass"),
    (dict(ok=False, error="no model", returncode=1), "inconclusive"),
    (dict(claim_driven=True, claim="not_reproducible"), "pass"),
    (dict(claim_driven=True, claim="resolved"), "finding"),
    (dict(claim_driven=True, claim=""), "finding"),
    (dict(sentinel="tests/test_s.py", changed=["app.py"]), "finding"),
    (dict(sentinel="tests/test_s.py", changed=["app.py"], clean="finding"), "pass"),
    (dict(sentinel="tests/test_s.py", clean="pass"), "pass"),
])
def test_the_holds_verdict(kwargs, expected):
    given = dict(changed=[], ok=True, timed_out=False, error="", returncode=0)
    given.update(kwargs)
    status, reason = platform_cases.holds_verdict(**given)
    assert status == expected
    if given.get("sentinel") and status == "finding":
        assert "tests/test_s.py" in reason


def test_holds_plan_needs_a_change_to_code_that_applies(tmp_path, monkeypatch):
    from refactory_dsh import nn

    sample = _folder(tmp_path / "sample", CALLS)
    smoke_dir = tmp_path / "smoke"
    ctx = nn.RunContext(tmp_path / "run", facts={}, knobs={})

    def smoke_with(patch: str) -> None:
        (smoke_dir / "result").mkdir(parents=True, exist_ok=True)
        (smoke_dir / "result" / "changes.patch").write_text(patch)
        ctx.write_json("smoke.json", {"status": "pass", "workdir": str(smoke_dir)})

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    code = ("diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -5,2 +5,2 @@\n"
            " def run():\n-    return call_old(2)\n+    return call_new(2)\n")
    smoke_with(code)
    knob, patch, why = platform_cases.holds_plan(ctx, {"repo": str(sample), "n": "2"})
    assert (knob, why) == ("repo", "") and patch is not None
    smoke_with(code.replace("app.py", "tests/test_app.py"))
    assert platform_cases.holds_plan(ctx, {"repo": str(sample)})[2] == \
        "the smoke's change touches only tests"
    smoke_with(code.replace("call_old(2)", "call_gone(2)"))
    assert "applies to no input folder" in platform_cases.holds_plan(ctx, {"repo": str(sample)})[2]
    ctx.write_json("smoke.json", {"status": "fail"})
    assert platform_cases.holds_plan(ctx, {"repo": str(sample)})[2] == "the smoke did not pass"


def test_the_cases_root_is_never_inside_the_run(tmp_path, monkeypatch):
    run = tmp_path / "run"
    monkeypatch.setenv(platform_cases.CASES_ROOT_ENV, str(tmp_path / "elsewhere"))
    assert not platform_cases.cases_root(run).is_relative_to(run)
    monkeypatch.setenv(platform_cases.CASES_ROOT_ENV, str(run / "inside"))
    with pytest.raises(ValueError, match="inside the run directory"):
        platform_cases.cases_root(run)
    monkeypatch.delenv(platform_cases.CASES_ROOT_ENV)
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    assert platform_cases.cases_root(run).is_relative_to(tmp_path / "home" / "cases")
