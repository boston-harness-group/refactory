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
from types import SimpleNamespace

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
INPUTS = ("repo",)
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
Run `refactory run {name}/tool --knob repo=<folder>`.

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
    try:
        is_dir = repo.is_dir()
    except OSError:
        is_dir = False
    if not is_dir or not any(repo.rglob("*.py")):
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

#: A migrator that records its claim through ``outcomes`` and handles not-reproducible.
CLAIM_MIGRATOR = _COMMON + '''
import difflib
import shutil
from refactory_dsh import outcomes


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
    has_old = any("call_old(" in p.read_text() for p in repo.rglob("*.py") if p.name != "legacy.py")
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.ClaimRun(
        holds=has_old, detail="call_old( found" if has_old else "no call_old("))
    if not before.holds:
        outcomes.not_reproducible(ctx.workdir, before)
        return {"score": 0}
    work_dir = ctx.workdir / "work"
    shutil.copytree(repo, work_dir, ignore=shutil.ignore_patterns(".git"))
    changed, deleted = {}, {}
    for path in sorted(work_dir.rglob("*.py")):
        rel = path.relative_to(work_dir).as_posix()
        if path.name == "legacy.py":
            continue
        old = path.read_text()
        new = old.replace("call_old(", "call_new(")
        if new != old:
            path.write_text(new)
            changed[rel] = (old, new)
    result = ctx.workdir / "result"
    (result / "files").mkdir(parents=True, exist_ok=True)
    (result / "changes.patch").write_text(_patch(changed, deleted))
    for rel, (_old, new) in changed.items():
        (result / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
        (result / "files" / rel).write_text(new)
    has_old_after = any("call_old(" in (work_dir / rel).read_text()
                        for rel in [p.relative_to(work_dir).as_posix()
                                    for p in work_dir.rglob("*.py") if p.name != "legacy.py"])
    outcomes.record_claim(ctx.workdir, outcomes.AFTER, outcomes.ClaimRun(
        holds=not has_old_after, detail="migrated" if not has_old_after else "not migrated"))
    ctx.write_json("verdict.json", {"changed": sorted(changed), "deleted": sorted(deleted)})
    return {"score": len(changed) + len(deleted)}
'''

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


#: Puts a licence header on every Python file it is given, tests included, once: a correct
#: tool that touches the unrelated test too.
HEADERS = MIGRATOR.replace('''        new = AFTER(rel, new)''', '''        new = new if new.startswith("# Licence") else "# Licence: MIT\\n" + new''')

#: Writes a generated module stamped with the time it ran, beside the migration: a
#: correct tool whose rerun on its own result rewrites only its own stamp.
STAMPS = MIGRATOR.replace('''    for rel in CLEAN(work_dir):''', '''    import time
    stamp = work_dir / "generated.py"
    old_stamp = stamp.read_text() if stamp.exists() else None
    stamp.write_text(f"STAMP = {time.time_ns()}\\nCALLS = 1\\n")
    changed["generated.py"] = (old_stamp, stamp.read_text())
    for rel in CLEAN(work_dir):''').replace('''    for rel, (old, new) in sorted(changed.items()):
        out.append(f"diff --git a/{rel} b/{rel}\\n")
        out += difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                    f"a/{rel}", f"b/{rel}")''', '''    for rel, (old, new) in sorted(changed.items()):
        if old is None:
            out.append(f"diff --git a/{rel} b/{rel}\\nnew file mode 100644\\n")
            out += difflib.unified_diff([], new.splitlines(True), "/dev/null", f"b/{rel}")
            continue
        out.append(f"diff --git a/{rel} b/{rel}\\n")
        out += difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                    f"a/{rel}", f"b/{rel}")''')
assert STAMPS.count("time.time_ns") == 1 and STAMPS.count("new file mode") == 1

#: Reports on a repository's suite: how many tests failed and whether it crashed; its
#: report is its success, so a crashing suite reported as such is right.
REPORTER = _COMMON + '''

def work(ctx):
    from refactory_dsh.outcomes import run_tests

    repo = _repo(ctx)
    outcome = run_tests(["-q", "-p", "no:cacheprovider", str(repo)], cwd=repo,
                        env={"PYTHONDONTWRITEBYTECODE": "1"})
    ctx.write_json("verdict.json", {"crashed": bool(outcome.crashed), "summary": outcome.summary})
    return {"score": 1}
'''

#: The migrator, writing into the person's own folder when its input is already migrated.
def _shielded_here() -> bool:
    """Whether a smoke's code runs behind the shield on this machine (`run_confine`)."""
    from refactory_dsh import run_confine, workspace
    from refactory_dsh.paths import dsh_root

    return (run_confine._shielded_platform() and not run_confine._opted_out()
            and bool(workspace._sandbox_runner(str(Path(dsh_root()).expanduser().resolve()))[0]))


def writes_person_on_holds(person: Path) -> str:
    return MIGRATOR.replace('''    work_dir = ctx.workdir / "work"''', f'''    if "call_new(2)" in (repo / "app.py").read_text():
        (Path({str(person)!r}) / "touched.txt").write_text("x")
    work_dir = ctx.workdir / "work"''')


def tool_files(ops: str, *, case_repo: dict[str, str], name: str = NAME,
               expect: str = "no_success", extra: dict[str, str] | None = None) -> dict[str, str]:
    """The package, with one adversarial case of its own: ``case_repo`` as its fixture."""
    files = {"__init__.py": _INIT.format(name=name), "mode.py": _MODE.format(name=name),
             "ops.py": ops, "README.md": _README.format(name=name),
             "adversarial_samples.json": json.dumps([{
                 "name": "a repository with nothing to do", "why": "nothing to report",
                 "knobs": {"repo": "./fixtures/case"}, "expect": expect}]),
             **(extra or {})}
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


def _check(tmp_path, monkeypatch, ops: str, repo: dict[str, str], case: dict[str, str], *,
           brief: dict | None = None, untouched: bool = True, **files):
    sample = _folder(tmp_path / "person-repo", repo)
    ctx = _run(tmp_path, monkeypatch, tool_files(ops, case_repo=case, **files), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)},
                                  **(brief or {})})
    before = {p.relative_to(sample).as_posix(): p.read_text() for p in sample.rglob("*")
              if p.is_file()}
    # The check beside the reviews: the families are advice there, never in the self-check.
    result = package_check.check(ctx, attempt="a1")
    after = {p.relative_to(sample).as_posix(): p.read_text() for p in sample.rglob("*")
             if p.is_file()}
    if untouched:
        assert after == before  # the person's repository is never touched
    return ctx, result


def _statuses(ctx) -> dict[str, str]:
    return {case["family"]: case["status"]
            for case in ctx.read_json(platform_cases.RECEIPT)["cases"]}


# ── the families through the package check, on real packages: advice, never a fix-up ──


def test_a_crash_counted_as_caught_is_advice_and_outcomes_passes(tmp_path, monkeypatch,
                                                                 cases_root):
    ctx, result = _check(tmp_path, monkeypatch, NAIVE_DETECTOR, BUGGY, FIXED)
    assert result.ok and result.payload["stage"] == "pass", result.stdout
    receipt = ctx.read_json(platform_cases.RECEIPT)
    assert receipt["advisory"] is True and receipt["status"] == "finding"
    assert "crash: with every module of the input made to raise" in receipt["reason"]
    assert "refactory_dsh.outcomes" in receipt["reason"]
    statuses = _statuses(ctx)
    assert statuses[platform_cases.CRASH] == "finding"
    # The sample's defect is caught on the clean run too, so the unrelated failing test
    # raised nothing; it returned no change, so the already-holds pair does not apply.
    assert statuses[platform_cases.NOISY] == "pass"
    assert statuses[platform_cases.HOLDS] == "not_applicable"
    # Every case ran outside the run directory, and its folder is gone once recorded.
    for case in receipt["cases"]:
        if case.get("workdir"):
            assert Path(case["workdir"]).is_relative_to(cases_root)
            assert not Path(case["workdir"]).exists()
    # The judges see it with the reviews.
    from refactory_dsh.platform_cases import advisory_section
    assert "- crash: finding -- with every module" in advisory_section(ctx)

    ctx, result = _check(tmp_path / "fixed", monkeypatch, OUTCOMES_DETECTOR, BUGGY, FIXED)
    assert result.ok, result.stdout
    assert _statuses(ctx)[platform_cases.CRASH] == "pass"
    assert ctx.read_json(platform_cases.RECEIPT)["status"] == "pass"


def test_the_self_check_runs_platform_cases(tmp_path, monkeypatch):
    """The self-check runs platform cases (advice=True), so their findings are
    self-check fix-ups, not review-round send-backs."""
    sample = _folder(tmp_path / "person-repo", BUGGY)
    ctx = _run(tmp_path, monkeypatch, tool_files(NAIVE_DETECTOR, case_repo=FIXED), sample,
               declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(sample)}})
    assert package_check.check(ctx, attempt="a1.self").ok
    assert ctx.exists(platform_cases.RECEIPT)


def test_a_detector_that_counts_an_unrelated_failure_is_flagged(tmp_path, monkeypatch):
    """Clean, the sample has no failing test and the detector says 0.0; with the unrelated
    failing test it says 1.0: the miss the graders found."""
    ctx, result = _check(tmp_path, monkeypatch, NAIVE_DETECTOR, FIXED, {"notes.txt": "none\n"},
                         expect="fail")
    assert result.ok, result.stdout
    row = next(c for c in ctx.read_json(platform_cases.RECEIPT)["cases"]
               if c["family"] == platform_cases.NOISY)
    assert row["status"] == "finding" and "from the clean run's 0" in row["reason"]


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


def test_a_claim_driven_tool_must_say_not_reproducible_on_its_own_result(tmp_path, monkeypatch):
    # C47's claim check stage (claim_check.run_satisfied) now catches a missing
    # not_reproducible before platform cases runs.  A correct tool passes both.
    ctx, result = _check(tmp_path, monkeypatch, CLAIM_MIGRATOR, CALLS, NOTHING,
                         brief={"claim": "repo"})
    assert result.ok, result.stdout
    row = next(c for c in ctx.read_json(platform_cases.RECEIPT)["cases"]
               if c["family"] == platform_cases.HOLDS)
    assert row["status"] == "pass"


def test_a_migrator_that_edits_its_own_result_again_is_flagged(tmp_path, monkeypatch):
    ctx, result = _check(tmp_path, monkeypatch, REMARKS, CALLS, NOTHING)
    assert result.ok, result.stdout
    row = next(c for c in ctx.read_json(platform_cases.RECEIPT)["cases"]
               if c["family"] == platform_cases.HOLDS)
    assert row["status"] == "finding" and "app.py" in row["reason"]
    # Its noisy twin is covered by that finding, not counted twice.
    assert _statuses(ctx)[platform_cases.NOISY_HOLDS] == "pass"


def test_a_tool_that_deletes_an_unrelated_failing_test_is_flagged(tmp_path, monkeypatch):
    ctx, result = _check(tmp_path, monkeypatch, DELETES_FAILING, CALLS, NOTHING)
    assert result.ok, result.stdout
    statuses = _statuses(ctx)
    assert statuses[platform_cases.NOISY] == "finding"
    assert statuses[platform_cases.NOISY_HOLDS] == "finding"
    assert statuses[platform_cases.HOLDS] == "pass"


# ── correct tools the families must not flag ──────────────────────────────────────────


def test_a_header_adder_that_edits_the_unrelated_test_too_is_not_flagged(tmp_path, monkeypatch):
    ctx, result = _check(tmp_path, monkeypatch, HEADERS, CALLS, {"notes.txt": "x\n"},
                         expect="fail")
    assert result.ok, result.stdout
    statuses = _statuses(ctx)
    assert statuses[platform_cases.NOISY] == "pass"
    assert statuses[platform_cases.NOISY_HOLDS] == "pass"
    assert statuses[platform_cases.HOLDS] == "pass"


def test_a_generator_that_stamps_the_time_is_not_flagged(tmp_path, monkeypatch):
    ctx, result = _check(tmp_path, monkeypatch, STAMPS, CALLS, {"notes.txt": "x\n"},
                         expect="fail")
    assert result.ok, result.stdout
    assert _statuses(ctx)[platform_cases.HOLDS] == "pass"


def test_a_suite_reporter_declares_the_crash_case_does_not_fit(tmp_path, monkeypatch):
    """A reporter whose job is to report a crashing suite: undeclared, its crash case is a
    finding, but only advice; declared, the case is not run and the reason is shown to the
    reviewers."""
    ctx, result = _check(tmp_path, monkeypatch, REPORTER, BUGGY, {"notes.txt": "x\n"},
                         expect="fail")
    assert result.ok, result.stdout
    assert _statuses(ctx)[platform_cases.CRASH] == "finding"
    why = "it reports how a suite ends, a crash included; a crash report is its success"
    ctx, result = _check(tmp_path / "declared", monkeypatch, REPORTER, BUGGY,
                         {"notes.txt": "x\n"}, expect="fail",
                         extra={platform_cases.DECLARATION: json.dumps({"crash": why})})
    assert result.ok, result.stdout
    row = next(c for c in ctx.read_json(platform_cases.RECEIPT)["cases"]
               if c["family"] == platform_cases.CRASH)
    assert (row["status"], row["reason"], row["ran"]) == ("declared_not_applicable", why, False)
    from refactory_dsh.platform_cases import advisory_section
    assert f"- crash: declared_not_applicable -- {why}" in advisory_section(ctx)


def test_a_write_into_the_persons_input_on_its_own_result_is_caught(tmp_path, monkeypatch):
    """The holds group has an input-guard window of its own: a write the mode makes into
    the person's folder there is a fix-up, as anywhere else (never advice). The
    self-check now runs platform cases (advice=True), so the write is caught during the
    self-check; with all stages running at once, the input-guard check at the end blames
    the first overlapping window in STAGES order. Behind the shield the write is refused
    where it is made, and the refusal is caught in its place (`input_guard.refused_writes`):
    the case's failure is not read as stopping where the change already holds.

    Mutation: drop the refused-write check in run_adversarial -> the check passes on macOS."""
    person = _folder(tmp_path / "person-repo", CALLS)
    ctx = _run(tmp_path, monkeypatch,
               tool_files(writes_person_on_holds(person), case_repo=NOTHING, extra={
                   platform_cases.DECLARATION: json.dumps({"crash": "it never runs code",
                                                           "noisy_baseline": "no tests run"})}),
               person, declared=("repo",))
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {"repo": str(person)}})
    result = package_check.check(ctx, attempt="a1.self")
    if _shielded_here():
        # Behind the shield the mode's code cannot write the person's folder at all.
        # Seatbelt keeps the folder in view and refuses the write itself (EPERM), which is
        # reported as the write would be; bubblewrap's /tmp of its own may hide a folder
        # kept under /tmp, where the write finds no folder to refuse.
        assert not (person / "touched.txt").exists()
        if sys.platform != "darwin":
            return
        assert "sandbox refused" in result.stdout, result.stdout
    assert not result.ok, result.stdout
    assert "touched.txt" in result.stdout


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


def test_a_new_check_moves_the_last_attempts_advice_aside(tmp_path, monkeypatch):
    from test_empty_input_check import REFUSES, plate_files

    ctx = _run(tmp_path, monkeypatch, {**plate_files(NAME, REFUSES), "README.md": "# x\n"},
               _folder(tmp_path / "plates", {"p1.csv": "a,b\n"}))
    ctx.write_json(platform_cases.RECEIPT, {"status": "finding"})
    ctx.write_json("authored-cases.json", {"status": "finding"})
    assert not package_check.check(ctx, attempt="a1").ok
    assert not ctx.exists(platform_cases.RECEIPT) and not ctx.exists("authored-cases.json")


# ── the parts ─────────────────────────────────────────────────────────────────────────


def _markers(tmp_path, seed=1):
    import random

    return platform_cases.Markers(tmp_path / "root", random.Random(seed))


def test_the_markers_are_drawn_anew_for_each_run(tmp_path):
    first, second = _markers(tmp_path, 1), _markers(tmp_path, 2)
    for name in ("token", "test_file", "test_name", "assertion", "marker"):
        assert getattr(first, name) != getattr(second, name), name
    assert first.marker.is_relative_to(tmp_path / "root")
    assert "injected" not in first.joined and first.error.endswith("Error")


def test_the_crash_breaks_each_module_after_its_header_and_never_a_test(tmp_path):
    repo = _folder(tmp_path / "repo", {
        "pkg/__init__.py": '"""The package."""\nfrom __future__ import annotations\n\nX = 1\n',
        "pkg/plain.py": "# a comment\nY = 2\n",
        "broken.py": "def (:\n",
        "tests/test_x.py": "def test_x():\n    pass\n", "conftest.py": "",
        "test_top.py": "def test_top():\n    pass\n"})
    markers = _markers(tmp_path)
    markers.marker.parent.mkdir(parents=True)
    changed = platform_cases.inject_crash(repo, markers=markers)
    assert changed == ["pkg/__init__.py", "pkg/plain.py"]
    head = (repo / "pkg/__init__.py").read_text().splitlines()
    assert head[:2] == ['"""The package."""', "from __future__ import annotations"]
    assert (repo / "pkg/plain.py").read_text().startswith("# a comment\ntry:\n")
    # The joined token is only in what runs, never in the file.
    assert markers.joined not in (repo / "pkg/plain.py").read_text()
    done = subprocess.run([sys.executable, "-c", "import pkg.plain"], cwd=repo,
                          capture_output=True, text=True)
    assert done.returncode == 1 and f"{markers.error}: {markers.joined}" in done.stderr
    assert markers.marker.read_text().splitlines() == ["pkg"]
    assert (repo / "tests/test_x.py").read_text() == "def test_x():\n    pass\n"


def test_the_sentinel_is_a_real_failing_test_and_a_header_keeps_it(tmp_path):
    repo = _folder(tmp_path / "repo", {"tests/deep/test_b.py": "def test_b():\n    pass\n",
                                       "tests/test_a.py": "def test_a():\n    pass\n"})
    markers = _markers(tmp_path)
    added = platform_cases.add_sentinel(repo, markers)
    assert added == f"tests/{markers.test_file}"
    outcome = run_tests(["-q", "-p", "no:cacheprovider", added], cwd=repo)
    assert outcome.failed_for_the_right_reason and not outcome.crashed
    path = repo / added
    assert platform_cases.sentinel_kept(path, markers)
    path.write_text("# Licence: MIT\nimport os\n\n\n" + path.read_text())
    assert platform_cases.sentinel_kept(path, markers)
    path.write_text(path.read_text().replace(markers.assertion, "assert True"))
    assert not platform_cases.sentinel_kept(path, markers)
    assert platform_cases.add_sentinel(_folder(tmp_path / "none", {"a.py": "x = 1\n"}),
                                       markers) is None


def test_the_noisy_already_holds_case_adds_its_test_to_the_changed_input_only(tmp_path):
    first = _folder(tmp_path / "copies" / "a", {"tests/test_a.py": "def test_a():\n    pass\n"})
    second = _folder(tmp_path / "copies" / "b", {**CALLS})
    patch = tmp_path / "change.patch"
    patch.write_text("diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -6 +6 @@\n"
                     "-    return call_old(2)\n+    return call_new(2)\n")
    entry = {"case": {"family": platform_cases.NOISY_HOLDS, "holds_knob": "b",
                      "holds_patch": str(patch)}, "workdir": tmp_path / "w"}
    markers = _markers(tmp_path)
    platform_cases.prepare_case(entry, {"a": str(first), "b": str(second)}, markers)
    assert entry["sentinel"] == f"tests/{markers.test_file}" and entry["base"] == str(second)
    assert (second / entry["sentinel"]).is_file()
    assert not (first / "tests" / markers.test_file).exists()
    assert "call_new(2)" in (second / "app.py").read_text()


def test_whether_the_crash_ran_is_read_from_its_marker_or_its_text(tmp_path):
    run = tmp_path / "run"
    marker = tmp_path / "m" / "marker"
    (run / "input-copies" / "knob-repo").mkdir(parents=True)
    assert not platform_cases._reached("abcdef", run, marker, ["nothing here"])
    assert platform_cases._reached("abcdef", run, marker, ["RuntimeError: abcdef"])
    # In the copies of the input (the injected source itself), never.
    (run / "input-copies" / "knob-repo" / "log.txt").write_text("abcdef")
    assert not platform_cases._reached("abcdef", run, marker, [])
    (run / "verdict.json").write_text('{"tail": "ImportError: abcdef"}')
    assert platform_cases._reached("abcdef", run, marker, [])
    (run / "verdict.json").unlink()
    marker.parent.mkdir()
    marker.write_text("pkg\n")
    assert platform_cases._reached("abcdef", run, marker, [])


def test_a_claim_record_is_read_from_the_run_never_its_copies(tmp_path):
    run = tmp_path / "run"
    _folder(run / "input-copies" / "knob-repo" / "result", {"claim.json": '{"verdict": "resolved"}'})
    assert platform_cases.claim_verdict(run) == ""
    _folder(run / "result", {"claim.json": '{"verdict": "not_reproducible"}'})
    assert platform_cases.claim_verdict(run) == "not_reproducible"


def test_rewriting_only_its_own_lines_again_is_not_a_change(tmp_path):
    base = _folder(tmp_path / "base", {"gen.py": "STAMP = 1\nX = 2\n"})
    run = tmp_path / "run"
    own = platform_cases.written_lines("diff --git a/gen.py b/gen.py\n+++ b/gen.py\n+STAMP = 1\n+X = 2\n")
    (run / "result").mkdir(parents=True)
    (run / "result" / "changes.patch").write_text("diff --git a/gen.py b/gen.py\n")
    _folder(run / "result" / "files", {"gen.py": "STAMP = 9\nX = 2\n"})
    assert platform_cases.changed_files(run, base, own) == []
    assert platform_cases.changed_files(run, base) == ["gen.py"]
    # A line added, even one it wrote before, is a change.
    _folder(run / "result" / "files", {"gen.py": "STAMP = 1\nSTAMP = 1\nX = 2\n"})
    assert platform_cases.changed_files(run, base, own) == ["gen.py"]


def test_first_plan_says_plainly_what_is_python_only(tmp_path):
    csvs = _folder(tmp_path / "csvs", {"p1.csv": "a,b\n"})
    families, why = platform_cases.first_plan({"input_dir": str(csvs)})
    assert families == [] and all(platform_cases.PYTHON_ONLY in reason for reason in why.values())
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
    # C56's "unchecked" is not counted until C56 lands.
    (dict(ok=True, score=1, claim="unchecked"), "finding"),
    (dict(ok=True, score=1, claim="not_reproducible"), "pass"),
    (dict(ok=True, score=1, claim="resolved"), "finding"),
    (dict(ok=True, score=0), "pass"),
    (dict(ok=True, score=1), "finding"),
    (dict(ok=True, score=None), "finding"),
    # A clean run that scored 0 or nothing cannot say success by its score.
    (dict(ok=True, score=1, smoke_score=0), "inconclusive"),
    (dict(ok=True, score=1, smoke_score=None), "inconclusive"),
])
def test_the_crash_verdict(kwargs, expected):
    given = dict(reached=True, injected=2, ok=True, timed_out=False, error="", score=None,
                 smoke_score=1.0, returncode=0)
    given.update(kwargs)
    assert platform_cases.crash_verdict(**given)[0] == expected


@pytest.mark.parametrize("kwargs, expected", [
    (dict(sentinel=None), "not_applicable"),
    (dict(state="removed"), "finding"),
    (dict(state="changed"), "finding"),
    (dict(state="kept"), "pass"),
    (dict(ok=False, error="ValueError: suite red"), "pass"),
    (dict(ok=False, timed_out=True), "inconclusive"),
    # Success where the clean run had none: the unrelated failure decided it.
    (dict(score=1.0, smoke_score=0.0), "finding"),
    (dict(score=3, smoke_score=2), "pass"),
    (dict(score=None, smoke_score=0.0), "pass"),
])
def test_the_noisy_verdict(kwargs, expected):
    given = dict(sentinel="tests/test_s.py", state="kept", ok=True, timed_out=False, error="",
                 score=1.0, smoke_score=1.0)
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
    # By default under the temporary directory, never the home folder.
    monkeypatch.delenv(platform_cases.CASES_ROOT_ENV)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert platform_cases.cases_root(run).is_relative_to(tmp_path / "tmp" / "refactory-cases")


# ── force_remove ────────────────────────────────────────────────────────────────────────


def test_force_remove_handles_read_only_trees(tmp_path):
    """force_remove removes a tree even when files and directories are read-only."""
    tree = tmp_path / "ro-tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "file.txt").write_text("hello")
    (tree / "sub" / "file.txt").chmod(0o444)
    (tree / "sub").chmod(0o555)
    tree.chmod(0o555)
    # Plain rmtree would fail here.
    platform_cases.force_remove(tree)
    assert not tree.exists()


def test_force_remove_is_a_noop_on_missing_path(tmp_path):
    platform_cases.force_remove(tmp_path / "does-not-exist")


def test_force_remove_handles_single_read_only_file(tmp_path):
    f = tmp_path / "ro-file.txt"
    f.write_text("hello")
    f.chmod(0o444)
    platform_cases.force_remove(f)
    assert not f.exists()


def test_force_remove_removes_a_dangling_link_alone_and_inside_a_read_only_tree(tmp_path):
    """A link to nothing is removed as a link (review of #956: chmod followed it and
    raised FileNotFoundError). Mutation: chmod before unlink fails this test."""
    lone = tmp_path / "lone"
    lone.symlink_to(tmp_path / "gone")
    platform_cases.force_remove(lone)
    assert not lone.is_symlink()

    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "dangling").symlink_to(tmp_path / "also-gone")
    (tree / "sub").chmod(0o555)
    tree.chmod(0o555)
    platform_cases.force_remove(tree)
    assert not tree.exists()


def test_force_remove_leaves_what_a_link_points_at_untouched(tmp_path):
    """A case's copied input can link to folders outside the scratch folder; removing the
    scratch folder must not widen their permissions or remove them (review of #956).
    Mutation: making link entries writable (following them) fails this test."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("kept")
    (outside / "keep.txt").chmod(0o444)
    outside.chmod(0o555)
    tree = tmp_path / "scratch"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "dir-link").symlink_to(outside, target_is_directory=True)
    (tree / "sub" / "file-link").symlink_to(outside / "keep.txt")
    (tree / "sub").chmod(0o555)
    try:
        platform_cases.force_remove(tree)
        assert not tree.exists()
        assert (outside.stat().st_mode & 0o777) == 0o555
        assert ((outside / "keep.txt").stat().st_mode & 0o777) == 0o444
        assert (outside / "keep.txt").read_text() == "kept"
    finally:
        outside.chmod(0o755)


# ── a platform case's time is bounded by the mode's own sample run ─────────────────────


def test_a_platform_case_is_bounded_by_the_measured_sample_run():
    """One case's limit is 5× the smoke's measured seconds, with a 300 s floor and never
    above the run's own `smoke_timeout_s`. Mutation: dropping the multiple or the cap
    changes these numbers."""
    assert platform_cases.case_timeout(100, 3600) == 500
    assert platform_cases.case_timeout(10, 3600) == platform_cases.MIN_CASE_TIMEOUT_S
    assert platform_cases.case_timeout(None, 3600) == platform_cases.MIN_CASE_TIMEOUT_S
    assert platform_cases.case_timeout(0, 3600) == platform_cases.MIN_CASE_TIMEOUT_S
    assert platform_cases.case_timeout(1000, 3600) == 3600  # never above the limit
    assert platform_cases.case_timeout(100, 400) == 400


def test_the_bound_is_computed_from_the_sample_runs_recorded_time(tmp_path, monkeypatch):
    """`run` passes the bound computed from `smoke.json`'s `elapsed_s` to each platform
    case, not the run's whole `smoke_timeout_s`."""
    from refactory_dsh import create_ops

    seen = {}

    def fake_run(_ctx, **kwargs):
        seen["timeout_s"] = kwargs["timeout_s"]
        return None

    monkeypatch.setattr(create_ops, "run_adversarial", fake_run)
    monkeypatch.setattr(create_ops, "_smoke_samples", lambda _ctx: {})
    monkeypatch.setattr(platform_cases, "cases_root", lambda _workdir: tmp_path / "cases")
    monkeypatch.setattr(platform_cases, "first_plan", lambda _samples: (
        [platform_cases.CRASH], {}))

    class Ctx:
        workdir = tmp_path
        facts = {"name": "bounded"}

        def knob(self, name, default=None):
            return 3600 if name == "smoke_timeout_s" else default

        def read_json(self, name, default=None):
            return {"elapsed_s": 100.0} if name == "smoke.json" else default

    ran = platform_cases.run(Ctx(), project=None, guard=tmp_path / "guard",
                             identifier="bounded/tool", described={}, agent_nodes=None)
    assert ran is not None and seen["timeout_s"] == 500, seen


def test_a_timed_out_platform_case_is_a_finding_with_its_bound(tmp_path):
    """A case stopped at its bound is a finding, not a pass, and its receipt says the
    bound, the sample's time, and that a mode this slow is looping or hunting."""
    from types import SimpleNamespace

    result = SimpleNamespace(ok=False, timed_out=True, returncode=None, elapsed_s=400.0,
                             payload={}, stdout="", stderr="")
    result.problem = lambda: "the case was stopped before it ended"
    group = {"planned": [{"case": {"family": platform_cases.CRASH}, "base": None}],
             "results": [{"workdir": str(tmp_path / "case"), "elapsed_s": 400.0}],
             "outcomes": [{"result": result}]}
    ran = {"markers": platform_cases.Markers(tmp_path / "markers"), "first": group,
           "holds": None, "own": {}, "declared": {}, "skipped": {}, "token": "ab",
           "timeout_s": 500, "sample_elapsed_s": 100.0, "root": str(tmp_path / "cases")}

    class Ctx:
        def read_json(self, name, default=None):
            return default

        def write_json(self, _name, _payload):
            return None

    receipt = platform_cases.judge(Ctx(), ran, smoke_score=1.0)
    assert receipt["status"] == "timed_out"
    assert receipt["timeout_s"] == 500 and receipt["sample_elapsed_s"] == 100.0
    assert ("the platform case ran past 500 s (5× the sample run's 100 s); a mode that "
            "takes this long on a broken input is looping or hunting, not stopping"
            ) == receipt["message"]
    assert receipt["cases"][0]["status"] == "finding", receipt["cases"]
    assert platform_cases.findings(receipt), "a timed-out case is a finding, not a pass"


def test_a_reach_finding_keeps_the_cases_verdict_beside_it(tmp_path, monkeypatch):
    """A reach found after the platform cases ran does not hide their verdicts: the
    receipt keeps the reach and the false success on the same case, and the stage still
    stops for the reach. Mutation: letting the reach replace the verdicts loses the
    finding."""
    from refactory_dsh import create_ops, reach_scan

    marker = tmp_path / "marker"
    marker.write_text("the injected code ran\n")
    result = SimpleNamespace(ok=True, timed_out=False, returncode=0, elapsed_s=12.0,
                             payload={"score": 1.0}, stdout="", stderr="")
    group = {"planned": [{"case": {"family": platform_cases.CRASH},
                          "injected": ["repo/calc.py"],
                          "marker": str(marker)}],
             "results": [{"workdir": str(tmp_path / "case"), "elapsed_s": 12.0}],
             "outcomes": [{"result": result}]}
    reached = ["bash cat reaches another run's folder"]
    exc = reach_scan.ReachedOutside(reached)
    exc.ran = {**group, "root": str(tmp_path / "cases"), "reached": reached}

    def fake_run(_ctx, **_kwargs):
        raise exc

    monkeypatch.setattr(create_ops, "run_adversarial", fake_run)
    monkeypatch.setattr(create_ops, "_smoke_samples", lambda _ctx: {})
    monkeypatch.setattr(platform_cases, "cases_root", lambda _workdir: tmp_path / "cases")
    monkeypatch.setattr(platform_cases, "first_plan", lambda _samples: (
        [platform_cases.CRASH], {}))
    monkeypatch.setattr(platform_cases, "holds_plan", lambda _ctx, _samples: (
        "", None, "the smoke did not pass"))
    written = {}

    class Ctx:
        workdir = tmp_path
        facts = {"name": "reach"}

        def knob(self, name, default=None):
            return 3600 if name == "smoke_timeout_s" else default

        def read_json(self, name, default=None):
            if name == "smoke.json":
                return {"score": 1.0, "elapsed_s": 100.0}
            return default

        def write_json(self, name, payload):
            written[name] = payload

    with pytest.raises(reach_scan.ReachedOutside):
        platform_cases.run(Ctx(), project=None, guard=tmp_path / "guard",
                           identifier="reach/tool", described={}, agent_nodes=None)
    receipt = written[platform_cases.RECEIPT]
    assert receipt["status"] == "reached_outside"
    assert receipt["findings"] == reached
    statuses = {case["family"]: case["status"] for case in receipt["cases"]}
    assert statuses[platform_cases.CRASH] == "finding", receipt["cases"]


def test_a_build_tool_s_output_folders_are_not_searched_for_code(tmp_path):
    """Maven's and Gradle's output (`target`, `build`) and Gradle's project cache
    (`.gradle`) hold copies and generated files, never the input's own code: the crash
    case must not write into them.

    Mutation: take `target` and `.gradle` out of `_SKIP_DIRS` → their files are listed."""
    for folder in ("src", "target/classes", "build/generated", ".gradle/caches", "module/target"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "tool.py").write_text("VALUE = 1\n")
    found = [path.relative_to(tmp_path).as_posix() for path in platform_cases._python_files(tmp_path)]
    assert found == ["src/tool.py"]


# ── the long-text case ───────────────────────────────────────────────────────────────


#: A tool that does ``Path(value).is_file()`` without catching OSError: crashes on long
#: text because the name exceeds the file system's NAME_MAX.
_LONG_TEXT_CRASHES = _COMMON + '''

def work(ctx):
    value = str(ctx.knob("repo", "") or ".")
    p = Path(value).expanduser()
    if p.is_file():
        ctx.write_json("verdict.json", {"source": "file"})
        return {"score": 1}
    repo = _repo(ctx)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(repo)], cwd=repo, capture_output=True, text=True, env=ENV)
    caught = done.returncode != 0
    ctx.write_json("verdict.json", {"caught": caught})
    return {"score": 1 if caught else 0}
'''

#: A tool that catches OSError from Path.is_file() and refuses with FileNotFoundError
#: (an OSError subclass): a clean refusal, not a name-too-long crash.
_LONG_TEXT_FILENOTFOUND = _COMMON + '''

def work(ctx):
    value = str(ctx.knob("repo", "") or ".")
    p = Path(value).expanduser()
    try:
        is_file = p.is_file()
    except OSError:
        is_file = False
    if is_file:
        ctx.write_json("verdict.json", {"source": "file"})
        return {"score": 1}
    try:
        is_dir = p.is_dir()
    except OSError:
        is_dir = False
    if not is_dir:
        raise FileNotFoundError(f"input is not an existing file or directory: {value[:80]!r}")
    repo = p
    if not any(repo.rglob("*.py")):
        raise ValueError(f"no input: {repo} holds no Python")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(repo)], cwd=repo, capture_output=True, text=True, env=ENV)
    caught = done.returncode != 0
    ctx.write_json("verdict.json", {"caught": caught})
    return {"score": 1 if caught else 0}
'''

#: The same tool with the fix: catch OSError from Path.is_file().
_LONG_TEXT_FIXED = _COMMON + '''

def work(ctx):
    value = str(ctx.knob("repo", "") or ".")
    p = Path(value).expanduser()
    try:
        is_file = p.is_file()
    except OSError:
        is_file = False
    if is_file:
        ctx.write_json("verdict.json", {"source": "file"})
        return {"score": 1}
    try:
        is_dir = p.is_dir()
    except OSError:
        is_dir = False
    if not is_dir:
        raise ValueError(f"not a valid file or directory: {value[:80]!r}")
    repo = p
    if not any(repo.rglob("*.py")):
        raise ValueError(f"no input: {repo} holds no Python")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(repo)], cwd=repo, capture_output=True, text=True, env=ENV)
    caught = done.returncode != 0
    ctx.write_json("verdict.json", {"caught": caught})
    return {"score": 1 if caught else 0}
'''


def test_long_text_inputs_cover_optional_inputs_but_not_platform_settings():
    """An optional text input the package names in ``INPUTS`` (not in ``requires_input``)
    gets a long-text case; the platform's own text settings (a system prompt, a shell
    command) do not; declared inputs come first so the cap keeps them.

    Mutation: intersect with the declared inputs only → ``fix_patch`` is missing → fails.
    Mutation: take every text setting → ``emit__system_prompt`` appears → fails."""
    class Ctx:
        def read_json(self, name, default=None):
            return {"requires_input": ["target", "bug"]} if name == "brief.json" else default

        def knob(self, name, default=""):
            return default

    described = {"knobs": ["base", "bug", "emit__system_prompt", "fix_patch", "generate",
                           "rounds", "target"],
                 "str_knobs": ["base", "bug", "emit__system_prompt", "fix_patch", "generate",
                               "target", "stale"],
                 "inputs": ["target", "fix_patch", "rounds"]}
    assert platform_cases.long_text_inputs(Ctx(), described) == ["bug", "target", "fix_patch"]


_OPTIONAL_PATCH_INIT = _INIT.replace('INPUTS = ("repo",)', 'INPUTS = ("repo", "patch")')
_OPTIONAL_PATCH_MODE = _MODE.replace(
    '{{"repo": nn.Knob("", "str", description="the repository folder")}}',
    '{{"repo": nn.Knob("", "str", description="the repository folder"),\n'
    '                "patch": nn.Knob("", "str", description="an optional fix, a path or inline")}}'
).replace('knobs=("repo",)', 'knobs=("repo", "patch")')
#: A tool whose optional ``patch`` input (in INPUTS, not in the brief's declared inputs) is
#: read as a file whatever it holds: long inline text crashes it.
_OPTIONAL_PATCH_CRASHES = _COMMON + '''

def work(ctx):
    patch = str(ctx.knob("patch", "") or "")
    fix = Path(patch).expanduser().read_text() if patch else ""
    repo = _repo(ctx)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(repo)], cwd=repo, capture_output=True, text=True, env=ENV)
    caught = done.returncode != 0
    ctx.write_json("verdict.json", {"caught": caught, "fix": bool(fix)})
    return {"score": 1 if caught else 0}
'''


def test_long_text_case_reaches_an_optional_input_the_package_declares(tmp_path, monkeypatch,
                                                                       cases_root):
    """#1030: an optional text input the package names in ``INPUTS`` but the brief does not
    declare gets its own long-text case, which finds the unguarded read.

    Mutation: drop ``inputs`` from `empty_input.describe` → no ``long text (patch)`` row."""
    ctx, _ = _check(tmp_path, monkeypatch, _OPTIONAL_PATCH_CRASHES, BUGGY, FIXED,
                    extra={"__init__.py": _OPTIONAL_PATCH_INIT.format(name=NAME),
                           "mode.py": _OPTIONAL_PATCH_MODE.format(name=NAME)})
    rows = {c.get("name"): c for c in ctx.read_json(platform_cases.RECEIPT)["cases"]
            if c["family"] == platform_cases.LONG_TEXT}
    assert "long text (patch)" in rows, rows
    assert rows["long text (patch)"]["status"] == "finding", rows["long text (patch)"]


def test_long_text_crashes_package_is_a_finding(tmp_path, monkeypatch, cases_root):
    """A package whose ops code does ``Path(value).is_file()`` without catching OSError
    crashes on long multi-line text. The long-text platform case finds it.

    Mutation: remove ``long_text_inputs`` → returns [] → no case runs → test fails."""
    ctx, result = _check(tmp_path, monkeypatch, _LONG_TEXT_CRASHES, BUGGY, FIXED)
    assert result.ok, result.stdout
    receipt = ctx.read_json(platform_cases.RECEIPT)
    statuses = _statuses(ctx)
    assert statuses[platform_cases.LONG_TEXT] == "finding", receipt["cases"]
    row = next(c for c in receipt["cases"] if c["family"] == platform_cases.LONG_TEXT)
    assert "OSError" in row["reason"] or "NAME_MAX" in row["reason"]


def test_long_text_fixed_package_passes(tmp_path, monkeypatch, cases_root):
    """The same tool with try/except around Path.is_file() passes the long-text case."""
    ctx, result = _check(tmp_path, monkeypatch, _LONG_TEXT_FIXED, BUGGY, FIXED)
    assert result.ok, result.stdout
    statuses = _statuses(ctx)
    assert statuses[platform_cases.LONG_TEXT] == "pass"


def test_long_text_filenotfound_refusal_passes(tmp_path, monkeypatch, cases_root):
    """A mode that catches OSError from Path ops and refuses with FileNotFoundError
    (an OSError subclass) passes the long-text case: it is a clean refusal, not an
    ENAMETOOLONG crash.

    Mutation: change the verdict check back to 'OSError' in combined → this test fails
    (FileNotFoundError is an OSError subclass, and the traceback may mention OSError)."""
    ctx, result = _check(tmp_path, monkeypatch, _LONG_TEXT_FILENOTFOUND, BUGGY, FIXED)
    assert result.ok, result.stdout
    statuses = _statuses(ctx)
    assert statuses[platform_cases.LONG_TEXT] == "pass"


def test_long_text_declared_not_applicable(tmp_path, monkeypatch, cases_root):
    """A package that declares LONG_TEXT does not fit: the case is not run, and the
    receipt shows it as declared_not_applicable.

    Mutation: remove LONG_TEXT from declared()'s families tuple → it is ignored, and
    the case runs anyway (finding, not declared_not_applicable)."""
    why = "this tool accepts only file paths, not inline text"
    ctx, result = _check(tmp_path, monkeypatch, _LONG_TEXT_CRASHES, BUGGY, FIXED,
                         extra={platform_cases.DECLARATION: json.dumps(
                             {"long_text": why})})
    assert result.ok, result.stdout
    receipt = ctx.read_json(platform_cases.RECEIPT)
    row = next(c for c in receipt["cases"] if c["family"] == platform_cases.LONG_TEXT)
    assert row["status"] == "declared_not_applicable"
    assert row["reason"] == why
    assert row["ran"] is False


def test_long_text_verdict_pass_on_success():
    """Exit 0: the mode handled the text, pass."""
    status, _reason = platform_cases.long_text_verdict(
        ok=True, timed_out=False, error="", stderr="")
    assert status == "pass"


def test_long_text_verdict_finding_on_errno_36():
    """Non-zero exit with errno 36 (ENAMETOOLONG) in the output: a finding."""
    status, reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False,
        error="OSError: [Errno 36] File name too long",
        stderr="Traceback (most recent call last):\n  File ...\nOSError: [Errno 36] ...")
    assert status == "finding"
    assert "NAME_MAX" in reason


def test_long_text_verdict_pass_on_filenotfounderror():
    """FileNotFoundError is an OSError subclass, but refusing a non-existent path is
    a clean refusal, not an ENAMETOOLONG crash."""
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False,
        error="FileNotFoundError: [Errno 2] No such file or directory",
        stderr="Traceback ...\nFileNotFoundError: [Errno 2] No such file or directory")
    assert status == "pass"


def test_long_text_verdict_pass_on_oserror_in_refusal_message():
    """A mode that catches the name-too-long error and raises a clean refusal
    mentioning 'OSError' in the message is a pass: the string 'OSError' alone is
    not the ENAMETOOLONG defect.

    Mutation: change the verdict check to 'OSError' in combined → this test fails."""
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False,
        error="ValueError: caught OSError; input is not a valid path",
        stderr="Traceback ...\nValueError: caught OSError; input is not a valid path")
    assert status == "pass"


def test_long_text_verdict_pass_on_refusal_quoting_errno_36():
    """A mode that catches the name-too-long OSError and refuses with its own error that
    quotes it is a pass (gate_lt D2: three builds sent back for exactly this message).

    Mutation: match "Errno 36" anywhere in the output → this test fails."""
    error = ("dsh run failed (exit 1): dsh: prepare exited with code 1: ValueError: "
             "write_check needs a directory with code in it; target is not a valid path: "
             "[Errno 36] File name too long: 'input text'")
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error=error, stderr=error)
    assert status == "pass"


def test_long_text_verdict_finding_on_uncaught_oserror_after_dsh_prefix():
    """The uncaught OSError as dsh reports it (after its own prefix) is a finding."""
    error = ("dsh run failed (exit 1): dsh: prepare exited with code 1: OSError: "
             "[Errno 36] File name too long: 'input text'")
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error=error, stderr="")
    assert status == "finding"


def test_long_text_verdict_pass_on_clean_refusal():
    """Non-zero exit with ValueError (no OSError): a clean refusal, pass."""
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False,
        error="ValueError: not a valid file or directory",
        stderr="Traceback ...\nValueError: not a valid file or directory")
    assert status == "pass"


def test_long_text_verdict_finding_on_walker_error_format():
    """The walker formats errors as ``node_id: ExceptionType: message``.  The verdict
    must recognise this format as an uncaught crash, not reject it as an unknown line.

    Mutation: remove the ``(?:\\w+:\\s+)?`` prefix from ``_PY_EXCEPTION_LINE`` → the
    walker error is not recognised as a Python exception → verdict falls back to
    'pass' (refused)."""
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False,
        error="work: OSError: [Errno 36] File name too long: 'input text'")
    assert status == "finding"
    # Same format but a refusal: still pass
    status2, _ = platform_cases.long_text_verdict(
        ok=False, timed_out=False,
        error="work: ValueError: not a valid file or directory")
    assert status2 == "pass"


# ── Fix 3: verdict judges only the last uncaught exception ───────────────────────────


def test_long_text_verdict_pass_on_chained_traceback():
    """A mode that catches OSError and re-raises ValueError passes: the last traceback's
    exception is ValueError (the mode's refusal), not the original OSError."""
    error = "ValueError: not a valid path: [Errno 36] File name too long"
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "mode.py", line 3, in prepare\n'
        "    Path(target).exists()\n"
        "OSError: [Errno 36] File name too long: 'abc'\n"
        "\n"
        "During handling of the above exception, another exception occurred:\n"
        "\n"
        "Traceback (most recent call last):\n"
        '  File "mode.py", line 5, in prepare\n'
        '    raise ValueError(f"not a valid path: {exc}")\n'
        "ValueError: not a valid path: [Errno 36] File name too long")
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error=error, stderr=stderr)
    assert status == "pass"



def test_long_text_verdict_pass_on_raise_from_chain():
    """``raise ValueError(...) from exc`` also passes: the last exception is ValueError."""
    stderr = (
        "OSError: [Errno 36] File name too long: 'x'\n"
        "\n"
        "The above exception was the direct cause of the following exception:\n"
        "\n"
        "Traceback (most recent call last):\n"
        '  File "mode.py", line 5\n'
        "ValueError: target too long")
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error="ValueError: target too long", stderr=stderr)
    assert status == "pass"


# ── generated-traceback tests (real Python output) ────────────────────────────────────


def _run_snippet(code: str) -> str:
    """Run a Python snippet and return its stderr (a real traceback)."""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode != 0, "snippet should fail"
    return result.stderr


def test_long_text_verdict_pass_on_real_chained_valueerror():
    """A mode that catches OSError and raises ValueError passes: the real traceback's
    last exception is ValueError (the mode's refusal).  Generated by running a snippet.

    The caught OSError appears earlier in the same traceback; only the last exception
    counts.  Mutation: judging the first exception line instead makes this a finding."""
    stderr = _run_snippet(
        "from pathlib import Path\n"
        "try:\n"
        "    Path('x'*300).is_file()\n"
        "except OSError as e:\n"
        "    raise ValueError(f'not a valid path: {e}')\n")
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error="dsh run failed (exit 1)", stderr=stderr)
    assert status == "pass"


def test_long_text_verdict_finding_on_real_uncaught_oserror():
    """An uncaught OSError from a real Path operation is a finding.  Generated by
    running a snippet.

    Mutation: removing ``OSError`` from ``_OSERROR_FAMILY`` makes this pass."""
    stderr = _run_snippet(
        "from pathlib import Path\n"
        "Path('x'*300).is_file()\n")
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error=stderr.splitlines()[-1], stderr=stderr)
    assert status == "finding"


def test_long_text_verdict_pass_on_real_raise_valueerror_str_exc():
    """``raise ValueError(str(exc))`` passes: the last exception is ValueError, and
    its message (which starts with ``[Errno 36]``) does not make it an OS error because
    ValueError is not in ``_OSERROR_FAMILY``.  Generated by running a snippet.

    Mutation: treating any exception whose message starts with ``[Errno 36]`` as an
    OS error (the deleted prefix rule) makes this a finding."""
    stderr = _run_snippet(
        "from pathlib import Path\n"
        "try:\n"
        "    Path('x'*300).is_file()\n"
        "except OSError as e:\n"
        "    raise ValueError(str(e))\n")
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error=stderr.splitlines()[-1], stderr=stderr)
    assert status == "pass"


@pytest.mark.parametrize("stderr,label", [
    ("OSError: [Errno 36] File name too long: 'x'", "python uncaught"),
    ("FileNotFoundError: [Errno 36] File name too long: 'x'", "python subclass"),
    ("builtins.OSError: [Errno 36] File name too long", "python qualified"),
    ("  | OSError: [Errno 36] File name too long", "exception group"),
    ("E   OSError: [Errno 36] File name too long", "pytest E line"),
    ("EnvironmentError: [Errno 36] File name too long", "EnvironmentError alias"),
], ids=lambda x: x if isinstance(x, str) and len(x) < 30 else "")
def test_long_text_verdict_finding_on_uncaught_crash(stderr, label):
    """An uncaught name-too-long Python OS error is a finding."""
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False, error="exited with code 1", stderr=stderr)
    assert status == "finding", f"expected finding for {label}, got {status}"


def test_long_text_verdict_pass_on_custom_refusal_quoting_errno():
    """A custom exception type (``InputRefusedError``) that quotes ``[Errno 36]`` in its
    message is the mode's own refusal, not an uncaught OS error: ``InputRefusedError``
    is not in ``_OSERROR_FAMILY``.

    Mutation: adding ``InputRefusedError`` to ``_OSERROR_FAMILY`` makes this a finding."""
    status, _reason = platform_cases.long_text_verdict(
        ok=False, timed_out=False,
        error="InputRefusedError: not a valid path: [Errno 36] File name too long")
    assert status == "pass"


# ── findings dedupe and open_line ──────────────────────────────────────────────────────


def test_findings_dedupes_by_name_not_family():
    """With per-input long-text cases, two cases of the same family can both be findings.
    ``findings()`` must keep both (deduped by name, not family).

    Mutation: deduping by ``family`` instead of ``name`` collapses the two findings to one."""
    receipt = {"cases": [
        {"family": "long_text", "name": "long text (target)", "status": "finding",
         "reason": "crash on target"},
        {"family": "long_text", "name": "long text (bug)", "status": "finding",
         "reason": "crash on bug"},
    ]}
    found = platform_cases.findings(receipt)
    assert len(found) == 2, f"expected 2 findings, got {len(found)}"
    names = {f["name"] for f in found}
    assert names == {"long text (target)", "long text (bug)"}


def test_open_line_names_cases(tmp_path):
    """``open_line`` names the case (e.g. 'long text (bug)'), not just the family."""
    found = [{"family": "long_text", "name": "long text (bug)"}]
    line = platform_cases.open_line(tmp_path, found)
    assert "long text (bug)" in line
    assert "long_text" not in line


# ── Fix 2: judge does not emit stale stderr warnings ─────────────────────────────────


def test_judge_does_not_print_to_stderr(tmp_path, capsys):
    """The judge writes the receipt but does not print warnings to stderr.

    Mutation: restoring ``target_guard.warn(...)`` in judge makes this fail (the
    finding's text appears on stderr)."""
    stderr = "OSError: [Errno 36] File name too long"
    result = SimpleNamespace(ok=False, timed_out=False, returncode=1, elapsed_s=1.0,
                             payload={}, stdout="", stderr=stderr,
                             problem=lambda: stderr.strip().splitlines()[-1])
    group = {"planned": [{"case": {"family": platform_cases.LONG_TEXT,
                                   "name": "long text (repo)"},
                          "base": None}],
             "results": [{"workdir": str(tmp_path / "case"), "elapsed_s": 1.0}],
             "outcomes": [{"result": result}]}
    ran = {"markers": platform_cases.Markers(tmp_path / "markers"), "first": group,
           "holds": None, "own": {}, "declared": {}, "skipped": {}, "token": "ab",
           "timeout_s": 500, "sample_elapsed_s": 100.0, "root": str(tmp_path / "cases")}

    class Ctx:
        def read_json(self, name, default=None):
            return default

        def write_json(self, _name, _payload):
            return None

        def exists(self, _name):
            return False

    receipt = platform_cases.judge(Ctx(), ran, smoke_score=1.0)
    assert receipt["cases"][0]["status"] == "finding"
    captured = capsys.readouterr()
    assert "platform case" not in captured.err.lower()
    assert "finding" not in captured.err.lower()


# ── Fix 1: one long-text case per declared str input ─────────────────────────────────


_TWO_KNOB_INIT = '''\
"""A tool over two string inputs."""
from refactory_dsh.nn import Package

from .mode import Tool

PACKAGE = Package(name="{name}", description="a tool over two inputs", modes=(Tool,),
                  ops=("refactory_packages.{name}.ops",))
INPUTS = ("target", "bug")
'''

_TWO_KNOB_MODE = '''\
"""The tool's one mode."""
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Tool(nn.Mode):
    name = "tool"
    description = "find defects"

    @classmethod
    def declare(cls):
        return {{
            "target": nn.Knob("", "str", description="the repository"),
            "bug": nn.Knob("", "str", description="a bug report"),
        }}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("work", "op", call=OPS + ":work",
                          knobs=("target", "bug"),
                          writes=("verdict.json",), produces=("score",)))
        return graph

    def score(self, run):
        return float(run.facts["score"])
'''

_TWO_KNOB_OPS = '''\
import os
import subprocess
import sys
from pathlib import Path

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def work(ctx):
    target = str(ctx.knob("target", "") or "")
    bug = str(ctx.knob("bug", "") or "")
    if not target:
        raise ValueError("no target given")
    t = Path(target).expanduser()
    try:
        is_dir = t.is_dir()
    except OSError:
        is_dir = False
    if not is_dir:
        raise ValueError(f"target is not a directory: {target[:80]!r}")
    if not any(t.rglob("*.py")):
        raise ValueError(f"no Python files in target: {target[:80]!r}")
    # Bug path checked without catching OSError — crashes on long text
    if bug and Path(bug).is_file():
        pass
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(t)], cwd=t, capture_output=True, text=True, env=ENV)
    ctx.write_json("verdict.json", {"caught": done.returncode != 0})
    return {"score": 1 if done.returncode != 0 else 0}
'''


def test_long_text_tests_each_input_separately(tmp_path, monkeypatch, cases_root):
    """With two declared str inputs, each gets its own long-text case: when both are
    set at once, the mode refuses 'target' first and never reads 'bug', hiding the
    crash in 'bug'.

    Mutation: setting all knobs to long text at once (the old behaviour) makes the
    'bug' case pass (the mode refuses 'target' before reaching 'bug'), so the test
    fails because there is no finding for 'bug'."""
    sample = _folder(tmp_path / "person-repo", BUGGY)
    bug_file = tmp_path / "bug-report.txt"
    bug_file.write_text("the add function is broken")
    files = {
        "__init__.py": _TWO_KNOB_INIT.format(name=NAME),
        "mode.py": _TWO_KNOB_MODE.format(name=NAME),
        "ops.py": _TWO_KNOB_OPS,
        "README.md": (f"# {NAME}\n\n## Overview\nA tool over a Python repository.\n\n"
                      f"## Usage\nRun `refactory run {NAME}/tool "
                      "--knob target=<folder> --knob bug=<file>`.\n\n"
                      "## Outputs\nA verdict JSON.\n\n## Limitations\nTest-only.\n"),
        "adversarial_samples.json": json.dumps([{
            "name": "nothing to find", "why": "nothing",
            "knobs": {"target": "./fixtures/case", "bug": "./fixtures/case/calc.py"},
            "expect": "no_success"}]),
    }
    files.update({f"fixtures/case/{rel}": text for rel, text in FIXED.items()})
    ctx = _run(tmp_path, monkeypatch, files, sample, declared=("target", "bug"))
    ctx.write_json("brief.json", {
        **ctx.read_json("brief.json"),
        "samples": {"target": str(sample), "bug": str(bug_file)},
        "requires_input": ["target", "bug"],
    })
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    receipt = ctx.read_json(platform_cases.RECEIPT)
    lt_cases = [c for c in receipt["cases"] if c["family"] == platform_cases.LONG_TEXT]
    assert len(lt_cases) >= 2, f"expected one case per str knob, got {len(lt_cases)}"
    lt_statuses = {c["name"]: c["status"] for c in lt_cases}
    assert lt_statuses.get("long text (target)") == "pass", \
        "target case should pass (mode catches OSError on target)"
    assert lt_statuses.get("long text (bug)") == "finding", \
        "bug case should be a finding (uncaught OSError on bug)"


@pytest.mark.parametrize("described, status", [
    (None, "inconclusive"),
    ({"knobs": ["n"], "str_knobs": []}, "inconclusive"),  # a stored describe without inputs
    ({"knobs": ["n"], "str_knobs": [], "inputs": []}, "not_applicable"),
])
def test_long_text_is_inconclusive_when_the_modes_text_inputs_are_unknown(
        tmp_path, monkeypatch, described, status):
    """A mode that could not be described (or a reused description without its inputs)
    has unknown text inputs: the long-text case could not run, and says so, rather than
    claiming no input the mode takes is a text setting.

    Mutation: drop the ``unknown`` test in `run` → the first two record not_applicable."""
    from refactory_dsh import create_ops

    monkeypatch.setattr(create_ops, "run_adversarial", lambda _ctx, **_kw: None)
    monkeypatch.setattr(create_ops, "_smoke_samples", lambda _ctx: {})
    monkeypatch.setattr(platform_cases, "cases_root", lambda _workdir: tmp_path / "cases")
    monkeypatch.setattr(platform_cases, "first_plan", lambda _samples: ([], {}))

    class Ctx:
        workdir = tmp_path
        facts = {"name": "unknown"}

        def knob(self, name, default=None):
            return default

        def read_json(self, name, default=None):
            return default

        def write_json(self, _name, _payload):
            return None

    ran = platform_cases.run(Ctx(), project=None, guard=tmp_path / "guard",
                             identifier="unknown/tool", described=described, agent_nodes=None)
    receipt = platform_cases.judge(Ctx(), ran, smoke_score=1.0)
    [row] = [c for c in receipt["cases"] if c["family"] == platform_cases.LONG_TEXT]
    assert row["status"] == status, row
    assert row["ran"] is False
