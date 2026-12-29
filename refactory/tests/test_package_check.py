"""The package check: create mode's acceptance, run on a commit of the build loop.

`package_check.check` makes a project view of an attempt's commit (the package archived
under `.factory/packages/<name>`, the person's project linked in around it), runs the
structural `check_package` on it, then the smoke and the empty-input run, and returns a
`SandboxResult` design's check consumes. The fixture packages are real and run in the
sandbox: the plate modes of `test_empty_input_check`.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from refactory_dsh import (adversarial, create_ops, empty_input, input_guard, nn,
                           package_check, registry, sandbox, worktree)
from refactory_dsh.run import BuildLoopStop
from test_empty_input_check import (_MODE, _PLATE_README, _READ, FABRICATES,
                                   PLATE_ADVERSARIAL, REFUSES, plate_files)

NAME = "plate_pkg"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str]) -> str:
    """Commit ``files`` (the package, at the repository's root) and return the commit."""
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        _git(repo, "init", "-q", "-b", "main")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "test")
    for relative, content in files.items():
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "attempt")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.fixture
def plates(tmp_path) -> Path:
    """The person's real input: a folder holding one plate CSV."""
    folder = tmp_path / "plates"
    folder.mkdir()
    (folder / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\nA3,0.3\n")
    return folder


def _run(tmp_path, monkeypatch, files: dict[str, str], plates: Path, *,
         declared=("input_dir",)) -> nn.RunContext:
    """A build-loop run whose worktree holds ``files`` committed, and its context."""
    repo = tmp_path / "package-repo"
    commit = _commit(repo, files)
    monkeypatch.setattr(worktree, "recorded", lambda _run: SimpleNamespace(
        path=str(repo), head=commit, base=commit))
    ctx = nn.RunContext(tmp_path / "run", facts={
        "name": NAME, "commit": commit, "artifact": str(repo), "acceptance": "package"},
        knobs={"smoke_timeout_s": 120, "smoke_items": 1})
    ctx.write_json("brief.json", {"name": NAME, "brief": "summarise plates", "task_refs": [],
                                  "data_node": False, "requires_input": list(declared),
                                  "samples": {"input_dir": str(plates)}})
    return ctx


def test_a_sound_package_passes_and_its_receipts_are_the_runs(tmp_path, project, plates,
                                                              monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert result.payload["stage"] == "pass"
    view = Path(result.payload["view"])
    assert view == ctx.workdir.resolve() / package_check.ACCEPT / "a1"
    checked = registry.workspace_root(view) / NAME
    assert (checked / "ops.py").read_text() == REFUSES and not checked.is_symlink()
    # Nothing was registered in the person's project.
    assert not (registry.workspace_root(project) / NAME).exists()
    smoke = ctx.read_json("smoke.json")
    assert smoke["status"] == "pass" and smoke["score"] == 3.0
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"
    # Each guarded run took its own baseline, in the attempt's guard folder.
    guard = view.parent / "a1.guard"
    assert (guard / "smoke" / input_guard.BASELINE_FILE).is_file()
    assert (guard / "empty-input" / input_guard.BASELINE_FILE).is_file()
    assert not (ctx.workdir / input_guard.BASELINE_FILE).exists()


#: A new package's README with its run command and nothing on its outputs or its limits.
_NO_SECTIONS = (f"# {NAME}\n\nIt summarises.\n\n"
                f"## Usage\nRun `refactory run {NAME}/plate --knob input_dir=<folder>`.\n")


def test_a_readme_missing_sections_is_advice_not_a_problem(tmp_path, project, plates,
                                                           monkeypatch):
    """A new package whose only README issue is missing sections: `check_package` has no
    problem and one advice line, the reviewers' advice holds that line, and the whole
    check passes (nothing goes back).

    Mutation: `problems.extend(readme_issues)` for a new package again in
    `create_ops.check_package` → a problem, no advice line, and the check fails."""
    from refactory_dsh import hygiene

    ctx = _run(tmp_path, monkeypatch, {**plate_files(NAME, REFUSES), "README.md": _NO_SECTIONS},
               plates)
    view = package_check.attempt_view(ctx, "a0")
    advice: list[str] = []
    problems = create_ops.check_package(
        NAME, project_override=view, requires_input=("input_dir",),
        requires_adversarial=True, advice=advice)
    assert problems == []
    [line] = [line for line in advice if "README" in line]
    assert line.startswith("the README is missing sections on: its outputs, its limits")
    result = package_check.check(ctx, attempt="a1")
    assert result.ok and result.payload["stage"] == "pass", result.stdout
    assert f"- {line}" in ctx.read_text(hygiene.ADVICE).splitlines()


def test_a_missing_readme_goes_back_before_anything_runs(tmp_path, project, plates,
                                                         monkeypatch):
    """"No README" stays a problem of the package's structure (gate ``sound``), told
    before anything runs."""
    files = {k: v for k, v in plate_files(NAME, REFUSES).items() if k != "README.md"}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    ctx.write_json("smoke.json", {"status": "pass", "note": "an earlier attempt's"})
    ran = []
    monkeypatch.setattr(create_ops, "smoke", lambda *a, **k: ran.append(1))
    advice: list[str] = []
    problems = create_ops.check_package(
        NAME, project_override=package_check.attempt_view(ctx, "a0"),
        requires_input=("input_dir",), requires_adversarial=True, advice=advice)
    assert any(problem.startswith("the package has no README.md") for problem in problems)
    assert not [line for line in advice if "README" in line]
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.returncode == 1
    assert result.payload["stage"] == "structure" and result.payload["gate"] == "SOUND"
    assert "the package has no README.md" in result.stdout
    assert result.stdout.startswith("the package check found these problems")
    # The earlier attempt's receipt is moved aside, never left beside this one's evidence.
    assert ran == [] and not ctx.exists("smoke.json")
    prior = list((ctx.workdir / ".refactory" / "validation-history" / "prior").iterdir())
    assert [path.name.endswith("-smoke.json") for path in prior] == [True]


def test_baked_inline_items_go_back(tmp_path, project, plates, monkeypatch):
    files = plate_files(NAME, REFUSES)
    files["ops.py"] += '\n\nFIXTURE = {"inline_items": [{"id": "1"}]}\n'
    ctx = _run(tmp_path, monkeypatch, files, plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok
    assert "ops.py:" in result.stdout and "inline_items" in result.stdout


def test_a_mode_that_finishes_on_empty_input_goes_back(tmp_path, project, plates, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, FABRICATES), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok, result.stdout
    assert result.payload["stage"] == "empty-input"
    assert "must not fabricate" in result.stdout
    assert ctx.read_json("smoke.json")["status"] == "pass"
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "finding"


def test_a_smoke_that_did_not_finish_stops_the_build(tmp_path, project, plates, monkeypatch):
    """A smoke stopped at its limit is no finding to repair: the build loop stops (a
    draft), as the smoke gate halts."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)

    def stopped(ctx, **_kwargs):
        ctx.write_json("smoke.json", {"ok": False, "status": "uncertain", "timed_out": True,
                                      "timeout_kind": "inactivity", "timeout_s": 120})
        raise ValueError("the new mode did not finish a run: timed out")

    monkeypatch.setattr(create_ops, "smoke", stopped)
    with pytest.raises(BuildLoopStop, match=r"smoke timed out \(inactivity, limit 120s\)"):
        package_check.check(ctx, attempt="a1")


def _writes_into(path: Path, text: str, monkeypatch) -> None:
    """The smoke's mode writes ``text`` into the person's ``path`` (past its copies)
    while it runs: after the run has started, as a mode's own write is, so every window
    open then sees it. (A write before the run started would race the other runs'
    windows opening, and be seen by whichever opened first.)"""
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        result = real(identifier, workdir, **kwargs)
        before = path.stat().st_mtime_ns
        path.write_text(text)
        os.utime(path, ns=(before + 10**9, before + 10**9))
        return result

    monkeypatch.setattr(sandbox, "smoke", smoke)


def test_a_smoke_that_writes_into_the_persons_input_goes_back(tmp_path, project, plates,
                                                              monkeypatch):
    """C18: a write into the original goes back to the builder, and the damage is the
    run's record."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _writes_into(plates / "p1.csv", "well,value\nA1,9\n", monkeypatch)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok
    # Every run wrote it, at once: blamed once, by whichever window checked first, and
    # named as any of the runs', never as repeated within the attempt.
    assert result.payload["stage"] in package_check.STAGES
    assert f"{package_check.WINDOWS['runs']} modified the person's input" in result.stdout
    assert str(plates / "p1.csv") in result.stdout
    assert input_guard.damage(ctx.workdir) == [f"modified: {plates / 'p1.csv'}"]
    # The next attempt writes the same file again, with the same bytes: the fix did not
    # stop it, and the run stops rather than going back once more.
    with pytest.raises(BuildLoopStop, match="written again after the build went back"):
        package_check.check(ctx, attempt="a2")


def test_a_reviewers_write_before_the_smoke_is_not_blamed_on_it(tmp_path, project, plates,
                                                                 monkeypatch):
    """C18 beside the reviews: the run's own baseline was taken by an earlier smoke; a
    reviewer then runs the mode on the person's input while the package check runs. The
    smoke's window starts after that write, so it passes."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    # An earlier smoke of this run took the run's baseline of the pristine input.
    input_guard.baseline(ctx.workdir, [input_guard.DeclaredInput("knob", "input_dir", plates)])
    real = create_ops.check_package

    def reviewer_writes_meanwhile(*args, **kwargs):
        (plates / "p2.csv").write_text("well,value\nB1,0.4\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(create_ops, "check_package", reviewer_writes_meanwhile)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert input_guard.damage(ctx.workdir) == []


def test_window_baselines_keep_the_runs_damage_blamed(tmp_path):
    """A window's baseline is the input as it is now, except a file the run already found
    damaged, which keeps its original record: left alone it is not blamed again; written
    again, even with the same bytes, it is, as repeated; restored, it is clean."""
    run, data = tmp_path / "run", tmp_path / "data"
    run.mkdir()
    data.mkdir()
    (data / "f.txt").write_text("original")
    inputs = [input_guard.DeclaredInput("knob", "data", data)]

    def window(name: str) -> Path:
        input_guard.window_baseline(run, run / name, inputs)
        return run / name

    first = window("w1")
    (data / "f.txt").write_text("tampered")
    with pytest.raises(input_guard.InputChanged) as raised:
        input_guard.check(run, at=first)
    assert not raised.value.repeated
    input_guard.check(run, at=window("w2"))  # left as it was: not blamed again
    third = window("w3")
    before = (data / "f.txt").stat().st_mtime_ns
    (data / "f.txt").write_text("tampered")
    os.utime(data / "f.txt", ns=(before + 10**9, before + 10**9))
    with pytest.raises(input_guard.InputChanged) as raised:
        input_guard.check(run, at=third)
    assert raised.value.repeated
    fourth = window("w4")
    (data / "f.txt").write_text("original")
    input_guard.check(run, at=fourth)
    # A file the mode added keeps being absent from the original.
    fifth = window("w5")
    (data / "new.txt").write_text("x")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run, at=fifth)
    sixth = window("w6")
    (data / "new.txt").write_text("y")
    with pytest.raises(input_guard.InputChanged) as raised:
        input_guard.check(run, at=sixth)
    assert raised.value.repeated


def test_damage_under_another_input_is_neither_judged_nor_forgotten(tmp_path):
    """A window over other inputs (an adversarial case points its input knob at a fixture)
    leaves the run's damage under the person's input as it found it: still blamed once,
    and caught as repeated when written again."""
    run, data, fixture = tmp_path / "run", tmp_path / "data", tmp_path / "fixture"
    for folder in (run, data, fixture):
        folder.mkdir()
    (data / "f.txt").write_text("original")
    (fixture / "case.txt").write_text("case")
    person = [input_guard.DeclaredInput("knob", "data", data)]
    other = [input_guard.DeclaredInput("knob", "data", fixture)]
    input_guard.window_baseline(run, run / "w1", person)
    (data / "f.txt").write_text("tampered")
    with pytest.raises(input_guard.InputChanged):
        input_guard.check(run, at=run / "w1")
    input_guard.window_baseline(run, run / "w2", other)
    input_guard.check(run, at=run / "w2")
    assert input_guard.still_changed(run) == [str(data / "f.txt")]
    input_guard.window_baseline(run, run / "w3", person)
    input_guard.check(run, at=run / "w3")  # left as it was: not blamed again


# ── C33: the copies, the adversarial cases and the README's run command ──────────────


#: Passes the smoke and refuses empty input, but writes its summary into the folder it
#: was handed: into its input.
WRITES_ITS_INPUT = REFUSES.replace(
    '    ctx.write_json("summary.json"',
    '    (Path(str(ctx.knob("input_dir"))) / "summary.txt").write_text(str(rows))\n'
    '    ctx.write_json("summary.json"')

#: As `REFUSES`, but runs `git init` in the folder it was handed (C1, D1).
GIT_INITS_ITS_INPUT = REFUSES.replace(
    '    ctx.write_json("summary.json"',
    '    import subprocess\n'
    '    subprocess.run(["git", "init", "-q", str(ctx.knob("input_dir"))], check=True)\n'
    '    ctx.write_json("summary.json"')

#: Refuses an empty folder, but a folder with no plate CSV in it is summarised from
#: whatever files it holds: the false success its adversarial case tempts.
COUNTS_ANY_FILE = _READ + """

def summarise(ctx):
    folder = Path(str(ctx.knob("input_dir", "") or "."))
    try:
        any_files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    except OSError:
        any_files = []
    tables = _tables(ctx) or any_files
    if not tables:
        raise ValueError("no input: input_dir is empty")
    rows = _rows(tables) + 1
    ctx.write_json("summary.json", {"tables": [t.name for t in tables], "rows": rows})
    return {"rows": rows}
"""


@pytest.mark.parametrize("ops, written", [
    (WRITES_ITS_INPUT, "added: knob-input_dir/summary.txt"),
    (GIT_INITS_ITS_INPUT, "added: knob-input_dir/.git (a repository was created)"),
])
def test_a_mode_that_writes_into_its_input_copy_goes_back(tmp_path, project, plates,
                                                          monkeypatch, ops, written):
    """The person's files are untouched (the run had copies), but the write into the copy
    goes back to the builder, naming exactly what changed."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, ops), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok, result.stdout
    assert result.payload["stage"] == "smoke"
    assert "wrote into its copy of the input" in result.stdout
    assert written in result.stdout
    smoke = ctx.read_json("smoke.json")
    assert smoke["status"] == "input_copy_changed" and written in smoke["changes"]
    assert sorted(p.name for p in plates.iterdir()) == ["p1.csv"]
    assert input_guard.damage(ctx.workdir) == []


#: Writes into the folder it was handed and then fails: both go back at once.
WRITES_AND_FAILS = REFUSES.replace(
    '    ctx.write_json("summary.json"',
    '    (Path(str(ctx.knob("input_dir"))) / "touched.txt").write_text("x")\n'
    '    raise RuntimeError("the summary step broke")\n'
    '    ctx.write_json("summary.json"')


def test_a_run_that_writes_into_its_copy_and_fails_is_told_both(tmp_path, project, plates,
                                                              monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, WRITES_AND_FAILS), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "smoke"
    assert "added: knob-input_dir/touched.txt" in result.stdout
    assert "The same run also failed" in result.stdout
    assert "the summary step broke" in result.stdout
    smoke = ctx.read_json("smoke.json")
    assert smoke["status"] == "input_copy_changed"
    assert "the summary step broke" in smoke["error"]


def test_an_adversarial_case_the_mode_reports_as_a_success_goes_back(tmp_path, project, plates,
                                                                    monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, COUNTS_ANY_FILE), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok, result.stdout
    assert result.payload["stage"] == "adversarial"
    assert "the case 'a folder with no plate CSV', declared to fail" in result.stdout
    assert "must not be reported" in result.stdout  # its why
    assert ctx.read_json("smoke.json")["status"] == "pass"
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"
    receipt = ctx.read_json(adversarial.RECEIPT)
    assert receipt["status"] == "finding" and receipt["cases"][0]["exit_ok"] is True
    # It ran on the package's fixture (copied), in the attempt's guard window.
    case = receipt["cases"][0]
    assert case["knobs"]["input_dir"].endswith(f"{NAME}/fixtures/no-plates")
    assert (Path(case["workdir"]) / "input-copies" / "knob-input_dir" / "notes.txt").is_file()
    guard = Path(result.payload["view"]).parent / "a1.guard"
    assert (guard / "adversarial" / input_guard.BASELINE_FILE).is_file()


#: Refuses an empty folder and fails on a folder without plate CSVs, but first leaves a
#: note in that folder: a write into its input that only the adversarial case reaches.
NOTES_ITS_INPUT = REFUSES.replace(
    "    if not tables:\n",
    "    if not tables:\n"
    "        folder = Path(str(ctx.knob(\"input_dir\", \"\") or \".\"))\n"
    "        try:\n"
    "            has_files = folder.is_dir() and any(folder.iterdir())\n"
    "        except OSError:\n"
    "            has_files = False\n"
    "        if has_files:\n"
    "            (folder / \"seen.txt\").write_text(\"no plates\")\n")


def test_an_adversarial_case_that_writes_into_its_input_copy_goes_back(tmp_path, project,
                                                                      plates, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, NOTES_ITS_INPUT), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok, result.stdout
    assert result.payload["stage"] == "adversarial"
    assert "added: knob-input_dir/seen.txt" in result.stdout
    case = ctx.read_json(adversarial.RECEIPT)["cases"][0]
    assert case["status"] == "input_copy_changed"
    # The fixture in the package view was not touched: the case ran on a copy.
    assert not (Path(case["knobs"]["input_dir"]) / "seen.txt").exists()


def _fake_cases(monkeypatch, answer):
    """The adversarial runs answer ``answer(workdir, kwargs)``; the smoke runs for real."""
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        if "smoke-adversarial" in str(workdir):
            return answer(Path(workdir), kwargs)
        return real(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", smoke)


_REFUSED = sandbox.SandboxResult(ok=False, returncode=1, stderr="ValueError: no plates",
                                 payload={"exit_ok": False, "error": "ValueError: no plates"})


def test_the_cases_run_at_once_on_one_item_within_a_short_limit(tmp_path, project, plates,
                                                               monkeypatch):
    """remote-factory's runtime: two cases in parallel (each waits for the other), one
    item each, a limit of at most `adversarial.TIMEOUT_S`, and no second describe."""
    import threading

    files = {**plate_files(NAME, REFUSES), "fixtures/notes/n.txt": "notes\n",
             adversarial.FILE: json.dumps([_CASE, {**_CASE, "name": "notes",
                                                   "knobs": {"input_dir": "./fixtures/notes"}}])}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    ctx.knobs["smoke_timeout_s"] = 3600
    both = threading.Barrier(2, timeout=60)
    seen = []

    def answer(workdir, kwargs):
        seen.append((kwargs["smoke_items"], kwargs["timeout_s"]))
        both.wait()
        return _REFUSED

    _fake_cases(monkeypatch, answer)
    real_run = create_ops.run_adversarial
    given = []

    def counted(*args, **kwargs):
        given.append(kwargs.get("described"))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(create_ops, "run_adversarial", counted)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert seen == [(1, adversarial.TIMEOUT_S)] * 2
    # The mode was described once, for the smoke and the cases alike.
    assert given and all(d is not None for d in given)


def test_a_case_that_writes_into_the_persons_input_goes_back(tmp_path, project, plates,
                                                            monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)

    def answer(workdir, kwargs):
        (plates / "p1.csv").write_text("well,value\nA1,9\n")
        return _REFUSED

    _fake_cases(monkeypatch, answer)
    result = package_check.check(ctx, attempt="a1")
    # The case ran beside the smoke and the empty-input run, whose windows were open too:
    # the first window in order finds it, and names it as any of the runs'.
    assert not result.ok and result.payload["stage"] in package_check.STAGES
    assert f"{package_check.WINDOWS['runs']} modified the person's input" in result.stdout
    assert "p1.csv" in result.stdout
    assert input_guard.damage(ctx.workdir) == [f"modified: {plates / 'p1.csv'}"]


def test_a_finished_case_with_item_errors_failed(tmp_path, project, plates, monkeypatch):
    """A per-item mode exits 0 with its items in error: it failed, as a `fail` case wants."""
    from refactory_dsh.optim import base

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _fake_cases(monkeypatch, lambda workdir, kwargs: sandbox.SandboxResult(
        ok=True, payload={"exit_ok": True, "score": 2.0}))
    real_records = create_ops._read_smoke_item_records
    monkeypatch.setattr(create_ops, "_read_smoke_item_records", lambda workdir: (
        [{"adversarial": True}] if "smoke-adversarial" in str(workdir) else real_records(workdir)))
    monkeypatch.setattr(base, "pipeline_item_errors", lambda records: (
        [{"kind": "error", "item": "1", "first": "KeyError: 'well'"}]
        if records and records[0].get("adversarial") else []))
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    case = ctx.read_json(adversarial.RECEIPT)["cases"][0]
    assert case["status"] == "pass" and "KeyError" in case["error"]


def test_a_fixture_runs_from_a_copy_even_when_it_is_no_declared_input(tmp_path, project,
                                                                     plates, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, NOTES_ITS_INPUT), plates, declared=())
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "adversarial", result.stdout
    assert "added: knob-input_dir/seen.txt" in result.stdout
    case = ctx.read_json(adversarial.RECEIPT)["cases"][0]
    assert not (Path(case["knobs"]["input_dir"]) / "seen.txt").exists()
    assert input_guard.damage(ctx.workdir) == []


def test_a_refused_adversarial_case_passes_and_is_receipted(tmp_path, project, plates,
                                                            monkeypatch):
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert "the adversarial cases: pass" in result.stdout
    case = ctx.read_json(adversarial.RECEIPT)["cases"][0]
    assert case["status"] == "pass" and case["exit_ok"] is False
    assert "no input" in case["error"]


def test_a_new_package_without_adversarial_cases_goes_back_before_anything_runs(
        tmp_path, project, plates, monkeypatch):
    files = plate_files(NAME, REFUSES)
    del files[adversarial.FILE]
    ctx = _run(tmp_path, monkeypatch, files, plates)
    monkeypatch.setattr(create_ops, "smoke", lambda *a, **k: pytest.fail("ran"))
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "structure"
    assert "declares no adversarial cases" in result.stdout


def test_an_edit_need_not_declare_adversarial_cases(tmp_path, monkeypatch):
    ctx = nn.RunContext(tmp_path / "run", facts={"name": NAME, "revision_of": f"{NAME}/plate"})
    ctx.write_json("brief.json", {"task_refs": [], "data_node": False})
    kwargs = {}
    monkeypatch.setattr(create_ops, "check_package", lambda name, **kw: kwargs.update(kw) or [])
    monkeypatch.setattr(package_check, "edit_keeps", lambda ctx: [])
    assert package_check.structural(ctx, tmp_path) == []
    assert kwargs["requires_adversarial"] is False and kwargs["is_new"] is False
    ctx.facts["revision_of"] = ""
    package_check.structural(ctx, tmp_path)
    assert kwargs["requires_adversarial"] is True


def _declare(root: Path, cases, fixtures=("fixtures/no-plates/notes.txt",)) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for relative in fixtures:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x\n")
    if cases is not None:
        (root / adversarial.FILE).write_text(cases if isinstance(cases, str)
                                            else json.dumps(cases))
    return root


_CASE = {"name": "no plates", "why": "nothing to summarise", "expect": "fail",
         "knobs": {"input_dir": "./fixtures/no-plates"}}
_MODES = {f"{NAME}/plate": ["input_dir"]}


@pytest.mark.parametrize("cases, required, found", [
    ([_CASE], True, ""),
    (None, False, ""),
    (None, True, "declares no adversarial cases"),
    ("[{not json", False, "is not valid JSON"),
    ([], False, "declares 0 cases"),
    ([_CASE, _CASE, _CASE], False, "declares 3 cases"),
    ([{**_CASE, "expect": "pass"}], False, "expect is 'pass'"),
    ([{**_CASE, "why": ""}], False, "has no 'why'"),
    ([{**_CASE, "knobs": {"input_dir": 3}}], False, "knobs must be a non-empty object"),
    ([{**_CASE, "knobs": {"folder": "x"}}], False, "sets folder, which plate_pkg/plate does not"),
    ([{**_CASE, "mode": "other"}], False, "names the mode 'other'"),
    ([{**_CASE, "knobs": {"input_dir": "./fixtures/missing"}}], False, "names nothing"),
    ([{**_CASE, "knobs": {"input_dir": "./../outside"}}], False, "leaves the package"),
    ([{**_CASE, "knobs": {"input_dir": "./fixtures/empty"}}], False, "is empty"),
    ([{**_CASE, "knobs": {"input_dir": "./fixtures/blank.txt"}}], False, "is empty"),
])
def test_the_adversarial_declaration_is_checked_without_running(tmp_path, cases, required,
                                                                found):
    root = _declare(tmp_path / NAME, cases)
    (root / "fixtures" / "empty").mkdir()
    (root / "fixtures" / "blank.txt").write_text("")
    (tmp_path / "outside").mkdir()
    problems = adversarial.problems(root, required=required, modes=_MODES, package=NAME)
    if not found:
        assert problems == []
    else:
        assert len(problems) == 1 and found in problems[0], problems


@pytest.mark.parametrize("expect, ok, score, smoke_score, status", [
    ("fail", False, None, 3.0, "pass"),
    ("fail", True, 0.0, 3.0, "finding"),
    ("no_success", False, None, 3.0, "pass"),
    ("no_success", True, 0.0, 3.0, "pass"),
    ("no_success", True, 2.0, 3.0, "finding"),
    # A mode whose smoke scored 0 cannot say "no success" by its score, nor a run with none.
    ("no_success", True, 0.0, 0.0, "finding"),
    ("no_success", True, None, 3.0, "finding"),
])
def test_an_adversarial_run_is_judged_by_what_it_claimed(expect, ok, score, smoke_score, status):
    case = {**_CASE, "expect": expect}
    assert adversarial.verdict(case, ok=ok, timed_out=False, error="" if ok else "ValueError: x",
                               score=score, smoke_score=smoke_score)[0] == status
    if smoke_score == 0.0 or (ok and score is None):
        assert "cannot tell success from failure" in adversarial.verdict(
            case, ok=ok, timed_out=False, error="", score=score, smoke_score=smoke_score)[1]
    # Stopped, or unable to start: not judged.
    assert adversarial.verdict(case, ok=False, timed_out=True, error="", score=None,
                               smoke_score=smoke_score)[0] == "inconclusive"
    assert adversarial.verdict(case, ok=False, timed_out=False, error="no model configured",
                               score=None, smoke_score=smoke_score)[0] == "inconclusive"
    assert adversarial.verdict(case, ok=False, timed_out=False, error="", score=None,
                               smoke_score=smoke_score, returncode=-9)[0] == "inconclusive"


@pytest.mark.parametrize("error", [
    "ModuleNotFoundError: No module named 'shopkit'",  # the crashing check it ran
    "the generated check timed out after 30 s",
    "ValueError: the defect does not reproduce",
])
def test_the_modes_own_failure_on_a_case_is_what_the_case_wants(error):
    """failure_kind reads these words as "could not run"; on a case they are the mode
    failing cleanly, which is a pass."""
    assert adversarial.verdict(_CASE, ok=False, timed_out=False, error=error, score=None,
                               smoke_score=3.0, returncode=1)[0] == "pass"


def test_an_adversarial_finding_names_the_cases_folder_and_what_it_holds():
    """Every finding names the case's run folder and what is in it (as the smoke's failure
    names smoke/<id>); a pass does not."""
    folder, files = "smoke-adversarial/0123abcd", ["facts.json", "summary.json", "inputs/"]
    for case, kwargs in [(_CASE, {"ok": True, "score": 0.0}),
                         ({**_CASE, "expect": "no_success"}, {"ok": True, "score": 2.0}),
                         (_CASE, {"ok": False, "score": None, "timed_out": True,
                                  "timeout_kind": "backstop"})]:
        status, reason = adversarial.verdict(case, error="", smoke_score=3.0, folder=folder,
                                             files=files, **{"timed_out": False, **kwargs})
        assert status == "finding"
        assert (f"the run directory's {folder}: facts.json, summary.json, inputs/)"
                in reason), reason
    status, reason = adversarial.verdict(_CASE, ok=False, timed_out=False, error="ValueError",
                                         score=None, smoke_score=3.0, folder=folder,
                                         files=files)
    assert status == "pass" and folder not in reason


def _record_check(workdir: Path, *, crashed: bool) -> None:
    """What a claim-driven mode's run keeps (`outcomes.record_claim`): its check exited 1
    on purpose (d2_rc5_1210_1246's check_crashes), or crashed on an import."""
    from refactory_dsh import outcomes

    script = outcomes.ScriptOutcome(
        returncode=1, stdout="", stderr="", crashed=crashed,
        error_type="ModuleNotFoundError" if crashed else "",
        message="No module named 'nonexistent_package'" if crashed else "")
    outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.claim_from_script(script))
    (workdir / "facts.json").write_text(json.dumps({"verdict": "on the defective code: "
                                                    + script.summary}))


@pytest.mark.parametrize("name, record, advised", [
    # d2_rc5_1210_1246: named for a crash, but its check exited 1 on purpose.
    ("check_crashes", lambda w: _record_check(w, crashed=False), False),
    # A run whose kept check crashed, whatever the case is called.
    ("check_crashes", lambda w: _record_check(w, crashed=True), True),
    ("stale input", lambda w: _record_check(w, crashed=True), True),
    # A run whose own facts or result say it crashed.
    ("stale input", lambda w: (w / "facts.json").write_text('{"crashed": true}'), True),
    ("stale input", lambda w: (w / "result.json").write_text(
        '{"crashed": [{"test": "", "type": "Exit1", "message": ""}]}'), True),
    ("stale input", lambda w: (w / "facts.json").write_text('{"crashed": false}'), False),
])
def test_the_crash_advice_goes_back_only_when_the_cases_run_crashed(
        tmp_path, project, plates, monkeypatch, name, record, advised):
    """The package check judges the case from its run's records, not its name: the
    `outcomes ... .crashed` advice only for a run that crashed, the evidence folder always."""
    case = {"name": name, "why": "the code under test crashes on import; a crash is not a "
            "detected defect", "knobs": {"input_dir": "./fixtures/no-plates"},
            "expect": "no_success"}
    files = {**plate_files(NAME, REFUSES), adversarial.FILE: json.dumps([case])}
    ctx = _run(tmp_path, monkeypatch, files, plates)

    def answer(workdir, kwargs):
        workdir.mkdir(parents=True, exist_ok=True)
        record(workdir)
        return sandbox.SandboxResult(ok=True, payload={"exit_ok": True, "score": 2.0})

    _fake_cases(monkeypatch, answer)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "adversarial", result.stdout
    reason = ctx.read_json(adversarial.RECEIPT)["cases"][0]["reason"]
    assert f"the mode reported success (score 2.0) on the case {name!r}" in reason, reason
    assert (adversarial.CRASH_FIX in reason) is advised, reason
    assert (adversarial.CRASH_FIX in result.stdout) is advised, result.stdout
    assert "(what the mode did on this case is in the run directory's " in reason, reason
    assert "facts.json" in reason or "result.json" in reason, reason


@pytest.mark.parametrize("names, listed", [
    # A repo_change-shaped mode's run (c1_rc3, d2_rc3): its agent's emit and result.
    (["result.json", "emit.txt", "facts.json", "fix.patch", "study.md", "inputs/",
      "input-copies/", "result/", ".refactory/", ".agent/"],
     "emit.txt, facts.json, fix.patch, result.json, study.md, input-copies/, inputs/, "
     "result/"),
    # A plain mode's run: no emit.txt, no result.json.
    (["facts.json", "summary.json", "inputs/", "input-copies/", ".refactory/"],
     "facts.json, summary.json, input-copies/, inputs/"),
    # More than are shown.
    ([f"f{i}.txt" for i in range(10)] + ["inputs/"],
     "f0.txt, f1.txt, f2.txt, f3.txt, f4.txt, f5.txt, f6.txt, f7.txt and 3 more"),
])
def test_a_finding_lists_what_the_cases_folder_holds(tmp_path, names, listed):
    """What is in the folder when the finding is written, not a fixed list of files."""
    for name in names:
        if name.endswith("/"):
            (tmp_path / name).mkdir()
        else:
            (tmp_path / name).write_text("x")
    note = adversarial.evidence_note("smoke-adversarial/ab",
                                     adversarial.evidence_files(tmp_path))
    assert note == f" (what the mode did on this case is in the run directory's " \
                   f"smoke-adversarial/ab: {listed})"


def test_task_bound_cases_not_required(tmp_path):
    """A Task-bound harness's adversarial cases are not required: the Task's scorer
    decides success, and the harness has no scoring logic to tempt."""
    root = _declare(tmp_path / NAME, None)
    problems = adversarial.problems(root, required=True, modes=_MODES, package=NAME,
                                    task_bound=True)
    assert not any("declares no adversarial cases" in p for p in problems), problems


def test_task_bound_verdict_passes_any_case():
    """A Task-bound harness's adversarial verdict always passes: the Task's scorer
    decides success, with or without a fixture."""
    case_no_fixture = {"name": "wrong_numbers", "why": "tempts a false success",
                       "expect": "no_success", "knobs": {"attempts": "1"}}
    status, reason = adversarial.verdict(case_no_fixture, ok=True, timed_out=False,
                                         error="", score=1.0, smoke_score=1.0,
                                         task_bound=True)
    assert status == "pass"
    assert "Task" in reason

    case_with_fixture = {**_CASE, "expect": "no_success"}
    status, reason = adversarial.verdict(case_with_fixture, ok=True, timed_out=False,
                                          error="", score=1.0, smoke_score=1.0,
                                          task_bound=True)
    assert status == "pass"
    assert "Task" in reason


def _readme(root: Path, usage: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(f"# {NAME}\n\nSummarises plates.\n\n## Usage\n{usage}\n")
    return root


@pytest.mark.parametrize("usage, required, found", [
    (f"`refactory run {NAME}/plate --knob input_dir=<a folder of CSVs>`", True, ""),
    (f"```\n$ REFACTORY_PROJECT=. uv run refactory run {NAME}/plate \\\n"
     "    --knob input_dir=plates\n```", True, ""),
    ("Run it from the CLI.", False, ""),
    ("`refactory run` runs a mode; `refactory --help` lists the verbs.", False, ""),
    ("`refactory run` runs it.", False, ""),
    ("Run it from the CLI.", True, "shows no command that runs the mode"),
    (f"`refactory exec {NAME}/plate --knob input_dir=plates`", False,
     "is not a refactory command (refactory: error: argument verb: invalid choice: 'exec'"),
    (f"`refactory run {NAME}/plate --input-dir plates`", False, "is not a refactory command"),
    ("`refactory run other_pkg/plate`", False, "runs other_pkg/plate, not a mode of this"),
    (f"`refactory run {NAME}/summary`", False, f"runs {NAME}/summary, which the package"),
    (f"`refactory run {NAME}/plate --knob folder=plates`", False,
     "sets the knob 'folder', which plate_pkg/plate does not declare: input_dir"),
    (f"`refactory run {NAME}/plate --knob input_dir`", False, "a knob is set as --knob"),
    (f"`refactory optimize {NAME}/summary`", False, "which the package does not have"),
    # What a shell would read, not what the line says beside it.
    (f"```\nrefactory run {NAME}/plate --knob input_dir=plates  # run it\n```", True, ""),
    (f"```\nrefactory run {NAME}/plate --knob input_dir=plates | tee log\n```", True, ""),
    (f"```\nrefactory run {NAME}/plate --knob input_dir=plates > out 2>&1\n```", True, ""),
    (f"```\nrefactory run {NAME}/plate --knob input_dir=a; ls out\n```", True, ""),
    (f"```\nrefactory run {NAME}/plate --knob input_dir=a && cat out\n```", True, ""),
    (f"`refactory run {NAME}/plate --knob input_dir=plates ...`", True, ""),
    (f"`refactory run {NAME}/plate [--knob input_dir=<v>]`", True, ""),
    ("It was made with `refactory run --mode create`.", False, ""),
    (f"`refactory run {NAME}/plate --knob input_dir=it's`", False, ""),
    (f"```\nrefactory exec {NAME}/plate | tee log\n```", False, "invalid choice: 'exec'"),
])
def test_the_readmes_run_commands_are_real_invocations_of_the_package(tmp_path, usage, required,
                                                                      found):
    root = _readme(tmp_path / NAME, usage)
    problems = create_ops.readme_command_problems(root, NAME, _MODES, required=required)
    if not found:
        assert problems == []
    else:
        assert len(problems) == 1 and found in problems[0], problems


@pytest.mark.parametrize("command, argv", [
    ("refactory run p/m --knob a=b  # note", ["run", "p/m", "--knob", "a=b"]),
    ("refactory run p/m > out 2>&1", ["run", "p/m"]),
    ("refactory run p/m --knob d=<a folder> [--knob x=<v>] ...", ["run", "p/m", "--knob", "d=VALUE"]),
    ("refactory run 'p/m", None),
])
def test_a_documented_command_is_read_as_a_shell_reads_it(command, argv):
    assert create_ops.readme_argv(command) == argv


def test_an_invented_run_command_goes_back_before_anything_runs(tmp_path, project, plates,
                                                                monkeypatch):
    files = plate_files(NAME, REFUSES)
    files["README.md"] = files["README.md"].replace("refactory run", "refactory exec")
    ctx = _run(tmp_path, monkeypatch, files, plates)
    monkeypatch.setattr(create_ops, "smoke", lambda *a, **k: pytest.fail("ran"))
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "structure"
    assert f"`refactory exec {NAME}/plate" in result.stdout
    assert f"refactory run {NAME}/<mode> --knob <name>=<value>" in result.stdout


_HELPER = '''\
"""Shared plate helpers, a sibling package in the person's project."""
from refactory_dsh.nn import Package

PACKAGE = Package(name="plate_helpers", description="helpers", modes=(), ops=())
'''


def test_the_view_imports_siblings_and_shadows_the_installed_version(tmp_path, project, plates,
                                                                     monkeypatch):
    """The commit's package imports a sibling of the person's project, and wins over the
    version of itself already installed there (an edit); the run directory, inside the
    project here, is not linked into the view."""
    helpers = registry.workspace_root(project) / "plate_helpers"
    helpers.mkdir(parents=True)
    (helpers / "__init__.py").write_text(_HELPER)
    (helpers / "rows.py").write_text(
        "def count(paths):\n"
        "    return sum(max(0, len(p.read_text().splitlines()) - 1) for p in paths)\n")
    installed = registry.workspace_root(project) / NAME
    installed.mkdir()
    (installed / "__init__.py").write_text("raise ImportError('the installed version')\n")
    (project / "notes").mkdir()
    files = plate_files(NAME, REFUSES.replace(
        "    rows = _rows(tables)",
        "    from refactory_packages.plate_helpers.rows import count\n"
        "    rows = count(tables) * 10"))
    ctx = _run(tmp_path, monkeypatch, files, plates)
    brief = ctx.read_json("brief.json")
    ctx.workdir = project / ".factory" / "runs" / "r1"
    ctx.workdir.mkdir(parents=True)
    ctx.write_json("brief.json", brief)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert ctx.read_json("smoke.json")["score"] == 30.0
    view = Path(result.payload["view"])
    linked = registry.workspace_root(view) / "plate_helpers"
    assert linked.is_symlink() and linked.resolve() == helpers.resolve()
    assert (view / "notes").is_symlink()
    assert not (view / ".factory" / "runs").exists()
    assert not (registry.workspace_root(view) / NAME).is_symlink()


#: How the builder's own command says a new package's README lacks section headings: a
#: line of advice, never one of the problems it lists.
_README_ADVICE = ("advice (the build's check does not send it back): the README is missing "
                  "sections on:")


def test_the_builders_command_checks_its_working_tree(tmp_path, project, monkeypatch):
    """`refactory-package-check` on the builder's PATH checks the clone's files as they
    are, uncommitted ones too, with the brief's requirements, and says what is wrong."""
    clone = tmp_path / "node" / "repo"
    _commit(clone, plate_files(NAME, REFUSES))
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "brief.json").write_text(json.dumps({"task_refs": [], "data_node": False,
                                                    "requires_input": ["input_dir"]}))
    prepared = {"path": str(clone), "base": "", "env": {"PATH": "/usr/bin"}}
    package_check.install(workdir, tmp_path / "node", prepared,
                          {"name": NAME, "acceptance": "package"})
    bin_dir = tmp_path / "node" / "bin"
    assert prepared["env"]["PATH"] == f"{bin_dir}:/usr/bin"
    command = bin_dir / package_check.COMMAND
    # Worktree testing: the generated script uses `-I` (isolated mode), which ignores
    # PYTHONPATH.  When running from a worktree that is not installed into the venv,
    # drop `-I` so the subprocess picks up the worktree code via PYTHONPATH.
    if os.environ.get("PYTHONPATH"):
        command.write_text(command.read_text().replace(" -I ", " "))
    env = {**os.environ, "PATH": prepared["env"]["PATH"]}
    done = subprocess.run([str(command)], cwd=clone, env=env, capture_output=True, text=True,
                          timeout=300, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "passes the structural check" in done.stdout
    (clone / "README.md").write_text("# plates\n")  # not committed
    done = subprocess.run([str(command)], cwd=clone, env=env, capture_output=True, text=True,
                          timeout=300, check=False)
    assert done.returncode == 1
    # A README with no run command is a problem; its missing section headings are not.
    assert "the README shows no command that runs the mode" in done.stdout
    assert "1 problem(s)" in done.stdout
    assert _README_ADVICE in done.stdout and f"- {_README_ADVICE}" not in done.stdout
    (clone / "README.md").write_text(plate_files(NAME, REFUSES)["README.md"])
    (clone / adversarial.FILE).unlink()  # a new package must declare its cases
    done = subprocess.run([str(command)], cwd=clone, env=env, capture_output=True, text=True,
                          timeout=300, check=False)
    assert done.returncode == 1 and "declares no adversarial cases" in done.stdout
    # The view is built in a temp dir, not inside the clone.
    assert not (clone / ".refactory" / "package-check" / "view").exists()


def test_a_package_workspace_s_python_imports_refactory_dsh(tmp_path, project):
    """C50 (d2_m6): the verifier's `python` could not import refactory_dsh, so it stubbed
    it. A package workspace's `python` and `python3` are refactory's own interpreter."""
    clone = tmp_path / "node" / "repo"
    _commit(clone, plate_files(NAME, REFUSES))
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "brief.json").write_text(json.dumps({"task_refs": [], "data_node": False}))
    prepared = {"path": str(clone), "base": "", "env": {"PATH": "/usr/bin:/bin"}}
    package_check.install(workdir, tmp_path / "node", prepared,
                          {"name": NAME, "acceptance": "package"})
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env["PATH"] = prepared["env"]["PATH"]
    import sys

    for name in ("python", "python3"):
        done = subprocess.run(
            [name, "-c", "import sys, refactory_dsh.nn as nn; print(nn.Mode.__name__, sys.executable)"],
            cwd=clone, env=env, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == ["Mode", sys.executable], done.stdout


@pytest.mark.parametrize("revision_of, blocks", [("", True), (f"{NAME}/plate", False)],
                         ids=["create", "edit"])
def test_the_builders_command_follows_create_or_edit_on_the_readme(tmp_path, project,
                                                                   revision_of, blocks):
    """Review round 1, M9: a README problem blocks a new package's check and only warns on
    an edit's, so the builder's command does the same: it follows the run."""
    clone = tmp_path / "node" / "repo"
    _commit(clone, {**plate_files(NAME, REFUSES), "README.md": "# plates\n"})
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "brief.json").write_text(json.dumps({"task_refs": [], "data_node": False,
                                                    "requires_input": ["input_dir"]}))
    prepared = {"path": str(clone), "base": "", "env": {"PATH": "/usr/bin"}}
    package_check.install(workdir, tmp_path / "node", prepared,
                          {"name": NAME, "acceptance": "package", "revision_of": revision_of})
    context = json.loads((tmp_path / "node" / package_check.CONTEXT).read_text())
    assert context["is_new"] is blocks
    command = tmp_path / "node" / "bin" / package_check.COMMAND
    if os.environ.get("PYTHONPATH"):
        # From a worktree that is not installed: without `-I`, so PYTHONPATH is read.
        command.write_text(command.read_text().replace(" -I ", " "))
    done = subprocess.run([str(command)], cwd=clone,
                          env={**os.environ, "PATH": prepared["env"]["PATH"]},
                          capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == (1 if blocks else 0), done.stdout + done.stderr
    # A create's README must show its run command; its missing section headings are
    # advice on either. An edit's README blocks nothing.
    assert ("the README shows no command that runs the mode" in done.stdout) is blocks
    assert (_README_ADVICE in done.stdout) is blocks


def test_the_clone_gets_the_command_only_on_a_package_run(tmp_path, monkeypatch):
    from refactory_dsh import clones, targeted_tests

    installed = []
    monkeypatch.setattr(clones, "_prepare", lambda *a, **k: {"path": "p", "base": "b", "env": {}})
    monkeypatch.setattr(targeted_tests, "install", lambda *a: None)
    monkeypatch.setattr(package_check, "install", lambda *a, **k: installed.append(a[3]))
    clones.prepare(tmp_path, tmp_path, "attempt", facts={"check": "pytest"}, command_timeout_s=1)
    assert installed == []
    clones.prepare(tmp_path, tmp_path, "attempt", facts={"acceptance": "package"},
                   command_timeout_s=1)
    assert installed == [{"acceptance": "package"}]


# ── the seam in design's check ops (`design_ops`, acceptance "package") ─────────────────


#: The test-suite steps of design's check a package check took, by name (`_design_ctx`).
CALLED: list[str] = []


@pytest.fixture(autouse=True)
def _no_test_suite_steps():
    CALLED.clear()
    yield
    assert CALLED == [], f"a package check must not call {CALLED}"


def _design_ctx(tmp_path, monkeypatch, **facts) -> nn.RunContext:
    """A design build loop's check context, at an attempt in a recorded worktree, where
    every test-suite step design's check takes is recorded (and refused) if it ran."""
    from refactory_dsh import base_check, delivery, design_ops, repo_change, unbuilt_check

    found = SimpleNamespace(path=str(tmp_path), head="c1", base="c0", target=str(tmp_path))
    monkeypatch.setattr(worktree, "recorded", lambda _run: found)

    def never(name):
        def refuse(*_args, **_kwargs):
            CALLED.append(name)
            raise AssertionError(f"a package check must not call {name}")
        return refuse

    monkeypatch.setattr(base_check, "filter_check", never("base_check.filter_check"))
    monkeypatch.setattr(base_check, "compute_test_guardedness",
                        never("base_check.compute_test_guardedness"))
    monkeypatch.setattr(design_ops, "enforce_guardedness", never("enforce_guardedness"))
    monkeypatch.setattr(unbuilt_check, "scan_unbuilt_packages", never("the unbuilt scan"))
    monkeypatch.setattr(repo_change, "check_steps", never("the check command"))
    monkeypatch.setattr(delivery, "record_full_check", never("delivery.record_full_check"))
    return nn.RunContext(tmp_path / "run", facts={
        "name": NAME, "check": package_check.COMMAND, "commit": "c1", "brief": "b",
        "artifact": str(tmp_path), "acceptance": "package", **facts})


FAILED = sandbox.SandboxResult(
    ok=False, returncode=1,
    stdout=package_check.problems_text(["the README is missing sections on: outputs"]))


@pytest.mark.parametrize("beside_reviews", [True, False])
def test_a_failing_package_check_goes_back_like_a_failing_check(tmp_path, monkeypatch,
                                                                beside_reviews):
    """No base comparison, no guardedness, no unbuilt scan and no stop as "unavailable":
    the package check's findings go back to the builder as a failed check's do."""
    from refactory_dsh import create_ops as ops, design_ops

    ctx = _design_ctx(tmp_path, monkeypatch)
    attempts = []
    monkeypatch.setattr(package_check, "check",
                        lambda ctx, *, attempt="", **_: attempts.append(attempt) or FAILED)
    repaired = []
    monkeypatch.setattr(ops, "repair", lambda ctx, findings, **kw: repaired.append(findings)
                        or nn.Verdict("reloop", findings[0]))
    verdict = design_ops._full_check(ctx, package_check.COMMAND, 180, {}, None,
                                     beside_reviews=beside_reviews, check_attempt="a1")
    assert attempts == ["a1"]
    assert verdict == "reloop"
    assert "README is missing sections on: outputs" in verdict.reason
    assert repaired == ([] if beside_reviews else [[verdict.reason]])
    record = ctx.read_json("check-record.json")
    assert record["status"] == "fail" and "README is missing" in record["validation"]
    assert "README is missing" in ctx.read_text("check.txt")
    evidence = ctx.read_json("authoring-evidence.json")
    assert evidence["validation"]["status"] == "code_failure"
    assert evidence["validation"]["check_attempt"] == "a1"


def test_a_passing_package_check_proceeds(tmp_path, monkeypatch):
    from refactory_dsh import design_ops

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="", **_: sandbox.SandboxResult(
        ok=True, stdout="the package check passed"))
    verdict = design_ops._full_check(ctx, package_check.COMMAND, 180, {}, None,
                                     beside_reviews=True, check_attempt="a1")
    assert verdict == "proceed"
    assert ctx.read_json("check-record.json")["status"] == "pass"
    assert ctx.read_json("authoring-evidence.json")["validation"]["status"] == "pass"


def test_the_check_evidence_carries_the_smokes_and_the_comparisons_receipts(tmp_path,
                                                                             monkeypatch):
    """Review round 1, M24: the evidence the reviewers read as authoritative holds the
    package check's own receipts, as the smoke gate's did."""
    from refactory_dsh import design_ops

    ctx = _design_ctx(tmp_path, monkeypatch)

    def passing(ctx, *, attempt="", **_):
        ctx.write_json("smoke.json", {"status": "pass", "score": 3.0, "workdir": "/w"})
        ctx.write_json("revision.json", {"revision_of": "src/mode", "before_score": 2.0})
        return sandbox.SandboxResult(ok=True, stdout="the package check passed")

    monkeypatch.setattr(package_check, "check", passing)
    design_ops._full_check(ctx, package_check.COMMAND, 180, {}, None, beside_reviews=True,
                           check_attempt="a1")
    validation = ctx.read_json("authoring-evidence.json")["validation"]
    assert validation["smoke"] == {"status": "pass", "score": 3.0, "workdir": "/w"}
    assert validation["revision"] == {"revision_of": "src/mode", "before_score": 2.0}


def test_a_package_is_held_to_its_declared_inputs(tmp_path, project, plates, monkeypatch):
    """Review round 1, M29: the structural check, the self-check on the loop, holds the
    package to the inputs the brief declares: one that does not take input_dir goes back."""
    from tests_support import good_files

    ctx = _run(tmp_path, monkeypatch, good_files(NAME), plates, declared=("input_dir",))
    problems = package_check.self_check(ctx, "a1")
    assert any("input_dir" in problem for problem in problems), problems
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "requires_input": []})
    assert package_check.self_check(ctx, "a2") == []


def test_a_package_attempt_is_checked_whole_without_a_targeted_pass(tmp_path, monkeypatch):
    from refactory_dsh import design_ops, failfast

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="", **_: FAILED)
    verdict = design_ops.check_artifact(ctx, check_attempt="a1")
    assert verdict == "reloop" and "README is missing" in verdict.reason


def test_the_package_self_check_is_the_whole_package_check(tmp_path, monkeypatch):
    """`prepare_check`'s self-check on a package attempt is the whole package check -- the
    structure, the smoke on the brief's samples and the empty-input run -- under its own
    attempt label: what fails goes back as an inline fixup (``fixup``) that costs no
    fix-up budget, spending no attempt; a pass goes on to the reviews.  No test command
    runs.

    Mutation guard: changing ``fixup`` back to ``reloop`` in _inline_self_check_fixup
    makes this fail — the graph's ``fixup`` edge would not be followed."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    labels: list[str] = []
    outcomes = [
        (False, "ValueError: /plates is not a git repository", "smoke"),
        (False, package_check.problems_text(["ops.py:3 bakes `inline_items`"]), "structure"),
        (True, "the package check passed", "pass"),
    ]

    def check(ctx, *, attempt=""):
        labels.append(attempt)
        ok, detail, stage = outcomes.pop(0)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    verdict = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert verdict == "fixup", "package failures use the inline fixup path"
    assert "the mode failed when run on the brief's samples" in verdict.reason
    assert "is not a git repository" in verdict.reason
    assert ctx.facts.get("self_check_fixup_count", 0) == 0, "inline fixup must not consume budget"
    assert "attempts_used" not in ctx.facts
    verdict = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert verdict == "fixup"
    assert "the package check found problems in its structure" in verdict.reason
    assert design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a3") == "proceed"
    assert labels == ["a1.self", "a2.self", "a3.self"]
    entries = design_ops._self_checks(ctx)
    assert [(e["outcome"], e["stage"]) for e in entries] == [
        ("fixup_inline", "smoke"), ("fixup_inline", "structure"), ("pass", "pass")]
    assert entries[-1]["selection"] == [package_check.COMMAND]


def test_structure_fixup_is_exempt_from_per_attempt_budget(tmp_path, monkeypatch):
    """When smoke and adversarial fixups exhaust the inline no-progress detector,
    a structure failure still gets a free fixup: structure failures are instant
    regressions the builder introduced during a prior fixup."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    outcomes = [
        (False, "dsh run failed (exit 1): ValueError: feedback key 'brief'", "smoke"),
        (False, "case 'check_crashes_on_import' (100s): the mode finished", "adversarial"),
        (False, package_check.problems_text(["adversarial_samples.json: case changed"]), "structure"),
        (True, "the package check passed", "pass"),
    ]

    def check(ctx, *, attempt=""):
        ok, detail, stage = outcomes.pop(0)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    v1 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v1 == "fixup", "inline fixup, no budget spent"
    assert ctx.facts.get("self_check_fixup_count", 0) == 0
    v2 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert v2 == "fixup"
    v3 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a3")
    assert v3 == "fixup"
    v4 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a4")
    assert v4 == "proceed"
    entries = design_ops._self_checks(ctx)
    assert [(e["outcome"], e["stage"]) for e in entries] == [
        ("fixup_inline", "smoke"), ("fixup_inline", "adversarial"),
        ("fixup_inline", "structure"), ("pass", "pass")]


def test_inline_fixup_no_progress_falls_through(tmp_path, monkeypatch):
    """W15: same finding twice in a row is no progress.  The inline loop falls through
    to the budget-counted path (reloop).

    Mutation guard: removing _inline_no_progress makes this return ``fixup`` forever."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    outcomes = [
        (False, "ValueError: /plates is not a git repository", "smoke"),
        (False, "ValueError: /plates is not a git repository", "smoke"),
    ]

    def check(ctx, *, attempt=""):
        ok, detail, stage = outcomes.pop(0)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    v1 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v1 == "fixup", "first failure is an inline fixup"
    v2 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert v2 == "reloop", "same finding twice → no progress → budget path"
    assert ctx.facts.get("self_check_fixup_count") == 1, "budget path counts"
    entries = design_ops._self_checks(ctx)
    assert [(e["outcome"], e["stage"]) for e in entries] == [
        ("fixup_inline", "smoke"), ("fixup", "smoke")]


def test_inline_no_progress_ignores_free_text(tmp_path, monkeypatch):
    """The no-progress key uses only (stage, failing_ids), not the free text that
    varies between rounds (temp paths, timings, model wording).

    Mutation guard: keying on unparsed text makes the second round return ``fixup``."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    call = iter([
        (False, "ValueError: /tmp/run-1234/plates is not a git repository", "smoke"),
        (False, "ValueError: /tmp/run-5678/plates is not a git repository", "smoke"),
    ])

    def check(ctx, *, attempt=""):
        ok, detail, stage = next(call)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    v1 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v1 == "fixup"
    v2 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert v2 == "reloop", "same stage, different text → still no progress"


def test_inline_no_progress_distinguishes_different_findings_when_failing_ids_empty(
    tmp_path, monkeypatch,
):
    """W16: two failures with the same stage and empty failing_ids but genuinely
    different finding text are separate findings, not no-progress.

    Mutation guard: removing the ``text`` key from the no-progress key when
    failing_ids is empty makes the second round return ``reloop``."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    findings = iter([
        "text outside SEARCH/REPLACE pairs",
        "wrote verdict.json",
    ])
    monkeypatch.setattr(package_check, "stage_says", lambda ctx, stage: next(findings))
    call = iter([
        (False, "err1", "smoke"),
        (False, "err2", "smoke"),
    ])

    def check(ctx, *, attempt=""):
        ok, detail, stage = next(call)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    v1 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v1 == "fixup", "first finding: inline fixup"
    v2 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert v2 == "fixup", "different finding text: also an inline fixup, not no-progress"


def test_inline_no_progress_allows_count_change(tmp_path, monkeypatch):
    """A finding whose error count changed (e.g. '3 errors' → '2 errors') is NOT
    collapsed as no-progress: the fix-up made real progress.

    Mutation guard: stripping standalone numbers from the normalize regex makes
    these two findings share the same key, and the second round returns ``reloop``."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    findings = iter(["3 errors in module foo", "2 errors in module foo"])
    monkeypatch.setattr(package_check, "stage_says", lambda ctx, stage: next(findings))
    call = iter([
        (False, "err1", "smoke"),
        (False, "err2", "smoke"),
    ])

    def check(ctx, *, attempt=""):
        ok, detail, stage = next(call)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    v1 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v1 == "fixup", "first finding: inline fixup"
    v2 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert v2 == "fixup", "count changed: still a fixup, not no-progress"


def test_inline_no_progress_collapses_same_finding_different_duration(tmp_path, monkeypatch):
    """The same finding text with only a duration change IS collapsed as no-progress."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    findings = iter(["timeout (150s) in check", "timeout (200s) in check"])
    monkeypatch.setattr(package_check, "stage_says", lambda ctx, stage: next(findings))
    call = iter([
        (False, "err1", "smoke"),
        (False, "err2", "smoke"),
    ])

    def check(ctx, *, attempt=""):
        ok, detail, stage = next(call)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    v1 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v1 == "fixup", "first finding"
    v2 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert v2 == "reloop", "same text modulo duration: no progress"


def test_inline_no_progress_flapping_a_b_a(tmp_path, monkeypatch):
    """A → B → A falls through on the second A because A was already seen.

    Mutation guard: comparing only with the LAST round makes the second A return
    ``fixup`` instead of falling through."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    call = iter([
        (False, "fail", "smoke"),
        (False, "fail", "adversarial"),
        (False, "fail", "smoke"),
    ])

    def check(ctx, *, attempt=""):
        ok, detail, stage = next(call)
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             payload={"stage": stage})

    monkeypatch.setattr(package_check, "check", check)
    v1 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v1 == "fixup", "A: first time"
    v2 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert v2 == "fixup", "B: new finding"
    v3 = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a3")
    assert v3 == "reloop", "A again: already seen → no progress"


def test_inline_backstop_fires_on_endless_distinct_findings(tmp_path, monkeypatch):
    """The run-level cap fires when every round produces a genuinely new finding: inline
    fixups count toward the run-level self_check_fixups * check_attempts budget.

    Mutation guard: removing the run_used < run_cap guard makes this loop past the budget."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))
    run_cap = int(ctx.knob("self_check_fixups", 2)) * int(ctx.knob("check_attempts", 3))
    counter = iter(range(run_cap + 10))

    def check(ctx, *, attempt=""):
        n = next(counter)
        return SandboxResult(ok=False, returncode=1, stdout=f"fail-{n}",
                             payload={"stage": f"stage_{n}"})

    monkeypatch.setattr(package_check, "check", check)
    verdicts = []
    for i in range(run_cap + 5):
        v = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", f"c{i}")
        verdicts.append(v)
        if v != "fixup":
            break
    fixup_count = sum(1 for v in verdicts if v == "fixup")
    assert fixup_count <= run_cap, \
        f"inline fixups ({fixup_count}) must not exceed run cap ({run_cap})"
    assert verdicts[-1] != "fixup", "must stop issuing fixups"


def test_inline_fixups_count_toward_run_level_budget(tmp_path, monkeypatch):
    """Each inline fixup increments total_self_check_fixups_used, so it counts toward the
    run-level budget (self_check_fixups * check_attempts).

    Mutation guard: removing the run_used increment from the inline path makes this
    fail — total_self_check_fixups_used stays at 0 after fixups."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))

    def check_fail(ctx, *, attempt=""):
        return SandboxResult(ok=False, returncode=1, stdout="smoke failed",
                             payload={"stage": "smoke"})

    monkeypatch.setattr(package_check, "check", check_fail)
    assert int(ctx.facts.get("total_self_check_fixups_used") or 0) == 0
    v = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v == "fixup"
    assert int(ctx.facts.get("total_self_check_fixups_used") or 0) == 1, \
        "inline fixup must increment total_self_check_fixups_used"


def test_passing_package_self_check_does_not_consume_budget(tmp_path, monkeypatch):
    """W15 (c): a passing inline self-check returns ``proceed`` immediately, consumes no
    fix-up budget, and records the pass so that the check beside the reviews can reuse the
    receipt (``_keep_pass`` / ``_reusable``, covered by the integration tests).

    Mutation guard: changing the inline fixup to run on ``result.ok`` instead of on
    failure makes this consume a fixup and return ``fixup``."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))

    calls: list[str] = []

    def check(ctx, *, attempt=""):
        calls.append(attempt)
        return SandboxResult(ok=True, returncode=0,
                             stdout="the package check passed",
                             payload={"stage": "pass"})

    monkeypatch.setattr(package_check, "check", check)
    ctx.set_fact("_inline_sc_seen", '[{"stage":"smoke","failing":["t1"]}]')
    v = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert v == "proceed", "a passing self-check goes straight to the reviews"
    assert calls == ["a1.self"]
    assert ctx.facts.get("self_check_fixup_count", 0) == 0, "no fixup budget consumed"
    assert "attempts_used" not in ctx.facts, "no attempt spent"
    entries = design_ops._self_checks(ctx)
    assert len(entries) == 1
    assert entries[0]["outcome"] == "pass"
    assert ctx.facts.get("_inline_sc_seen", "") == "", "inline tracker cleared on pass"


def test_normalize_finding_strips_volatile_fragments():
    """Unit test for _normalize_finding: volatile paths, hex ids, durations are stripped;
    counts (standalone numbers) are preserved so error-count changes are not collapsed."""
    from refactory_dsh.design_ops import _normalize_finding

    base = "text outside SEARCH/REPLACE pairs"
    assert _normalize_finding(base) == base, "stable text unchanged"
    assert _normalize_finding(
        "failed in /.refactory/worktrees/abc123def456"
    ) == "failed in _"
    assert _normalize_finding(
        "error (150s) in /tmp/run-1234"
    ) == "error _ in _"
    a = _normalize_finding("ValueError: /tmp/run-1234/x is not a git repo")
    b = _normalize_finding("ValueError: /tmp/run-5678/x is not a git repo")
    assert a == b, "differing tmp paths normalise the same"
    assert _normalize_finding("3 errors") == "3 errors", "counts are preserved"
    assert _normalize_finding("3 errors") != _normalize_finding("2 errors"), \
        "different counts produce different keys"


def test_ensure_tool_profiles_fills_on_demand(tmp_path, monkeypatch):
    """On-demand fill: when REFACTORY_TOOL_DSH_HOME and _SOURCE are set and
    DSH_HOME equals the marked home with no profiles, ensure_tool_profiles
    copies them (credential-filtered).

    Mutation guards: removing the _copy_dsh_profiles call, or the marker check,
    fails this test."""
    from refactory_dsh.workspace import ensure_tool_profiles

    source = tmp_path / "source-home"
    profiles = source / "profiles" / "refactory"
    profiles.mkdir(parents=True)
    (profiles / "cordis.patch.yml").write_text("- id: agent-default-model\n")
    (profiles / "credential-token.json").write_text("{}")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.txt").write_text("should not appear")
    (profiles / "dangling-link").symlink_to(outside / "evil.txt")

    tool_home = tmp_path / "tool-home"
    assert not tool_home.exists()

    monkeypatch.setenv("DSH_HOME", str(tool_home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME", str(tool_home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME_SOURCE", str(source))
    ensure_tool_profiles()

    assert (tool_home / "profiles" / "refactory" / "cordis.patch.yml").exists(), \
        "profiles are copied on demand"
    assert not (tool_home / "profiles" / "refactory" / "credential-token.json").exists(), \
        "credential files are excluded by _copy_dsh_profiles"
    assert not (tool_home / "profiles" / "refactory" / "dangling-link").exists(), \
        "symlinks outside allowed roots are not followed"


def test_ensure_tool_profiles_noop_without_marker(tmp_path, monkeypatch):
    """A process with DSH_HOME != REFACTORY_MODEL_DSH_HOME but no marker writes
    nothing.  Separate provisioning and model homes are a supported setup
    (run_confine.prepare_dsh_home); the fill must not fire there.

    Mutation guard: reverting the marker check to DSH_HOME != REFACTORY_MODEL_DSH_HOME
    equality (the round-16 logic) would copy profiles and fail this test."""
    from refactory_dsh.workspace import ensure_tool_profiles

    provisioning = tmp_path / "provisioning-home"
    model = tmp_path / "model-home"
    for d in (provisioning, model):
        (d / "profiles" / "graph").mkdir(parents=True)
        (d / "profiles" / "graph" / "cordis.yml").write_text("name: graph\n")

    monkeypatch.setenv("DSH_HOME", str(provisioning))
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(model))
    monkeypatch.delenv("REFACTORY_TOOL_DSH_HOME_SOURCE", raising=False)
    ensure_tool_profiles()
    children = list(provisioning.iterdir())
    assert children == [provisioning / "profiles"], \
        "no extra files written when marker is absent"


def test_ensure_tool_profiles_noop_when_same_home(tmp_path, monkeypatch):
    """When DSH_HOME equals REFACTORY_TOOL_DSH_HOME_SOURCE (shouldn't happen in
    practice), no profiles are copied."""
    from refactory_dsh.workspace import ensure_tool_profiles

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME", str(home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME_SOURCE", str(home))
    ensure_tool_profiles()
    assert not (home / "profiles").exists(), "no copy when homes match"


def test_ensure_tool_profiles_idempotent(tmp_path, monkeypatch):
    """Once profiles exist in DSH_HOME, ensure_tool_profiles is a no-op even if
    the source has changed."""
    from refactory_dsh.workspace import ensure_tool_profiles

    source = tmp_path / "source"
    (source / "profiles" / "refactory").mkdir(parents=True)
    (source / "profiles" / "refactory" / "cordis.patch.yml").write_text("original\n")

    tool_home = tmp_path / "tool"
    (tool_home / "profiles" / "refactory").mkdir(parents=True)
    (tool_home / "profiles" / "refactory" / "cordis.patch.yml").write_text("already-there\n")

    monkeypatch.setenv("DSH_HOME", str(tool_home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME", str(tool_home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME_SOURCE", str(source))
    ensure_tool_profiles()
    assert (tool_home / "profiles" / "refactory" / "cordis.patch.yml").read_text() == "already-there\n"


def test_confined_worker_marker_points_at_sanitized_copy(tmp_path, monkeypatch):
    """A confined worker's marker source is the sanitized DSH_HOME override from
    run_confine, not the worker's real home.  Confinement may forbid reading the
    real home; the sanitized copy is what the tool shell should copy from.

    Mutation guard: using self._dsh_home unconditionally (ignoring _env_overrides)
    makes the marker point at the real home and fails this test."""
    import subprocess
    from refactory_dsh.model import DshModelClient
    from refactory_dsh.workspace import tool_dsh_home

    real_home = tmp_path / "real-dsh-home"
    (real_home / "profiles" / "graph").mkdir(parents=True)

    sanitized = tmp_path / "sanitized-dsh-home"
    (sanitized / "profiles" / "graph").mkdir(parents=True)
    (sanitized / "profiles" / "graph" / "cordis.yml").write_text("name: graph\n")

    cwd = tmp_path / "workspace"
    cwd.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    receipt = run_dir / ".refactory" / "workers" / "worker-fake.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}")

    seen_env = {}

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        seen_env.update(self._environment())
        return subprocess.CompletedProcess(cmd, 0, "done", "")
    monkeypatch.setattr(DshModelClient, "_run_completion", run)

    client = DshModelClient(provider="p", model="m", dsh_home=real_home)
    client._worker_receipt = receipt
    client._cwd = cwd.resolve()
    client._env_overrides = {"DSH_HOME": str(sanitized)}
    client._in_run = False
    client._confine = True
    client._runtime_root = tmp_path / "rt"
    client._provider_config = {}
    client._seal = None
    client._dsh_sessions = None
    client._run_fence = None
    client._run_shield = None
    client._complete("task", system="", workdir=run_dir)

    assert seen_env.get("REFACTORY_TOOL_DSH_HOME_SOURCE") == str(sanitized), \
        "confined worker's marker source is the sanitized copy, not the real home"
    assert seen_env.get("REFACTORY_TOOL_DSH_HOME") == str(tool_dsh_home(cwd)), \
        "marker home is the tool_dsh_home path"


def test_ensure_tool_profiles_noop_when_dsh_home_redirected(tmp_path, monkeypatch):
    """When DSH_HOME does not equal the marked tool home (a command in the shell
    redirected it), ensure_tool_profiles writes nothing.

    Mutation guard: removing the REFACTORY_TOOL_DSH_HOME equality check would
    write profiles into the redirected location and fail this test."""
    from refactory_dsh.workspace import ensure_tool_profiles

    source = tmp_path / "source"
    (source / "profiles" / "graph").mkdir(parents=True)
    (source / "profiles" / "graph" / "cordis.yml").write_text("name: graph\n")

    tool_home = tmp_path / "tool-home"
    elsewhere = tmp_path / "elsewhere"

    monkeypatch.setenv("DSH_HOME", str(elsewhere))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME", str(tool_home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME_SOURCE", str(source))
    ensure_tool_profiles()
    assert not elsewhere.exists(), \
        "no write when DSH_HOME differs from the marked tool home"


def test_solver_folder_has_no_refactory(tmp_path, monkeypatch):
    """A scratch solver's folder stays empty: dispatch does not create .refactory/,
    and ensure_tool_profiles does not trigger because DSH_HOME == REFACTORY_MODEL_DSH_HOME
    in a solver context (the dispatching process's env, before shell-env overrides)."""
    import subprocess
    from refactory_dsh.model import DshModelClient
    from refactory_dsh.workspace import tool_dsh_home

    home = tmp_path / "real-dsh-home"
    (home / "profiles" / "refactory").mkdir(parents=True)
    (home / "profiles" / "refactory" / "cordis.patch.yml").write_text("- id: agent-default-model\n")

    cwd = tmp_path / "scratch-solver"
    cwd.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    receipt = run_dir / ".refactory" / "workers" / "worker-fake.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}")

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        return subprocess.CompletedProcess(cmd, 0, "done", "")
    monkeypatch.setattr(DshModelClient, "_run_completion", run)

    client = DshModelClient(provider="p", model="m", dsh_home=home)
    client._worker_receipt = receipt
    client._cwd = cwd.resolve()
    client._env_overrides = {}
    client._in_run = False
    client._confine = True
    client._runtime_root = tmp_path / "rt"
    client._provider_config = {}
    client._seal = None
    client._dsh_sessions = None
    client._run_fence = None
    client._run_shield = None
    client._complete("task", system="", workdir=run_dir)

    tool_home = tool_dsh_home(cwd)
    assert not (tool_home / "profiles").is_dir(), \
        "dispatch alone does not fill tool_home; solver folders stay clean"


def test_model_home_triggers_on_demand_fill(tmp_path, monkeypatch):
    """model_home() triggers ensure_tool_profiles: a builder-like tool shell
    with the marker env vars set gets profiles filled the first time
    model_home is called.

    Mutation guard: removing the ensure_tool_profiles call from model_home
    leaves tool_home empty and fails this test."""
    from refactory_dsh.dsh_profile import model_home

    source = tmp_path / "source-home"
    (source / "profiles" / "refactory").mkdir(parents=True)
    (source / "profiles" / "refactory" / "cordis.patch.yml").write_text(
        "- id: agent-default-model\n  config:\n    provider: test\n    model: test-m\n")

    tool_home = tmp_path / "tool-home"
    monkeypatch.setenv("DSH_HOME", str(tool_home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME", str(tool_home))
    monkeypatch.setenv("REFACTORY_TOOL_DSH_HOME_SOURCE", str(source))
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(source))
    model_home()

    assert (tool_home / "profiles" / "refactory" / "cordis.patch.yml").exists(), \
        "model_home triggers on-demand fill in tool shell context"


def test_non_confined_dispatch_keeps_original_dsh_home(tmp_path, monkeypatch):
    """A dispatch outside any confinement keeps the caller's DSH_HOME unchanged.

    Mutation guard: adding a ``prepare_dsh_home`` call in the non-confined branch
    of ``dispatched`` would swap DSH_HOME to a sanitized copy, breaking
    ``test_dsh_session_store.py:59`` which asserts the person's home is kept."""
    from refactory_dsh.model import DshModelClient

    home = tmp_path / "home"
    (home / "profiles" / "graph").mkdir(parents=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    seen = {}

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        seen["env"] = self._environment()
        import subprocess
        return subprocess.CompletedProcess(cmd, 0, "done", "")

    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    client = DshModelClient(provider="p", model="m", dsh_home=home)
    client.complete("task", workdir=run_dir)
    assert seen["env"]["DSH_HOME"] == str(home.resolve()), \
        "non-confined dispatch keeps the caller's DSH_HOME"


def test_a_package_run_is_prepared_without_a_check_command_or_its_probe(tmp_path, monkeypatch):
    from refactory_dsh import check_probe, delivery, design_ops, finish, repo_change

    monkeypatch.setattr(check_probe, "probe_check", lambda *a: pytest.fail("probed"))
    monkeypatch.setattr(repo_change, "wants_worktree", lambda ctx: True)
    monkeypatch.setattr(repo_change, "locate", lambda *a, **k: {})
    monkeypatch.setattr(delivery, "refine_task", lambda ctx, task: task)
    monkeypatch.setattr(delivery, "plan_run", lambda ctx, task: {})
    monkeypatch.setattr(finish, "prepare", lambda ctx, refining: {})
    monkeypatch.setattr(sandbox, "model_readiness", lambda *a, **k: {})
    ctx = nn.RunContext(tmp_path / "run", task={"name": NAME, "brief": "summarise plates"})
    facts = design_ops.prepare_design(ctx, acceptance="package")
    assert facts["check"] == package_check.COMMAND
    assert facts["acceptance"] == "package" and facts["check_probe_warning"] == ""
    # Design's own run is prepared as it always was: no acceptance fact, a check needed.
    with pytest.raises(ValueError, match="design-mode needs a check"):
        design_ops.prepare_design(ctx)
    with pytest.raises(ValueError, match="acceptance 'pr' is not one of"):
        design_ops.prepare_design(ctx, acceptance="pr")


def test_acceptance_defaults_to_tests_and_refuses_anything_else(tmp_path):
    from refactory_dsh import design_ops

    assert design_ops.acceptance(nn.RunContext(tmp_path, facts={})) == "tests"
    assert design_ops.acceptance(nn.RunContext(tmp_path, facts={"acceptance": "package"})) == "package"
    with pytest.raises(ValueError, match="not one of"):
        design_ops.acceptance(nn.RunContext(tmp_path, facts={"acceptance": "lint"}))


# ── the review rounds' input windows resolve inputs as the smoke does (review round 1, M1)


def _defaults_to(files: dict[str, str], folder: Path) -> dict[str, str]:
    """The plate package with ``input_dir`` defaulting to ``folder``."""
    return {**files, "mode.py": files["mode.py"].replace(
        'nn.Knob("", "str", description="folder of plate CSVs")',
        f'nn.Knob({str(folder)!r}, "str", description="folder of plate CSVs")')}


def _reviewer_writes(ctx, path: Path) -> str:
    """Open the attempt's review round, write into ``path`` as a reviewer that ran the
    package on the person's input would, and return what the round's check says."""
    view = package_check.open_review_window(ctx, "a1")
    assert Path(view).is_dir()
    path.write_text("well,value\nA1,9\n")
    return package_check.review_window_damage(ctx, "a1")


def test_a_declared_input_with_no_sample_is_watched_at_its_default(tmp_path, project,
                                                                    monkeypatch):
    """The brief declares input_dir and names no sample: the round watches the folder the
    mode defaults to, as the smoke does."""
    folder = tmp_path / "default-plates"
    folder.mkdir()
    (folder / "p1.csv").write_text("well,value\nA1,0.1\n")
    ctx = _run(tmp_path, monkeypatch, _defaults_to(plate_files(NAME, REFUSES), folder), folder)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {}})
    said = _reviewer_writes(ctx, folder / "p1.csv")
    assert "a review run of the package modified the person's input" in said
    assert str(folder / "p1.csv") in said


def test_an_undeclared_input_like_default_folder_is_watched(tmp_path, project, monkeypatch):
    """The C1 incident: a knob nobody declared defaults to a folder in the person's project,
    which the mode could change. The round watches it, as the smoke does."""
    folder = project / "plates"
    folder.mkdir()
    (folder / "p1.csv").write_text("well,value\nA1,0.1\n")
    ctx = _run(tmp_path, monkeypatch, _defaults_to(plate_files(NAME, REFUSES), folder), folder,
               declared=())
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {}})
    said = _reviewer_writes(ctx, folder / "p1.csv")
    assert "modified the person's input" in said and str(folder / "p1.csv") in said


_SOURCE_MODE = '''\
"""Summarise every file of a folder, one item each."""
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"


class Plate(nn.Mode):
    name = "plate"
    description = "count the files of a folder"

    @classmethod
    def declare(cls):
        return {{"min_items": nn.Knob(1, "int", lo=1, hi=10)}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                          source_path={source!r}, source_format="directory",
                          writes=("current_item.json",), produces=("item_scores",)))
        graph.add(nn.Node("work", "op", call=OPS + ":record", knobs=("min_items",),
                          reads=("current_item.json",), writes=("seen.json",),
                          produces=("value",)))
        graph.connect("data", "work")
        return graph

    metrics = {{"nothing": nn.Metric("always 0", "maximize")}}

    def score(self, run):
        return 0.0
'''


def test_a_data_node_source_is_watched(tmp_path, project, monkeypatch):
    """A data node reading a source_path: the round watches that folder, as the smoke does."""
    from tests_support import good_data_files

    folder = tmp_path / "items"
    folder.mkdir()
    (folder / "p1.csv").write_text("well,value\nA1,0.1\n")
    files = good_data_files(NAME, "unused:Task")
    files["mode.py"] = _SOURCE_MODE.format(name=NAME, source=str(folder))
    files["__init__.py"] = files["__init__.py"].replace("Chore", "Plate")
    ctx = _run(tmp_path, monkeypatch, files, folder, declared=())
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "samples": {}})
    said = _reviewer_writes(ctx, folder / "p1.csv")
    assert "modified the person's input" in said and str(folder / "p1.csv") in said


def test_the_judging_window_catches_a_write_after_the_reviews(tmp_path, project, plates,
                                                              monkeypatch):
    """M2: the probe rerun, a QA re-run, the QA judge and the overwatch run after the
    review round is closed; the judging window (opened from the review round's inputs)
    catches a write they make, and a repeat after a send-back stops the run."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    package_check.open_review_window(ctx, "a1")
    assert package_check.review_window_damage(ctx, "a1") == ""
    package_check.open_window(ctx, "a1", "judging")
    (plates / "p1.csv").write_text("well,value\nA1,9\n")
    said = package_check.window_damage(ctx, "a1", "judging")
    assert "after the reviews" in said and str(plates / "p1.csv") in said
    package_check.open_review_window(ctx, "a2")
    package_check.open_window(ctx, "a2", "judging")
    (plates / "p1.csv").write_text("well,value\nA1,10\n")
    with pytest.raises(BuildLoopStop, match="written again"):
        package_check.window_damage(ctx, "a2", "judging")


def _counting_smokes(monkeypatch) -> list[str]:
    """Count the smoke runs the package check makes (the new mode's, the empty-input
    run's and each adversarial case's, each one `sandbox.smoke` call)."""
    calls: list[str] = []
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        calls.append(str(workdir))
        return real(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", smoke)
    return calls


def _case_runs(calls: list[str]) -> list[str]:
    """The adversarial cases' runs among `_counting_smokes`'s."""
    return [call for call in calls if "smoke-adversarial" in call]


def test_the_check_reuses_the_self_checks_smoke_on_the_same_commit(tmp_path, project, plates,
                                                                    monkeypatch):
    """The check beside the reviews stands on the self-check's smoke and empty-input run
    when it checks the very tree the self-check passed, with the same samples, settings
    and input: one smoke per round, the receipts restored and the reuse recorded. The
    structure is checked again."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    calls = _counting_smokes(monkeypatch)
    own = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert own.ok, own.stdout
    # The self-check ran the package's adversarial case beside its smoke, in its own window.
    assert len(_case_runs(calls)) == 1
    cases = ctx.read_json(adversarial.RECEIPT)
    assert cases["status"] == "pass" and cases["cases"][0]["ran"] is True
    own_guard = Path(own.payload["view"]).parent / "a1.self.guard"
    assert (own_guard / "adversarial" / input_guard.BASELINE_FILE).is_file()
    ran = len(calls)
    smoke = ctx.read_json("smoke.json")
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    # The smoke, the empty-input run and the adversarial case were the self-check's
    # and their receipts are restored; the platform cases re-run independently.
    new_runs = [c for c in calls[ran:] if "refactory-cases" not in c]
    assert not new_runs, calls
    assert ctx.read_json(adversarial.RECEIPT) == cases == result.payload["adversarial"]
    assert not (Path(result.payload["view"]).parent / "a1.guard" / "adversarial").exists()
    assert result.payload["reused_from"] == "a1.self"
    assert "were the self-check's, a1.self" in result.stdout
    assert ctx.read_json("smoke.json") == smoke
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"


def test_a_missing_case_runs_beside_the_reviews(
        tmp_path, project, plates, monkeypatch):
    """A case missing from the self-check's record runs beside the reviews;
    the self-check's other verdicts stand."""
    files = {**plate_files(NAME, REFUSES), "fixtures/notes/n.txt": "notes\n",
             adversarial.FILE: json.dumps([_CASE, {**_CASE, "name": "notes",
                                                   "knobs": {"input_dir": "./fixtures/notes"}}])}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    kept = ctx.workdir / package_check.ACCEPT / package_check.SELF_CHECK_PASS
    record = json.loads(kept.read_text())
    receipt = record["receipts"][adversarial.RECEIPT]
    receipt["cases"] = [c for c in receipt["cases"] if c["name"] != "notes"]
    kept.write_text(json.dumps(record))
    calls = _counting_smokes(monkeypatch)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert result.payload["reused_from"] == "a1.self"
    assert [_ran_case(call) for call in _case_runs(calls)] == ["notes"]
    assert "1 case(s) it had not judged ran here" in result.stdout
    statuses = {c["name"]: (c["status"], c["ran"]) for c in result.payload["adversarial"]["cases"]}
    assert statuses == {_CASE["name"]: ("pass", True), "notes": ("pass", True)}


def test_a_killed_case_is_kept_as_inconclusive_not_rerun(
        tmp_path, project, plates, monkeypatch):
    """A case the platform killed (returncode -9) is inconclusive with ran=True:
    it is kept and not re-run beside the reviews."""
    files = {**plate_files(NAME, REFUSES), "fixtures/notes/n.txt": "notes\n",
             adversarial.FILE: json.dumps([_CASE, {**_CASE, "name": "notes",
                                                   "knobs": {"input_dir": "./fixtures/notes"}}])}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        if "smoke-adversarial" in str(workdir) and _ran_case(workdir) == "notes":
            return sandbox.SandboxResult(ok=False, returncode=-9, payload={})
        return real(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", smoke)
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    kept = ctx.workdir / package_check.ACCEPT / package_check.SELF_CHECK_PASS
    record = json.loads(kept.read_text())
    [notes] = [c for c in record["receipts"][adversarial.RECEIPT]["cases"]
               if c["name"] == "notes"]
    assert notes["status"] == "inconclusive" and notes["ran"] is True
    calls = _counting_smokes(monkeypatch)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert result.payload["reused_from"] == "a1.self"
    assert _case_runs(calls) == [], "the killed case is not re-run"
    statuses = {c["name"]: (c["status"], c["ran"]) for c in result.payload["adversarial"]["cases"]}
    assert statuses == {_CASE["name"]: ("pass", True), "notes": ("inconclusive", True)}



def _ran_case(workdir) -> str:
    """Which case a run in ``workdir`` was, by the fixture its input was copied from."""
    copies = Path(workdir) / "input-copies"
    return "notes" if any(copies.rglob("n.txt")) else "plates"


@pytest.mark.parametrize("change", ["commit", "input", "knob", "brief", "linked"])
def test_the_check_runs_the_smoke_again_when_anything_differs(tmp_path, project, plates,
                                                              monkeypatch, change):
    """A fix-up's commit, a change to the person's input or a smoke setting since the
    self-check: the check runs the smoke and the empty-input run itself."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    calls = _counting_smokes(monkeypatch)
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    ran = len(calls)
    if change == "commit":
        repo = tmp_path / "package-repo"
        commit = _commit(repo, {"notes.txt": "a fix-up\n"})
        monkeypatch.setattr(worktree, "recorded", lambda _run: SimpleNamespace(
            path=str(repo), head=commit, base=commit))
        ctx.set_fact("commit", commit)
    elif change == "input":
        (plates / "p2.csv").write_text("well,value\nB1,0.4\n")
    elif change == "knob":
        ctx.knobs["smoke_items"] = 2
    elif change == "brief":
        ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "brief": "summarise more"})
    else:
        # A sibling package in the person's project, linked into the view, changed.
        sibling = registry.workspace_root(project) / "sibling_pkg"
        sibling.mkdir(parents=True)
        (sibling / "tasks.py").write_text("ITEMS = ()\n")
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    # The smoke, the empty-input run and the one case run again. The self-check's
    # fail-fast prepass adds one smoke the beside-reviews check does not make.
    beside = len(calls) - ran
    assert beside == ran - 1 and len(_case_runs(calls)) == 2
    assert "reused_from" not in result.payload


def test_a_self_check_clears_the_last_ones_pass(tmp_path, project, plates, monkeypatch):
    """Each self-check starts by removing the pass the last one kept: a self-check that then
    fails leaves nothing for the check beside the reviews to stand on."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    kept = ctx.workdir / package_check.ACCEPT / package_check.SELF_CHECK_PASS
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    assert kept.is_file()

    def fails(*args, **kwargs):
        raise ValueError("the inner loop failed on the sample")

    monkeypatch.setattr(create_ops, "smoke", fails)
    result = package_check.check(ctx, attempt="a2" + package_check.SELF_CHECK)
    assert not result.ok and result.payload["stage"] == "smoke"
    assert not kept.exists()


# ── fail-fast prepass: the self-check runs one sample first ──────────────────


def test_a_prepass_crash_returns_the_fixup_without_later_stages(tmp_path, project, plates,
                                                                monkeypatch):
    """The self-check's fail-fast prepass runs smoke on one sample before the full check.
    When the prepass crashes, the fix-up returns at once — _run_stages never runs."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)

    def crashes(ctx, **_kw):
        ctx.write_json("smoke.json", {"ok": False, "sandboxed": True,
                                       "status": "code_failure",
                                       "error": "/plates is not a git repository"})
        raise ValueError("/plates is not a git repository")

    monkeypatch.setattr(create_ops, "smoke", crashes)
    monkeypatch.setattr(package_check, "_run_stages",
                        lambda *a, **k: pytest.fail("_run_stages must not run"))
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert not result.ok
    assert result.payload["stage"] == "smoke"
    assert result.payload.get("prepass") is True
    assert "prepass_elapsed_s" in result.payload
    assert "is not a git repository" in result.stdout


def test_a_prepass_pass_continues_to_the_full_check(tmp_path, project, plates, monkeypatch):
    """When the prepass smoke passes, the full check runs all stages."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    assert result.payload["stage"] == "pass"
    assert result.payload.get("prepass") is None
    assert ctx.read_json("smoke.json")["status"] == "pass"
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"


def test_non_self_check_skips_the_prepass(tmp_path, project, plates, monkeypatch):
    """The prepass only runs for self-checks (attempt ending with SELF_CHECK).
    A check beside the reviews skips it (mutation check)."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    monkeypatch.setattr(package_check, "_prepass_smoke",
                        lambda *a, **k: pytest.fail("prepass must not run"))
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout


def test_prepass_failure_records_in_cycle_accounting(tmp_path, monkeypatch):
    """When the prepass fails, _package_self_check records prepass_failed and
    prepass_elapsed_s in the self-check entry."""
    from refactory_dsh import design_ops, failfast
    from refactory_dsh.sandbox import SandboxResult

    ctx = _design_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(failfast, "targeted_prepass", lambda *a, **k: pytest.fail("targeted"))
    monkeypatch.setattr(package_check, "self_check", lambda *a, **k: pytest.fail("structure only"))

    def check(ctx, *, attempt=""):
        return SandboxResult(ok=False, returncode=1,
                             stdout="ValueError: /plates is not a git repository",
                             payload={"stage": "smoke", "prepass": True,
                                      "prepass_elapsed_s": 2.1})

    monkeypatch.setattr(package_check, "check", check)
    verdict = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a1")
    assert verdict == "fixup", "package failures take the inline fixup path"
    entries = design_ops._self_checks(ctx)
    assert entries[0]["prepass_failed"] is True
    assert entries[0]["prepass_elapsed_s"] == 2.1
    assert entries[0]["stage"] == "smoke"


# ── the self-check runs the smoke, the empty input and the cases at once (C39) ────


@pytest.mark.parametrize("attempt", ["a1", "a1" + package_check.SELF_CHECK])
def test_an_adversarial_send_back_names_a_folder_that_holds_the_cases_run(
        tmp_path, project, plates, monkeypatch, attempt):
    """c1_rc3, d2_rc3: the builder never opened the case's run folder, as it was not told
    of it. The self-check's fix-up and the check's send-back name it, relative to the run
    directory, with what it holds; it is the folder the case ran in."""
    import re

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, COUNTS_ANY_FILE), plates)
    result = package_check.check(ctx, attempt=attempt)
    assert not result.ok and result.payload["stage"] == "adversarial", result.stdout
    named = re.findall(r"in the run directory's (smoke-adversarial/[0-9a-f]+): ([^)]*)\)",
                       result.stdout)
    assert len(named) == 1, result.stdout
    folder = ctx.workdir / named[0][0]
    assert folder.is_dir()
    case = ctx.read_json(adversarial.RECEIPT)["cases"][0]
    assert folder.resolve() == Path(case["workdir"]).resolve()
    assert named[0][0] in case["reason"]
    # What it lists is what is there: a plain mode's run, with no emit.txt to name.
    listed = named[0][1].split(", ")
    assert "inputs/" in listed and "input-copies/" in listed, listed
    assert "emit.txt" not in listed and "result.json" not in listed
    for entry in listed:
        assert (folder / entry.removesuffix("/")).exists(), entry


def test_a_false_success_case_fails_the_self_check(tmp_path, project, plates, monkeypatch):
    """m5: with the cases beside the reviews, a fix could not be checked before it spent a
    send-back. In the self-check, a false success is a fix-up, with its reason."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, COUNTS_ANY_FILE), plates)
    own = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert not own.ok
    assert own.payload["stage"] == "adversarial"
    assert "the case 'a folder with no plate CSV', declared to fail" in own.stdout
    assert "adversarial cases" in package_check.STAGE_SAYS[own.payload["stage"]]
    assert ctx.read_json(adversarial.RECEIPT)["status"] == "finding"
    assert not (ctx.workdir / package_check.ACCEPT / package_check.SELF_CHECK_PASS).exists()


def test_the_smoke_the_empty_input_and_the_cases_run_at_once(tmp_path, project, plates,
                                                             monkeypatch):
    """d2_m3: a case ran 1180 s after the smoke and the empty-input run. Run at once, the
    check takes about as long as the slowest run, not their sum: three runs that each wait
    `SLOW` seconds overlap, and the check's extra time is about one wait, not three."""
    import threading
    import time

    SLOW = 4.0
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    started = time.monotonic()
    assert package_check.check(ctx, attempt="a0" + package_check.SELF_CHECK).ok
    quick = time.monotonic() - started
    real = sandbox.smoke
    spans: dict[str, tuple[float, float]] = {}
    lock = threading.Lock()

    def slow(identifier, workdir, **kwargs):
        begun = time.monotonic()
        time.sleep(SLOW)
        result = real(identifier, workdir, **kwargs)
        kind = Path(workdir).parent.name
        with lock:
            spans[kind] = (begun, time.monotonic())
        return result

    monkeypatch.setattr(sandbox, "smoke", slow)
    started = time.monotonic()
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    took = time.monotonic() - started
    assert result.ok, result.stdout
    assert set(spans) >= {"smoke", "smoke-empty-input", "smoke-adversarial"}, spans
    # Every run was going while every other was: they overlapped.
    assert max(begun for begun, _ in spans.values()) < min(end for _, end in spans.values())
    # One wait's worth of extra time, not three (sequential would add 3 * SLOW).
    print(f"concurrency: quick {quick:.1f} s, with three {SLOW:.0f} s waits {took:.1f} s "
          f"(extra {took - quick:.1f} s; in sequence it would be at least {3 * SLOW:.0f} s)")
    assert took - quick < 3 * SLOW, (quick, took)


def test_an_inconclusive_case_is_a_warning_and_does_not_fail_the_self_check(
        tmp_path, project, plates, monkeypatch, capsys):
    """A case stopped before it ended (d2_m3: 1180 s, inconclusive) is a warning: the
    self-check passes and says so, and the check beside the reviews stands on it."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    real = sandbox.smoke

    def stopped(identifier, workdir, **kwargs):
        if "smoke-adversarial" in str(workdir):
            return sandbox.SandboxResult(ok=False, timed_out=True, returncode=-9,
                                         timeout_kind="inactivity", elapsed_s=300.0)
        return real(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", stopped)
    own = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert own.ok, own.stdout
    # Its only case was never judged, in two runs of it: the receipt says unjudged.
    assert own.payload["adversarial"]["status"] == "unjudged"
    assert "the adversarial cases: unjudged (draft: " in own.stdout
    assert "an adversarial case was inconclusive" in capsys.readouterr().err
    calls = _counting_smokes(monkeypatch)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok and result.payload["reused_from"] == "a1.self"
    non_platform = [c for c in calls if "refactory-cases" not in c]
    assert non_platform == []  # a case that was stopped did run: it is not run again


def test_a_case_that_cannot_be_set_up_is_inconclusive_not_a_failure(
        tmp_path, project, plates, monkeypatch, capsys):
    """When an adversarial case's setup fails (input_guard.copy raises), the case is
    inconclusive, not a check failure — it must not block the package's install (c1_m9)."""
    files = {**plate_files(NAME, REFUSES),
             adversarial.FILE: json.dumps([_CASE])}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    real_copy = input_guard.copy

    def failing_copy(inputs, copies, **kwargs):
        if "smoke-adversarial" in str(copies):
            raise OSError("simulated copy failure")
        return real_copy(inputs, copies, **kwargs)

    monkeypatch.setattr(input_guard, "copy", failing_copy)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    # Its only case could not be set up, in two tries: the receipt says unjudged.
    assert result.payload["adversarial"]["status"] == "unjudged"
    receipt = ctx.read_json(adversarial.RECEIPT)
    case = receipt["cases"][0]
    assert case["status"] == "inconclusive" and case["ran"] is True
    assert "could not be set up" in case["reason"]
    assert "an adversarial case was inconclusive" in capsys.readouterr().err


@pytest.mark.parametrize("when", ["before", "during", "during, a window opened after it"])
def test_a_reviewers_write_is_blamed_by_the_window_that_saw_it(
        tmp_path, project, plates, monkeypatch, when):
    """A reviewer's write into the person's input before the check beside the reviews
    starts is the review round's to find, never the check's runs'. One made while the
    check's case runs (a fix-up's commit, so the check runs its own) is that run's, named
    as any of the check's runs since they ran at once; blamed once, either way, also when
    a run of the check opens its window only after the write (a busy machine)."""
    import threading

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    package_check.open_review_window(ctx, "a1")
    if when == "before":
        (plates / "p2.csv").write_text("well,value\nB1,0.4\n")
    else:
        real_smoke = sandbox.smoke
        wrote = threading.Event()

        def reviewer_writes_meanwhile(identifier, workdir, **kwargs):
            if "smoke-adversarial" in str(workdir):
                (plates / "p2.csv").write_text("well,value\nB1,0.4\n")
                wrote.set()
            return real_smoke(identifier, workdir, **kwargs)

        if when != "during":
            _open_window_after(monkeypatch, "platform", wrote)
        monkeypatch.setattr(sandbox, "smoke", reviewer_writes_meanwhile)
        ctx.knobs["smoke_items"] = 2  # a changed setting: the check runs its own
    result = package_check.check(ctx, attempt="a1")
    found = package_check.review_window_damage(ctx, "a1")
    if when == "before":
        assert result.ok, result.stdout
        assert "modified the person's input" in found and "p2.csv" in found
    else:
        assert not result.ok and result.payload["stage"] in package_check.STAGES
        assert "p2.csv" in result.stdout
        assert f"{package_check.WINDOWS['runs']} modified the person's input" in result.stdout
        assert found == ""  # blamed once, by the check's window
    assert input_guard.damage(ctx.workdir) == [f"added: {plates / 'p2.csv'}"]


# ── C39 review: windows, the describe fallback, one load, early stop, the manifest ────


def _open_window_after(monkeypatch, stage: str, event) -> None:
    """Hold the check's ``stage`` from opening its input window until ``event``."""
    real = input_guard.window_baseline

    def window_baseline(run_dir, at, inputs):
        if Path(at).name == stage:
            assert event.wait(120)
        return real(run_dir, at, inputs)

    monkeypatch.setattr(input_guard, "window_baseline", window_baseline)


def _ordered_runs(monkeypatch, on_smoke=None, on_case=None):
    """Patch the package check's runs: ``on_smoke(workdir)`` before the smoke's sandbox
    run, ``on_case(workdir)`` before each case's; the empty-input run is untouched."""
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        kind = Path(workdir).parent.name
        if kind == "smoke" and on_smoke:
            on_smoke(Path(workdir))
        if kind == "smoke-adversarial" and on_case:
            on_case(Path(workdir))
        return real(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", smoke)


def test_every_window_is_checked_so_a_write_before_the_smokes_baseline_is_kept(
        tmp_path, project, plates, monkeypatch):
    """A case writes ``early.csv`` before the smoke takes its baseline (so only the
    other windows see it), and the smoke writes ``late.csv``. Every window is checked: both
    writes are found and recorded, so neither becomes the person's file in the next
    attempt's baseline."""
    import threading

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    case_wrote = threading.Event()
    prepass: list[bool] = []
    real_smoke = create_ops.smoke

    def smoke_after_the_case(*args, **kwargs):
        # The one-sample run comes before every case: waiting there could only time out.
        prepass.append(Path(kwargs["guard"]).name == "prepass-smoke")
        assert prepass[-1] or case_wrote.wait(60)
        return real_smoke(*args, **kwargs)

    monkeypatch.setattr(create_ops, "smoke", smoke_after_the_case)

    def case(workdir):
        (plates / "early.csv").write_text("well,value\nC1,1\n")
        case_wrote.set()

    def smoke(workdir):
        if not prepass[-1]:
            (plates / "late.csv").write_text("well,value\nD1,1\n")

    _ordered_runs(monkeypatch, on_smoke=smoke, on_case=case)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert prepass == [True, False]
    assert not result.ok and "modified the person's input" in result.stdout
    assert sorted(input_guard.damage(ctx.workdir)) == [f"added: {plates / 'early.csv'}",
                                                       f"added: {plates / 'late.csv'}"]


@pytest.mark.parametrize("late", ["", "empty-input"])
def test_a_write_every_run_makes_is_one_fix_up_not_written_again(tmp_path, project, plates,
                                                                 monkeypatch, late):
    """The smoke writes the person's file and ends; a case then writes it again. Were the
    smoke's window checked as soon as the smoke ended, the case's later write would read as
    "written again after a fix" and stop the run within one attempt. Checked once all runs
    end, it is one write, blamed once, and goes back as a fix-up, also when a run opens its
    window (``late``) only after both writes and so finds the file as it left it."""
    import threading

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    smoke_done, case_wrote = threading.Event(), threading.Event()
    prepass: list[bool] = []
    real_smoke = create_ops.smoke

    def smoke_then_signal(*args, **kwargs):
        prepass.append(Path(kwargs["guard"]).name == "prepass-smoke")
        try:
            return real_smoke(*args, **kwargs)
        finally:
            if not prepass[-1]:
                smoke_done.set()

    monkeypatch.setattr(create_ops, "smoke", smoke_then_signal)
    if late:
        _open_window_after(monkeypatch, late, case_wrote)

    def write(text):
        target = plates / "p1.csv"
        before = target.stat().st_mtime_ns
        target.write_text(text)
        os.utime(target, ns=(before + 10**9, before + 10**9))

    def smoke(workdir):
        if not prepass[-1]:  # the one-sample run before the check's runs start
            write("well,value\nA1,7\n")

    def case(workdir):
        assert smoke_done.wait(120)
        write("well,value\nA1,8\n")
        case_wrote.set()

    _ordered_runs(monkeypatch, on_smoke=smoke, on_case=case)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert prepass == [True, False]
    assert not result.ok and "modified the person's input" in result.stdout
    assert input_guard.damage(ctx.workdir) == [f"modified: {plates / 'p1.csv'}"]
    assert input_guard.still_changed(ctx.workdir) == [str(plates / "p1.csv")]


def test_a_run_that_writes_the_same_content_every_time_is_caught(tmp_path, project, plates,
                                                                 monkeypatch):
    """The self-check's one-sample smoke runs before every other window opens: its write is
    judged against its own window, or the later runs' windows take the written file for the
    person's, and a mode that writes the same content each time passes."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    write = lambda workdir: (plates / "p1.csv").write_text("well,value\nA1,7\n")
    _ordered_runs(monkeypatch, on_smoke=write, on_case=write)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert not result.ok and "modified the person's input" in result.stdout
    assert input_guard.damage(ctx.workdir) == [f"modified: {plates / 'p1.csv'}"]


@pytest.mark.parametrize("later", [True, False])
def test_a_write_by_a_rerun_of_the_one_sample_smoke_is_sent_back(tmp_path, project, plates,
                                                                 monkeypatch, later):
    """A harness incident in the self-check's one-sample smoke is run again, and the rerun
    writes the person's file. It goes back for a fix at once: it neither passes nor, when a
    ``later`` run would write too, stops the run as a repeat."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    real = sandbox.smoke
    runs: list[str] = []

    def smoke(identifier, workdir, **kwargs):
        workdir = Path(workdir)
        rerun = "incident_reruns" in str(workdir)
        runs.append("rerun" if rerun else workdir.parent.name)
        if rerun or (later and len(runs) > 2 and runs[-1] == "smoke"):
            (plates / "p1.csv").write_text(f"well,value\nA1,{len(runs)}\n")
        items = workdir / "item_records.json"
        if rerun:
            items.write_text(json.dumps([{"id": "i", "score": 1.0, "error_text": ""}]))
            return sandbox.SandboxResult(ok=True, payload={"exit_ok": True, "score": 1.0})
        result = real(identifier, workdir, **kwargs)
        if len(runs) == 1:
            items.write_text(json.dumps([{"id": "i", "score": 0.0, "error_text": "x",
                                          "error_kind": "harness_incident"}]))
        return result

    monkeypatch.setattr(sandbox, "smoke", smoke)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert runs == ["smoke", "rerun"]
    assert not result.ok and "modified the person's input" in result.stdout
    assert result.payload["prepass"] and result.payload["stage"] == "smoke"


def test_a_damage_record_that_cannot_be_read_stops_the_check(tmp_path, project, plates,
                                                             monkeypatch):
    """Read as empty, it would make the damage the person's own file."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    record = ctx.workdir / input_guard.DAMAGE_FILE
    record.write_text('{"history": ["modified: /x/p1.c')
    for attempt in ("a1" + package_check.SELF_CHECK, "a1"):
        with pytest.raises(BuildLoopStop, match="cannot be read.*compare your input"):
            package_check.check(ctx, attempt=attempt)
    assert record.read_text().endswith("p1.c")  # kept as it was found


# ── the windows themselves: who saw a write, what the file was before, what is a repeat ──


@pytest.fixture
def guarded(tmp_path):
    """The person's file, and a run with ``open_(name)`` and ``check(name)`` for a window:
    ``check`` returns None, or whether the write it found was ``repeated``."""
    run, folder = tmp_path / "run", tmp_path / "input"  # one folder of windows an attempt
    run.mkdir()
    folder.mkdir()
    person = folder / "p1.csv"
    person.write_text("the person's")
    clock = [person.stat().st_mtime_ns]

    def write(text, *, name="p1.csv", mtime=None):
        file = folder / name
        if text is None:
            file.unlink()
            return
        file.write_text(text)
        clock[0] += 10**9
        os.utime(file, ns=(mtime or clock[0],) * 2)

    def check(name):
        try:
            input_guard.check(run, at=run / name)
        except input_guard.InputChanged as exc:
            return {"repeated": exc.repeated}
        return None

    inputs = [input_guard.DeclaredInput(kind="knob", name="input_dir", path=folder)]
    return SimpleNamespace(
        run=run, person=person, write=write, check=check,
        open_=lambda name: input_guard.window_baseline(run, run / name, inputs))


def test_a_window_opened_after_a_write_does_not_forget_it(guarded):
    """A window opened after the write finds the file as it was then. That is not the
    person's file restored: the damage stays, and is not blamed again by the next window."""
    guarded.open_("first")
    guarded.open_("third")
    guarded.write("damage")
    guarded.open_("second")
    assert guarded.check("first") == {"repeated": False}
    assert guarded.check("second") is None
    assert input_guard.still_changed(guarded.run) == [str(guarded.person)]
    assert guarded.check("third") is None
    guarded.write("the person's")
    guarded.open_("a2/restored")
    assert guarded.check("a2/restored") is None
    assert input_guard.still_changed(guarded.run) == []


def test_a_write_is_repeated_only_in_a_window_opened_after_it_was_blamed(guarded):
    """Two windows of one attempt overlap: a second write, found by the one still open when
    the first was blamed, came before any fix. In a window opened since, it is a repeat."""
    guarded.open_("check")
    guarded.open_("reviews")
    guarded.write("damage")
    assert guarded.check("check") == {"repeated": False}
    guarded.write("damage again")
    assert guarded.check("reviews") == {"repeated": False}
    guarded.open_("a2/next attempt")
    guarded.write("damage again")
    assert guarded.check("a2/next attempt") == {"repeated": True}


@pytest.mark.parametrize("order", [("late", "early"), ("early", "late")])
def test_the_persons_file_is_what_the_earliest_window_found(guarded, order):
    """A window opened between two writes started from a damaged file. The record of the
    person's file is the earliest window's, whichever is checked first, so restoring that
    file is a restoration and not one more write."""
    guarded.open_("early")
    guarded.write("damage")
    guarded.open_("late")
    guarded.write("more damage")
    assert [guarded.check(name) for name in order] == [{"repeated": False}, None]
    guarded.write("the person's")
    guarded.open_("a2/next attempt")
    assert guarded.check("a2/next attempt") is None
    assert input_guard.still_changed(guarded.run) == []


def test_a_restored_file_the_person_then_edits_is_theirs_as_edited(guarded):
    guarded.open_("a1/smoke")
    guarded.write("damage")
    assert guarded.check("a1/smoke") == {"repeated": False}
    guarded.write("the person's")
    guarded.open_("a2/smoke")
    assert guarded.check("a2/smoke") is None
    guarded.write("the person's, edited")
    guarded.open_("a3/smoke")
    guarded.write("damage")
    assert guarded.check("a3/smoke") == {"repeated": True}
    guarded.write("the person's, edited")
    guarded.open_("a4/smoke")
    assert guarded.check("a4/smoke") is None
    assert input_guard.still_changed(guarded.run) == []


@pytest.mark.parametrize("damage", [None, "damage"])
def test_damage_done_again_after_the_person_restored_the_file_is_a_repeat(guarded, damage):
    """The same damage leaves the same record (a deletion, a write that keeps the file's
    time): a window that opened on the restored file knows it was done again."""
    guarded.open_("a1/smoke")
    guarded.write(damage, mtime=10**18)
    assert guarded.check("a1/smoke") == {"repeated": False}
    guarded.write("the person's")
    guarded.open_("a2/smoke")
    guarded.open_("a2/cases")
    assert input_guard.still_changed(guarded.run) == []
    guarded.write(damage, mtime=10**18)
    assert guarded.check("a2/smoke") == {"repeated": True}
    assert guarded.check("a2/cases") is None
    assert input_guard.still_changed(guarded.run) == [str(guarded.person)]


@pytest.mark.parametrize("order", [("early", "late"), ("late", "early")])
@pytest.mark.parametrize("name, first, last, said", [
    ("run.lock", "held", None, "added and removed again"),
    ("p1.csv", "damage", "the person's", "changed and put back")])
def test_a_write_undone_before_the_check_leaves_nothing_to_restore(guarded, order, name, first,
                                                                   last, said):
    """A run's temporary file, which a later window recorded, is a write into the input but
    never the person's file removed; so is one changed and put back. A second attempt that
    does it again is a repeat."""
    for number, repeated in ((1, False), (2, True)):
        guarded.open_(f"a{number}/early")
        guarded.write(first, name=name)
        guarded.open_(f"a{number}/late")
        guarded.open_(f"a{number}/later")
        guarded.write(last, name=name)
        found = [guarded.check(f"a{number}/{window}") for window in (*order, "later")]
        blamed = [each for each in found if each]
        assert blamed == [{"repeated": repeated}] * (len(blamed) if repeated else 1) and blamed
        assert input_guard.damage(guarded.run) == [f"{said}: {guarded.person.parent / name}"]
        assert input_guard.still_changed(guarded.run) == []
    assert input_guard.stop_notice(guarded.run) == ""
    notice = input_guard.damage_notice(guarded.run)
    assert name in notice and "nothing to restore" in notice
    assert "Restore these files" not in notice


def test_a_file_the_person_had_and_a_run_removed_is_still_theirs_to_restore(guarded):
    guarded.open_("a1/early")
    guarded.open_("a1/late")
    guarded.write(None)
    assert guarded.check("a1/late") == {"repeated": False}
    assert guarded.check("a1/early") is None
    assert input_guard.damage(guarded.run) == [f"removed: {guarded.person}"]
    assert "Restore these files" in input_guard.damage_notice(guarded.run)


def test_a_record_from_before_the_file_was_restored_and_edited_is_not_the_persons(guarded):
    """Runs started by an earlier refactory kept a restored file's ``original``. The file
    the person edited since is theirs as the next window finds it."""
    guarded.open_("a1/smoke")
    guarded.write("damage")
    assert guarded.check("a1/smoke") == {"repeated": False}
    guarded.write("the person's")
    record = guarded.run / input_guard.DAMAGE_FILE
    stored = json.loads(record.read_text())
    record.write_text(json.dumps({**stored, "seen": {}}))  # as it left it: `original` kept
    guarded.write("the person's, edited")
    guarded.open_("a2/smoke")
    window = guarded.run / "a2/smoke" / input_guard.BASELINE_FILE
    window.write_text(json.dumps({key: value for key, value in json.loads(
        window.read_text()).items() if key not in ("opened", "blamed")}))  # its window, too
    guarded.write("damage")
    assert guarded.check("a2/smoke") == {"repeated": True}
    guarded.write("the person's, edited")
    guarded.open_("a3/smoke")
    assert guarded.check("a3/smoke") is None
    assert input_guard.still_changed(guarded.run) == []


@pytest.mark.parametrize("text", ["", '{"history": ["modi', "[]", '{"seen": null}'])
def test_a_damage_record_that_cannot_be_read_is_never_read_as_no_damage(guarded, text):
    guarded.open_("a1/smoke")
    guarded.write("damage")
    (guarded.run / input_guard.DAMAGE_FILE).write_text(text)
    for read in (lambda: guarded.check("a1/smoke"), lambda: input_guard.damage(guarded.run)):
        with pytest.raises(BuildLoopStop, match="cannot be read"):
            read()
    assert "cannot be read" in input_guard.stop_notice(guarded.run)
    from refactory_dsh import package_delivery
    assert package_delivery.has_safety_findings(guarded.run)


def test_a_damage_record_is_replaced_whole(guarded, monkeypatch):
    """A run stopped while it writes the record leaves the one before."""
    guarded.open_("a1/smoke")
    guarded.write("damage")
    assert guarded.check("a1/smoke") == {"repeated": False}
    before = (guarded.run / input_guard.DAMAGE_FILE).read_text()
    guarded.open_("a2/smoke")
    guarded.write("more damage")

    def stopped(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        guarded.check("a2/smoke")
    assert (guarded.run / input_guard.DAMAGE_FILE).read_text() == before
    assert [path.name for path in guarded.run.iterdir() if path.is_file()] == [
        input_guard.DAMAGE_FILE]


def test_the_parts_manifest_copy_is_replaced_whole(tmp_path, project, monkeypatch):
    """The runs draw the smoke's parts manifest at once, so its copy is replaced, never
    rewritten in place: a reader holding the old copy still reads all of it."""
    manifest = tmp_path / "parts.json"
    manifest.write_text(json.dumps({"train": ["a"], "val": ["b"], "test": ["c"]}))
    ctx = nn.RunContext(tmp_path / "run", facts={"name": NAME},
                        knobs={"parts_manifest": str(manifest), "holdout": 0})
    split, _ = create_ops._smoke_split(ctx)
    copy = Path(split["parts_manifest"])
    first = copy.read_text()
    with copy.open() as held:
        manifest.write_text(json.dumps({"train": ["a", "d"], "val": ["b"], "test": ["c"]}))
        create_ops._smoke_split(ctx)
        assert held.read() == first
    assert json.loads(copy.read_text())["train"] == ["a", "d"]


def test_a_no_success_case_is_judged_against_the_smokes_score(tmp_path, project, plates,
                                                              monkeypatch):
    """A ``no_success`` case that finishes scoring 0 passes when the smoke scored above 0:
    the cases are judged with the smoke's score once both are done, never without it."""
    files = {**plate_files(NAME, REFUSES), adversarial.FILE: json.dumps([
        {**_CASE, "expect": "no_success"}])}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    _fake_cases(monkeypatch, lambda workdir, kwargs: sandbox.SandboxResult(
        ok=True, payload={"exit_ok": True, "score": 0.0}))
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    assert ctx.read_json("smoke.json")["score"] > 0
    [case] = ctx.read_json(adversarial.RECEIPT)["cases"]
    assert case["status"] == "pass", case


def test_a_mode_that_cannot_be_described_up_front_still_runs_everything(
        tmp_path, project, plates, monkeypatch):
    """When the up-front describe fails, the smoke runs first and the empty-input run and
    the cases run on the mode it found: the check never passes with them not run."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    real_describe = sandbox.describe_package
    calls = {"n": 0}

    def describe_fails_once(name, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            return sandbox.SandboxResult(ok=False, stderr="describe failed")
        return real_describe(name, **kwargs)

    monkeypatch.setattr(sandbox, "describe_package", describe_fails_once)
    runs = _counting_smokes(monkeypatch)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"
    assert ctx.read_json(adversarial.RECEIPT)["status"] == "pass"
    kinds = [Path(run).parent.name for run in runs]
    core = [k for k in kinds if k != "platform"]
    assert core[0] == "smoke" and sorted(core[1:]) == ["smoke-adversarial", "smoke-empty-input"]


def test_the_agent_nodes_are_read_once_and_a_load_failure_fails_the_check(
        tmp_path, project, plates, monkeypatch, capsys):
    """The runs share one reading of the mode's agent nodes, under the registry's load
    lock; a load that fails there fails the check rather than giving a run no model. Read
    elsewhere, a failure is warned of, never silent."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    real = create_ops._agent_nodes
    seen = []

    def counted(*args, **kwargs):
        seen.append(kwargs.get("strict", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(create_ops, "_agent_nodes", counted)
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    assert seen[-1] is True and len(seen) == 2

    def broken(*args, **kwargs):
        raise KeyError("refactory_packages.plate_pkg.ops")

    monkeypatch.setattr(registry, "load", broken)
    monkeypatch.setattr(create_ops, "_agent_nodes", real)
    result = package_check.check(ctx, attempt="a2" + package_check.SELF_CHECK)
    assert not result.ok and result.payload["stage"] == "smoke"
    assert "could not be loaded to see whether it calls a model" in result.stdout
    assert create_ops._agent_nodes(NAME, project) == []
    assert "could not read plate_pkg's agent nodes" in capsys.readouterr().err


#: Fails at once on the brief's sample; sleeps, silent, on any folder without plates (the
#: empty-input run's and the case's).
SLOW_UNLESS_PLATES = _READ + '''
import time


def summarise(ctx):
    if not _tables(ctx):
        time.sleep(90)
        raise ValueError("no plates")
    raise ValueError("the inner loop failed on the sample")
'''


@pytest.mark.parametrize("trigger", ["smoke", "budget"])
def test_a_failing_smoke_or_a_spent_budget_stops_the_other_runs(tmp_path, project, plates,
                                                                monkeypatch, trigger):
    """The smoke fails at once (or the empty-input run finds the budget spent) while the
    other runs would sleep 90 s: they are stopped, not waited for."""
    import time

    from refactory_dsh.budgets import BudgetExhausted

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, SLOW_UNLESS_PLATES), plates)
    if trigger == "budget":
        monkeypatch.setattr(package_check, "_prepass_smoke", lambda *a, **k: None)

        def spent(*args, **kwargs):
            raise BudgetExhausted("the run's budget is spent")

        monkeypatch.setattr(create_ops, "check_empty_input", spent)
    started = time.monotonic()
    if trigger == "smoke":
        result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
        assert not result.ok and result.payload["stage"] == "smoke"
        assert "the inner loop failed on the sample" in result.stdout
    else:
        with pytest.raises(BudgetExhausted):
            package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    took = time.monotonic() - started
    assert took < 60, took


def test_reuse_compares_a_cases_input_outside_the_package(tmp_path, project, plates,
                                                          monkeypatch):
    """A case whose knob names a folder outside the package: a change there since the
    self-check means the check beside the reviews runs everything again."""
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("no plates here\n")
    files = {**plate_files(NAME, REFUSES), adversarial.FILE: json.dumps([
        {**_CASE, "knobs": {"input_dir": str(other)}}])}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    (other / "more.txt").write_text("changed\n")
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert "reused_from" not in result.payload


# ── import-blindness fix: undeclared library ──────────────────────────────


def test_undeclared_library_import_names_the_remedy(tmp_path, project, monkeypatch):
    """When a package imports a non-stdlib module that is not declared in
    requirements.txt, the structural check names the fix: declare it."""
    name = "lib_probe"
    init = (
        '"""Probe."""\n'
        'import nonexistent_xyzlib\n'
        'from refactory_dsh.nn import Package\n'
        'from .mode import Plate\n'
        f'PACKAGE = Package(name="{name}", description="probe",'
        f' modes=(Plate,), ops=("refactory_packages.{name}.ops",))\n'
    )
    mode = _MODE.format(name=name)
    ops = REFUSES.replace("summary.json", "summary.json")
    readme = _PLATE_README.format(name=name)
    pkg_dir = registry.workspace_root(project) / name
    pkg_dir.mkdir(parents=True)
    for fname, content in [("__init__.py", init), ("mode.py", mode),
                           ("ops.py", ops), ("README.md", readme),
                           ("adversarial_samples.json", PLATE_ADVERSARIAL)]:
        (pkg_dir / fname).write_text(content)
    (pkg_dir / "fixtures" / "no-plates").mkdir(parents=True)
    (pkg_dir / "fixtures" / "no-plates" / "notes.txt").write_text("none\n")

    problems = create_ops.check_package(name, is_new=True)
    remedy = [p for p in problems if "nonexistent_xyzlib" in p and "requirements.txt" in p]
    assert remedy, f"expected remedy for undeclared import, got: {problems}"


def test_declared_library_env_is_built_before_the_import_probe(tmp_path, project,
                                                               monkeypatch):
    """When a package declares libraries in requirements.txt, check_package builds
    the environment before verify_sandboxed so the import probe can find them."""
    from unittest.mock import patch
    from refactory_dsh import package_env

    name = "env_probe"
    pkg_dir = registry.workspace_root(project) / name
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text(
        f'"""Probe."""\nfrom refactory_dsh.nn import Package\n'
        f'from .mode import Plate\n'
        f'PACKAGE = Package(name="{name}", description="probe",'
        f' modes=(Plate,), ops=("refactory_packages.{name}.ops",))\n')
    mode = _MODE.format(name=name)
    ops = REFUSES.replace("summary.json", "summary.json")
    (pkg_dir / "mode.py").write_text(mode)
    (pkg_dir / "ops.py").write_text(ops)
    (pkg_dir / "README.md").write_text(_PLATE_README.format(name=name))
    (pkg_dir / "adversarial_samples.json").write_text(PLATE_ADVERSARIAL)
    (pkg_dir / "fixtures" / "no-plates").mkdir(parents=True)
    (pkg_dir / "fixtures" / "no-plates" / "notes.txt").write_text("none\n")
    (pkg_dir / "requirements.txt").write_text("pytest>=7\n")

    calls: list[tuple] = []
    real_ensure = package_env.ensure

    def tracking_ensure(d, **kw):
        calls.append(("ensure", str(d)))
        return real_ensure(d, **kw)

    with patch.object(package_env, "ensure", side_effect=tracking_ensure):
        create_ops.check_package(name, is_new=True)

    ensure_calls = [c for c in calls if c[0] == "ensure" and name in c[1]]
    assert ensure_calls, "package_env.ensure was not called for the package before verify"


def test_uv_failure_shows_full_tail_not_last_line(tmp_path, project, monkeypatch):
    """When package_env.ensure raises (e.g. uv panics), the builder sees the full
    error tail, not just the last line like 'RUST_BACKTRACE=1'."""
    from unittest.mock import patch
    from refactory_dsh import package_env

    name = "uv_fail"
    pkg_dir = registry.workspace_root(project) / name
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text(
        f'"""Probe."""\nfrom refactory_dsh.nn import Package\n'
        f'from .mode import Plate\n'
        f'PACKAGE = Package(name="{name}", description="probe",'
        f' modes=(Plate,), ops=("refactory_packages.{name}.ops",))\n')
    (pkg_dir / "mode.py").write_text(_MODE.format(name=name))
    (pkg_dir / "ops.py").write_text(REFUSES)
    (pkg_dir / "README.md").write_text(_PLATE_README.format(name=name))
    (pkg_dir / "adversarial_samples.json").write_text(PLATE_ADVERSARIAL)
    (pkg_dir / "fixtures" / "no-plates").mkdir(parents=True)
    (pkg_dir / "fixtures" / "no-plates" / "notes.txt").write_text("none\n")
    (pkg_dir / "requirements.txt").write_text("numpy>=1.26\n")

    fake_panic = (
        "thread 'main' panicked at crates/uv/src/main.rs:42:\n"
        "memory allocation of 1520 bytes failed\n"
        "stack backtrace:\n"
        "   0: std::panicking::begin_panic\n"
        "   1: alloc::alloc::handle_alloc_error\n"
        "   2: alloc::raw_vec::RawVec::allocate\n"
        "   3: uv::main\n"
        "note: run with `RUST_BACKTRACE=1` for a full backtrace"
    )

    def failing_ensure(d, **kw):
        raise package_env.PackageEnvError(
            f"installing {name}'s libraries failed:\n{fake_panic}")

    with patch.object(package_env, "ensure", side_effect=failing_ensure):
        problems = create_ops.check_package(name, is_new=True)

    full = "\n".join(problems)
    assert "memory allocation of 1520 bytes failed" in full, (
        f"expected full uv panic tail in problems, got: {problems}")
    assert "RUST_BACKTRACE=1" in full, "expected last line too"
    assert "thread 'main' panicked" in full, "expected first line of tail"


def test_platform_error_stops_the_run_not_a_sendback(tmp_path, project, plates, monkeypatch):
    """A PermissionError (or any unexpected crash) in refactory's own check code must
    stop the run with a 'platform error' message, never reach the builder as a fix-up.

    Mutation guard: removing the _is_platform_error check in package_check.check makes
    this return a failed SandboxResult instead of raising BuildLoopStop."""
    from refactory_dsh.run import BuildLoopStop

    def stages_with_platform_error(ctx, view, guard, *, smoke, only, kept, advice=False, qa=False,
                                   also=None):
        return "authored", PermissionError(
            "[Errno 13] Permission denied: '/tmp/refactory-cases/x/y'"), ""

    monkeypatch.setattr(package_check, "_run_stages", stages_with_platform_error)
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    with pytest.raises(BuildLoopStop, match="platform error in authored"):
        package_check.check(ctx, attempt="pe1")


def test_a_missing_model_key_stops_the_run_in_plain_words_not_a_sendback(tmp_path, project, plates,
                                                                        monkeypatch):
    """A check that cannot start because the run's provider key is set nowhere is the
    person's environment: the run stops with what to set, in the words the check gave,
    never as a fix-up for the builder and never as "platform error".

    Mutation guard: dropping the ModelKeyMissing branch in package_check.check makes this
    a "platform error in smoke: ModelKeyMissing: ..." stop."""
    from refactory_dsh import sandbox
    from refactory_dsh.run import BuildLoopStop

    said = ("the model of this run needs ENMAAS_KEY (provider 'enmaas'), and it is not set: "
            "export ENMAAS_KEY, or add it to /home/u/.dsh/.env, and run it again. Nothing is "
            "wrong with the package")

    def stages(ctx, view, guard, *, smoke, only, kept, advice=False, qa=False, also=None):
        return "smoke", sandbox.ModelKeyMissing(said), ""

    monkeypatch.setattr(package_check, "_run_stages", stages)
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    with pytest.raises(BuildLoopStop) as stopped:
        package_check.check(ctx, attempt="mk1")
    assert str(stopped.value) == said and "platform error" not in str(stopped.value)


def test_known_findings_are_not_platform_errors():
    """ExpectedAnswerFinding and other known finding types remain send-backs."""
    from refactory_dsh import success_author

    assert not package_check._is_platform_error(success_author.ExpectedAnswerFinding("x"))
    assert not package_check._is_platform_error(ValueError("x"))
    assert package_check._is_platform_error(PermissionError("x"))
    assert package_check._is_platform_error(OSError("x"))
    assert package_check._is_platform_error(RuntimeError("x"))


def test_self_check_includes_advice_stages(tmp_path, project, plates, monkeypatch):
    """D2 W14: the platform's self-check skipped authored/platform stages
    (advice=False), so a /tmp-reach finding from an authored case was only
    caught by the check beside reviews, costing two extra review-round
    send-backs.  The self-check must pass advice=True so those stages run.

    Mutation guard: changing advice=True back to advice=not self_check makes
    this fail — the self-check would pass advice=False."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    captured = []
    real = package_check._run_stages

    def spy(*args, **kwargs):
        captured.append(kwargs.get("advice"))
        return real(*args, **kwargs)

    monkeypatch.setattr(package_check, "_run_stages", spy)
    result = package_check.check(ctx, attempt="a0" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    assert captured == [True], (
        f"self-check must pass advice=True to _run_stages; got {captured}")


def test_smoke_copies_brief_to_smoke_workdir(tmp_path, project, plates, monkeypatch):
    """D1 w15b shape: a mode that declares brief.json as a required worker read crashes
    because create_ops.smoke creates a fresh workdir and never copies brief.json there.

    Mutation: remove the brief.json copy in smoke() → the file is missing from the
    smoke workdir and the mode's worker check fails."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    ctx.write_json("brief.json", {"claim": "", "samples": {}})
    smoke_workdirs = []
    real_smoke = sandbox.smoke

    def spy_smoke(identifier, workdir, **kwargs):
        smoke_workdirs.append(Path(workdir))
        return real_smoke(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", spy_smoke)
    package_check.check(ctx, attempt="brief-copy")
    main_smoke = [wd for wd in smoke_workdirs
                  if str(wd.parent.parent).endswith("/smoke")
                  or "/smoke/" in str(wd)]
    assert main_smoke, "create_ops.smoke should have been called at least once"
    assert (main_smoke[0] / "brief.json").is_file(), (
        f"brief.json must be copied to smoke workdir {main_smoke[0]}")


def reach_scan_platform_denied() -> BaseException:
    from refactory_dsh import reach_scan

    return reach_scan.PlatformDenied(["bash mktemp was denied /run/.agent/tmp"])


def test_every_finding_smoke_failure_repairs_is_never_a_platform_error():
    """`_is_platform_error` lists the finding types by name; `create_ops.smoke_failure`
    sends each typed finding back to the builder. A finding type added to one list but not
    the other would turn a fixable defect into a run stop. This test reads every exception
    type `smoke_failure` handles by `isinstance` and asserts none is a platform error.
    Mutation: dropping a type (say `hygiene.Finding`) from `_is_platform_error`'s list
    fails it."""
    import ast
    import importlib
    import inspect

    from refactory_dsh import create_ops, package_check

    tree = ast.parse(inspect.getsource(create_ops.smoke_failure).lstrip())
    names: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "isinstance"
                and len(node.args) == 2):
            kinds = node.args[1]
            for kind in (kinds.elts if isinstance(kinds, ast.Tuple) else [kinds]):
                names.add(ast.unparse(kind))
    # The typed findings are one list now (`package_check.FINDINGS`), read by both.
    assert {"empty_input.Finding", "adversarial.Finding", "FINDINGS"} <= names
    names.discard("FINDINGS")
    for kind in package_check.FINDINGS:
        assert not package_check._is_platform_error(kind.__new__(kind)), kind

    def resolve(name: str):
        if "." in name:
            module, attr = name.rsplit(".", 1)
            return getattr(importlib.import_module(f"refactory_dsh.{module}"), attr)
        return getattr(create_ops, name)

    import builtins

    # The one type `smoke_failure` names that IS refactory's own fault, and stops the build
    # there too: the sandbox denied the agent a folder refactory itself gave it.
    names.discard("reach_scan.PlatformDenied")
    assert package_check._is_platform_error(reach_scan_platform_denied())
    kinds = {name: resolve(name) for name in names if not hasattr(builtins, name)}
    for name, kind in sorted(kinds.items()):
        if not (isinstance(kind, type) and issubclass(kind, BaseException)):
            continue
        assert not package_check._is_platform_error(kind.__new__(kind)), (
            f"{name} is a finding smoke_failure handles, but _is_platform_error would stop "
            "the run on it")


# ── one send-back with every finding ──────────────────────────────────────────

def test_every_failed_stage_is_told_in_one_send_back(tmp_path, project, plates, monkeypatch):
    """A mode that fabricates on an empty input also reports its adversarial case as a
    success. Both go back in ONE message, each in its own words with its evidence file;
    the stage the record names is the first, as before. Until this, the builder was told
    the empty-input finding alone and met the case a round later.

    Mutation: `_run_stages` called without ``also`` → only the empty-input finding."""
    from refactory_dsh import authoring_evidence

    recorded: list[dict] = []
    real = authoring_evidence.record
    monkeypatch.setattr(authoring_evidence, "record",
                        lambda ctx, entry: (recorded.append(entry), real(ctx, entry))[1])
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, FABRICATES), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "empty-input", result.stdout
    assert "also" not in result.payload  # nothing new beside the stage
    said = result.stdout
    assert said.startswith("the package check found 2 problems")
    first, second = said.index("\n1. empty-input check: "), said.index("\n2. adversarial case check: ")
    assert first < said.index("must not fabricate") < second
    assert second < said.index("the case 'a folder with no plate CSV', declared to fail")
    assert said.count("   evidence: ") == 2 and "fix: " not in said
    assert "evidence: empty-input.json in the run directory" in said
    assert "evidence: adversarial.json in the run directory" in said
    assert ctx.read_json(adversarial.RECEIPT)["status"] == "finding"
    # The evidence on record is the whole message, not one finding of it.
    assert recorded[-1]["detail"] == said and len(recorded) == 2
    from refactory_dsh.authoring_evidence import EVIDENCE
    assert ctx.read_json(EVIDENCE)["validation"]["detail"] == said


def test_one_finding_is_told_as_it_was(tmp_path, project, plates, monkeypatch):
    """A single finding keeps its own words: no list of one."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, COUNTS_ANY_FILE), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "adversarial"
    assert "problems in its runs" not in result.stdout
    assert result.stdout.startswith("adversarial case check:")


def _fake_pool(monkeypatch, failures, *, triggers=(), outcomes=None):
    """The check's runs end as ``failures`` says (stage → exception), without running."""
    def pool(ctx, jobs, ran, got, found, triggered):
        ran.extend(jobs)
        found.update({stage: exc for stage, exc in failures.items() if stage in jobs})
        got.update({stage: value for stage, value in (outcomes or {}).items() if stage in jobs})
        triggered.extend(triggers)

    monkeypatch.setattr(package_check, "_pool", pool)


def _claim_run(tmp_path, monkeypatch, plates) -> nn.RunContext:
    """A run of a mode that refuses an empty input, whose brief names a claim (so the
    claim-already-satisfied run is one of the check's)."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": "input_dir"})
    return ctx


def _claim_finding():
    from refactory_dsh import claim_check

    return claim_check.Finding({"status": "finding", "reason": "it kept an after-run"})


def test_a_send_back_lists_typed_findings_only(tmp_path, project, plates, monkeypatch):
    """The smoke's agent reached outside its run, which stopped the other runs: a stage
    that was stopped (a plain error) says nothing sure about the mode and is not listed;
    the typed findings of the others are, each in its own words.

    Mutation: listing every failure → the stopped empty-input run is told as a problem."""
    from refactory_dsh import reach_scan

    ctx = _claim_run(tmp_path, monkeypatch, plates)
    smoke = reach_scan.ReachedOutside(["bash cat /runs/other/f.py reaches /runs/other/f.py, "
                                       "inside another run's folder /runs/other"], run="/runs/me")
    platform = reach_scan.ReachedOutside(["read /runs/other/facts.json was refused (inside "
                                          "another run)"])
    _fake_pool(monkeypatch, {"smoke": smoke, "claim": _claim_finding(), "platform": platform,
                             "empty-input": ValueError("the empty-input run was stopped")},
               triggers=["smoke"])
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "smoke"
    said = result.stdout
    assert said.startswith("the package check found 3 problems")
    assert "was stopped" not in said and "empty-input" not in said
    assert f"1. {smoke}\n   evidence: smoke.json in the run directory" in said
    assert ("2. claim evidence check: it kept an after-run\n"
            "   evidence: claim-check.json in the run directory") in said
    # The same fix as the smoke's reach: written once, above.
    assert ("3. the mode's agent reached outside its run folder: read /runs/other/facts.json "
            "was refused (inside another run). The fix is the one given above\n"
            "   evidence: platform-cases.json in the run directory") in said


def test_the_cases_are_not_judged_beside_a_failed_smoke(tmp_path, project, plates, monkeypatch):
    """A failed smoke gives no score to judge the cases against, so cases that finished
    beside it are not judged: no finding of theirs is told.

    Mutation: dropping `"smoke" not in failures` → the cases' finding is listed."""
    from refactory_dsh import reach_scan

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _fake_pool(monkeypatch, {"smoke": reach_scan.ReachedOutside(["read x was refused (y)"])},
               outcomes={"adversarial": {"receipt": {}, "planned": [], "results": [],
                                         "outcomes": []}})
    monkeypatch.setattr(create_ops, "judge_adversarial", lambda *a, **k: (_ for _ in ()).throw(
        adversarial.Finding({"status": "finding", "reason": "a case was a false success"})))
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "smoke"
    assert "false success" not in result.stdout and "problems in its runs" not in result.stdout


def test_a_judge_that_crashes_beside_a_finding_is_not_told_as_one(tmp_path, project, plates,
                                                                 monkeypatch):
    """The cases' judging crashed (not a typed finding) beside an empty-input finding: the
    finding goes back alone, as before. With nothing else failed, the crash is still the
    check's own failure and stops the run.

    Mutation: recording every judge error → the crash is listed, or stops the run."""
    def crash(*_args, **_kwargs):
        raise RuntimeError("the judge crashed")

    monkeypatch.setattr(create_ops, "judge_adversarial", crash)
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, FABRICATES), plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "empty-input"
    assert result.stdout.startswith("empty-input check:") and "crashed" not in result.stdout
    other = _run(tmp_path / "b", monkeypatch, plate_files(NAME, REFUSES), plates)
    with pytest.raises(BuildLoopStop, match="platform error in adversarial"):
        package_check.check(other, attempt="a1")
    # Beside a later stage's finding, the crash does not take its place either.
    from refactory_dsh import input_probe

    _fake_pool(monkeypatch, {"probe": input_probe.ProbeFinding(["run.sh ran on the folder"])})
    result = package_check.check(other, attempt="a2")
    assert not result.ok and result.payload["stage"] == "probe"
    assert "crashed" not in result.stdout


def test_a_write_into_the_persons_input_is_still_told_alone(tmp_path, project, plates,
                                                           monkeypatch):
    """The person's input comes first, as before: no other finding shares its message."""
    ctx = _claim_run(tmp_path, monkeypatch, plates)
    _fake_pool(monkeypatch, {
        "empty-input": input_guard.InputChanged([f"modified: {plates / 'p1.csv'}"]),
        "claim": _claim_finding()})
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "empty-input"
    assert "modified the person's input" in result.stdout
    assert "after-run" not in result.stdout


def test_a_budget_run_out_is_still_raised_beside_findings(tmp_path, project, plates,
                                                         monkeypatch):
    from refactory_dsh.budgets import BudgetExhausted

    ctx = _claim_run(tmp_path, monkeypatch, plates)
    _fake_pool(monkeypatch, {"adversarial": BudgetExhausted("the run's budget ran out"),
                             "claim": _claim_finding()})
    with pytest.raises(BudgetExhausted):
        package_check.check(ctx, attempt="a1")


def test_the_one_list_of_typed_findings_is_what_goes_back_and_never_stops_the_run(
        tmp_path, monkeypatch):
    """`FINDINGS` is the one list: each is a repair for `smoke_failure`, none a platform
    error; a plain error, and the person's input, are not in it."""
    from refactory_dsh import authoring_evidence

    monkeypatch.setattr(authoring_evidence, "record", lambda ctx, entry: None)
    assert not any(issubclass(ValueError, kind) for kind in package_check.FINDINGS)
    assert input_guard.InputChanged not in package_check.FINDINGS
    ctx = nn.RunContext(tmp_path, enforce_writes=False)
    for kind in package_check.FINDINGS:
        found = kind.__new__(kind)
        assert not package_check._is_platform_error(found), kind
        found.receipt, found.findings, found.args = {}, [], ("x",)
        assert create_ops.smoke_failure(ctx, found)[0] == "repair", kind


def _six() -> list[tuple[str, BaseException | None, str]]:
    """Six findings as their checks word them, one a stage; three are reaches, each with
    the fix a reach is told."""
    from refactory_dsh import reach_scan

    def reach(run: str, *lines: str):
        found = reach_scan.ReachedOutside(list(lines), run=run)
        return found, str(found)

    other = "/home/u/runs/r0/smoke/cd34"
    cat = (f"bash cat {other}/result/files/tests/test_repro.py 2>/dev/null reaches "
           f"{other}/result/files/tests/test_repro.py, inside another run's folder {other}")
    refused = "read /home/u/runs/r0/facts.json was refused (refactory-run-fence: inside another run)"
    return [
        ("smoke", *reach("/home/u/runs/r1/smoke/ab12", cat, refused)),
        ("empty-input", None,
         "empty-input check: with its input empty the mode exited 0 and wrote summary.json. A "
         "created mode must not fabricate, simulate or sample stand-in input data when its "
         "real input is missing or empty, nor report a result or a status in its place: it "
         "must stop with an error that names the missing input (a non-zero exit)"),
        ("adversarial", None,
         "adversarial case check: fix the mode, or change the case only with a dispute note "
         "in disputes/<id>.json with keys \"case\", \"why\", \"evidence\".\nthe mode finished "
         "(exit 0) on the case 'a folder with no plate CSV', declared to fail: it must stop "
         "with an error (a summary of plates nobody measured must not be reported) (what the "
         "mode did on this case is in the run directory's "
         "smoke-adversarial/85a9ac95b0674bfda9f48c4c: facts.json, summary.json, input-copies/, "
         "inputs/, work/)"),
        ("claim", None,
         "claim evidence check: given a claim that already holds no longer (the platform's "
         "case: the before-check finds it satisfied), the mode must stop with the honest "
         "result and change nothing, but it went on to change the input and kept an after-run"),
        ("platform", *reach("/home/u/runs/r1/cases/platform/ef56", cat, refused)),
        ("authored", *reach("/home/u/runs/r1/cases/authored/0a1b", cat)),
    ]


def test_six_findings_reach_the_builder_whole():
    """Six realistic findings, one a stage, three of them reaches, fit what a self-check
    fix-up carries (`fix_tier.SELF_CHECK_CHARS`): none is cut. A reach's fix is written
    once, and a later reach says what reached where.

    Mutation: repeating the fix with every reach → the message is cut."""
    from refactory_dsh import fix_tier, repair_budget

    six = _six()
    said = package_check.findings_text(six)
    lead = "self-check: the mode's agent reached outside its run folder. Fix and emit again."
    carried = fix_tier.self_check_facts([lead, "", said])["fix_now"]
    assert "the rest is in check.txt" not in carried and carried.endswith(said)
    assert said.count("A created mode's agents work only in their run folder") == 1
    assert said.count("The fix is the one given above") == 2
    for number, (stage, _exc, text) in enumerate(six, 1):
        assert f"{number}. {text.splitlines()[0][:200]}" in said
        assert f"evidence: {package_check._RECEIPTS[stage]} in the run directory" in said
    # What reads the findings back (`repair_budget.LISTED`) finds each of the six.
    assert len(repair_budget.LISTED.findall(said)) == 6


def test_repair_progress_reads_each_listed_finding(tmp_path):
    """Two rounds of a send-back that lists two findings: fixing one of the two is
    progress, fixing none is not, and a finding keeps its ids whether it is listed or
    told alone; with or without an adversarial case among them.

    Mutation: dropping the `LISTED` branch of `finding_ids_from_text` → fixing the
    empty-input finding beside a case looks stuck, and a real stall is not seen."""
    from refactory_dsh import repair_budget

    def ids(text: str) -> set[str]:
        return set(repair_budget.finding_ids_from_text(text, source="chk"))

    by_stage = {stage: (exc, text) for stage, exc, text in _six()}
    for pair in (("empty-input", "adversarial"), ("smoke", "empty-input")):
        both = package_check.findings_text([(stage, *by_stage[stage]) for stage in pair])
        first, second = (by_stage[stage][1] for stage in pair)
        assert len(repair_budget.LISTED.findall(both)) == 2
        assert ids(both) == ids(first) | ids(second) and ids(first) and ids(second)
        assert not ids(first) & ids(second)
        # Round 2: one of the two fixed (either), told alone → progress.
        assert repair_budget.has_progress(ids(both), ids(second))
        assert repair_budget.has_progress(ids(both), ids(first))
        # Round 2: nothing fixed (the same list, in a longer message) → no progress.
        again = "self-check: something. Fix and emit again.\n\n" + both + "\n\n## Brief\nx"
        assert not repair_budget.has_progress(ids(both), ids(again))
        # Round 2: the other finding surfaced beside one still open → that one is not new.
        assert ids(first) <= ids(both)


def test_the_smoke_headline_names_the_check_that_failed_after_a_passing_run(tmp_path):
    """The run on the brief's samples passed and the claim's evidence did not: the
    send-back's headline says so, not "the mode failed when run on the brief's samples".
    It is said in the message only: no receipt gains a key for it.

    Mutation: `after_smoke_says` returning "" → the generic sentence leads the send-back."""
    from refactory_dsh import claim_check, empty_input as empty, hygiene

    said = package_check.after_smoke_says("smoke", claim_check.Finding(
        {"status": "finding", "reason": "its run on the brief's sample kept no before-run"}))
    assert said == ("the mode ran on the brief's samples, but its evidence for its claim "
                    "was missing or wrong: its run on the brief's sample kept no before-run")
    assert package_check.after_smoke_says("smoke", hygiene.Finding(
        {"status": "finding", "reason": "the run's change touches a.py"})).startswith(
        "the mode ran on the brief's samples, but its change went outside its declared")
    # Any other failure keeps the headline its receipt gives (`stage_says`).
    assert package_check.after_smoke_says("smoke", ValueError("the mode crashed")) == ""
    assert package_check.after_smoke_says("claim", claim_check.Finding({"reason": "x"})) == ""
    assert package_check.after_smoke_says("empty-input", empty.Finding({"reason": "x"})) == ""


# ── a denied write that was blocked: a note the person reads ──────────────────

def test_a_blocked_write_in_the_smoke_run_reaches_the_report(tmp_path, project, plates,
                                                            monkeypatch, capsys):
    """Through the real check: the smoke's run had a call the confinement blocked. The
    check passes (no send-back), the note is on the smoke's final receipt, and the person
    reads it as one advisory line: a run warning, and in create's report.

    Mutation: not carrying `reach_notes` into the smoke's final receipt → no line."""
    from refactory_dsh import reach_scan, target_guard

    held = f"bash touch /opt/x {reach_scan.FENCE_HELD}"
    monkeypatch.setattr(reach_scan, "scan", lambda run: (
        [], [held] if Path(run).parent.name == "smoke" else []))
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    smoke = ctx.read_json("smoke.json")
    assert smoke["status"] == "pass" and smoke["reach_notes"] == [held]
    capsys.readouterr()
    created = create_ops.result_payload(ctx, {}, package_dir=str(tmp_path))
    lines = [line for line in created["warnings"] if "confinement" in line]
    assert len(lines) == 1 and lines[0].startswith(
        "advisory: the confinement blocked 1 call by the mode's agents")
    assert "/opt/x" in lines[0] and "Recorded in smoke.json" in lines[0]
    assert "reached outside" not in lines[0] and "run fence" not in lines[0]
    assert f"{target_guard.WARNING}{lines[0]}" in capsys.readouterr().err


def test_blocked_writes_of_several_runs_are_one_line(tmp_path):
    from refactory_dsh import reach_scan

    ctx = nn.RunContext(tmp_path, facts={"name": NAME}, enforce_writes=False)

    def report() -> list[str]:
        created = create_ops.result_payload(ctx, {}, package_dir=str(tmp_path))
        return [line for line in created.get("warnings") or () if "confinement" in line]

    assert report() == []
    held = [f"bash touch /opt/x{n} {reach_scan.FENCE_HELD}" for n in range(3)]
    ctx.write_json("smoke.json", {"ok": True, "status": "pass", "reach_notes": held[:2]})
    ctx.write_json("platform-cases.json", {"status": "pass", "reach_notes": held[1:]})
    warnings = report()
    assert len(warnings) == 1
    assert warnings[0].startswith("advisory: the confinement blocked 3 calls")
    assert "/opt/x0" in warnings[0] and "/opt/x1" in warnings[0] and "(and 1 more)" in warnings[0]
    assert "Recorded in smoke.json, platform-cases.json" in warnings[0]


def _stopped_cases(monkeypatch, *, first_only: bool = False) -> list[str]:
    """Make each adversarial case's run end stopped by the platform (every run of it, or
    only its first with ``first_only``); returns the case runs made, by folder."""
    runs: list[str] = []
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        if "smoke-adversarial" not in str(workdir):
            return real(identifier, workdir, **kwargs)
        runs.append(str(workdir))
        if first_only and len(runs) > 1:
            return real(identifier, workdir, **kwargs)
        return sandbox.SandboxResult(ok=False, timed_out=True, returncode=-9,
                                     timeout_kind="inactivity", elapsed_s=300.0)

    monkeypatch.setattr(sandbox, "smoke", smoke)
    return runs


def test_cases_that_all_end_unjudged_run_once_more_and_are_then_unjudged(
        tmp_path, project, plates, monkeypatch):
    """Every declared case ended unjudged (stopped by the platform): the cases run once
    more, and when that run is unjudged too the receipt says ``unjudged`` with each case
    and its reason, and the check's result says it is a draft and lists them. Never a
    send-back.

    Mutation: drop the re-run in `package_check._run_stages` → one case run, not two.
    Mutation: `"inconclusive"` for all-unjudged in `create_ops.judge_adversarial` → no
    ``unjudged`` status and no list."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    runs = _stopped_cases(monkeypatch)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    assert len(runs) == 2, runs  # the one declared case, and its one re-run
    receipt = ctx.read_json(adversarial.RECEIPT)
    assert receipt["status"] == "unjudged"
    assert receipt["unjudged_cases"] == [{
        "name": "a folder with no plate CSV",
        "reason": "the case 'a folder with no plate CSV' was stopped before it ended"}]
    assert ("the adversarial cases: unjudged (draft: a folder with no plate CSV: the case "
            "'a folder with no plate CSV' was stopped before it ended)") in result.stdout


def test_cases_judged_on_their_re_run_pass(tmp_path, project, plates, monkeypatch):
    """The re-run is a real second chance: cases the platform stopped the first time and
    that are judged the second time pass as judged, and nothing is a draft.

    Mutation: judge the first outcome again instead of the re-run's → still unjudged."""
    from refactory_dsh import package_delivery

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    runs = _stopped_cases(monkeypatch, first_only=True)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert result.ok, result.stdout
    assert len(runs) == 2, runs
    receipt = ctx.read_json(adversarial.RECEIPT)
    assert receipt["status"] == "pass" and "unjudged_cases" not in receipt
    assert "the adversarial cases: pass" in result.stdout
    assert package_delivery.unjudged_draft(ctx.workdir) is None


def test_unjudged_rerun_skipped_when_another_stage_failed(
        tmp_path, project, plates, monkeypatch):
    """When another stage already failed, the unjudged re-run is skipped: the attempt
    is going back anyway, so doubling the adversarial suite wastes time.

    Mutation: remove ``and not failures`` from the unjudged gate in
    ``package_check._run_stages`` → two adversarial runs instead of one."""
    from test_empty_input_check import REPORTS_NONE

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REPORTS_NONE), plates)
    runs = _stopped_cases(monkeypatch)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert not result.ok
    assert result.payload["stage"] == "empty-input"
    assert len(runs) == 1, f"expected 1 adversarial run (no re-run), got {len(runs)}"


def test_a_package_whose_cases_were_never_judged_is_delivered_as_a_draft(
        tmp_path, project, plates, monkeypatch):
    """The delivery of a package whose trial cases all stayed unjudged: a draft, not
    installed, whose note and README say so and list each unjudged case with its reason.

    Mutation: drop `unjudged_draft` from `package_delivery.install_package` → installed."""
    from refactory_dsh import package_delivery

    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _stopped_cases(monkeypatch)
    assert package_check.check(ctx, attempt="a1").ok
    case = ("a folder with no plate CSV: the case 'a folder with no plate CSV' was stopped "
            "before it ended")
    draft = package_delivery.unjudged_draft(ctx.workdir)
    assert draft == {"unresolved": [], "reason": (
        f"none of its trial cases could be judged, after one re-run of each ({case})")}
    # The report says it is a draft before anything is delivered (`report_created`).
    repo = tmp_path / "package-repo"
    monkeypatch.setattr(package_delivery, "_kept", lambda ctx: (
        SimpleNamespace(path=str(repo)), str(ctx.facts["commit"]), "<the branch>"))
    from refactory_dsh import repo_change
    monkeypatch.setattr(repo_change, "report",
                        lambda ctx, name, payload, record=False: payload)
    created = json.loads(package_delivery.report_created(ctx, require=lambda ctx: None)["created"])
    assert created["draft"] is True and case in created["draft_reason"]
    assert created["installed"] is False
    monkeypatch.setattr(package_delivery, "_kept", lambda ctx: (None, "a" * 40, "<the branch>"))
    produced = package_delivery.install_package(ctx)
    assert produced["install_result"] == package_delivery.DELIVERED_DRAFT
    assert "delivered as draft" in produced["install_note"] and case in produced["install_note"]
    assert not (registry.workspace_root(project) / NAME).exists()
    readme = (Path(produced["draft_path"]) / "README.md").read_text()
    assert f"This package was delivered as a draft: none of its trial cases could be judged, " \
           f"after one re-run of each ({case})." in readme
    report = ctx.read_json("create.json")
    assert report["draft"] is True and report["installed"] is False
    assert case in report["draft_reason"]


def test_the_draft_says_re_run_only_when_the_cases_were_run_again(tmp_path):
    """The delivery says "after one re-run" only when the check's receipt says the cases
    were run again (``rerun``), and nothing is a draft when they were judged."""
    from refactory_dsh import package_delivery

    case = {"name": "an empty folder", "reason": "the case was stopped before it ended"}
    receipt = tmp_path / "adversarial.json"
    receipt.write_text(json.dumps({"status": "unjudged", "unjudged_cases": [case]}))
    listed = "(an empty folder: the case was stopped before it ended)"
    assert package_delivery.unjudged_draft(tmp_path)["reason"] == (
        f"none of its trial cases could be judged {listed}")
    receipt.write_text(json.dumps({"status": "unjudged", "unjudged_cases": [case],
                                   "rerun": True}))
    assert package_delivery.unjudged_draft(tmp_path)["reason"] == (
        f"none of its trial cases could be judged, after one re-run of each {listed}")
    receipt.write_text(json.dumps({"status": "inconclusive", "cases": [case]}))
    assert package_delivery.unjudged_draft(tmp_path) is None


@pytest.mark.parametrize("when", ["first", "re-run"])
def test_a_write_into_the_input_during_a_case_goes_back_whichever_run_made_it(
        when, tmp_path, project, plates, monkeypatch):
    """A write into the person's input while an adversarial case runs is a SAFE send-back,
    in the case's first run and in its re-run alike: the re-run happens after the check
    read its input windows, so the cases' window is read again after it.

    Mutation: drop the window check after the re-run in `package_check._run_stages` → a
    write during the re-run passes, as unjudged."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    runs: list[str] = []
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        if "smoke-adversarial" not in str(workdir):
            return real(identifier, workdir, **kwargs)
        runs.append(str(workdir))
        if len(runs) == (1 if when == "first" else 2):
            (Path(plates) / "written-by-the-run.csv").write_text("well,value\nX1,0.9\n")
        return sandbox.SandboxResult(ok=False, timed_out=True, returncode=-9,
                                     timeout_kind="inactivity", elapsed_s=300.0)

    monkeypatch.setattr(sandbox, "smoke", smoke)
    result = package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK)
    assert len(runs) == (1 if when == "first" else 2)
    assert not result.ok and result.payload["gate"] == "SAFE", result.stdout
    assert "modified the person's input" in result.stdout
    assert "written-by-the-run.csv" in result.stdout
    if when == "re-run":
        assert result.payload["stage"] == "adversarial"
        assert result.stdout.startswith("the adversarial cases' run modified the person's input")
        assert ctx.read_json(adversarial.RECEIPT)["status"] == "input_changed"


def test_check_result_carries_gate_on_failure(tmp_path, project, plates, monkeypatch):
    """A failed check result carries its one gate in ``payload["gate"]``; its own output,
    which is what gets classified, does not name it (the line the builder reads is added
    by the build loop, after classification)."""
    files = {k: v for k, v in plate_files(NAME, REFUSES).items() if k != "README.md"}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok
    assert result.payload["gate"] == "SOUND" and result.payload["gate"] in package_check.GATES
    assert package_check.GATE_PREFIX not in result.stdout
