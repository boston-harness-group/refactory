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

from refactory_dsh import (create_ops, empty_input, input_guard, nn, package_check, registry,
                           sandbox, worktree)
from refactory_dsh.run import BuildLoopStop
from test_empty_input_check import FABRICATES, REFUSES, plate_files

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


def test_a_readme_problem_goes_back_before_anything_runs(tmp_path, project, plates,
                                                         monkeypatch):
    files = {**plate_files(NAME, REFUSES), "README.md": "# plate_pkg\n\nIt summarises.\n"}
    ctx = _run(tmp_path, monkeypatch, files, plates)
    ctx.write_json("smoke.json", {"status": "pass", "note": "an earlier attempt's"})
    ran = []
    monkeypatch.setattr(create_ops, "smoke", lambda *a, **k: ran.append(1))
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.returncode == 1
    assert result.payload["stage"] == "structure"
    assert "README is missing sections" in result.stdout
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
    """The smoke's mode writes ``text`` into the person's ``path`` (past its copies)."""
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        before = path.stat().st_mtime_ns
        path.write_text(text)
        os.utime(path, ns=(before + 10**9, before + 10**9))
        return real(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", smoke)


def test_a_smoke_that_writes_into_the_persons_input_goes_back(tmp_path, project, plates,
                                                              monkeypatch):
    """C18: a write into the original goes back to the builder, and the damage is the
    run's record."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _writes_into(plates / "p1.csv", "well,value\nA1,9\n", monkeypatch)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok
    assert result.payload["stage"] == "smoke"
    assert "the smoke run modified the person's input" in result.stdout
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
    env = {**os.environ, "PATH": prepared["env"]["PATH"]}
    done = subprocess.run([str(command)], cwd=clone, env=env, capture_output=True, text=True,
                          timeout=300, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "passes the structural check" in done.stdout
    (clone / "README.md").write_text("# plates\n")  # not committed
    done = subprocess.run([str(command)], cwd=clone, env=env, capture_output=True, text=True,
                          timeout=300, check=False)
    assert done.returncode == 1
    assert "README is missing sections" in done.stdout
    # Its view lives in the clone's own folder, which never reaches the change.
    assert (clone / ".refactory" / "package-check" / "view").is_dir()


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
    done = subprocess.run([str(tmp_path / "node" / "bin" / package_check.COMMAND)], cwd=clone,
                          env={**os.environ, "PATH": prepared["env"]["PATH"]},
                          capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == (1 if blocks else 0), done.stdout + done.stderr
    assert ("README is missing sections" in done.stdout) is blocks


def test_the_clone_gets_the_command_only_on_a_package_run(tmp_path, monkeypatch):
    from refactory_dsh import clones, targeted_tests

    installed = []
    monkeypatch.setattr(clones, "_prepare", lambda *a, **k: {"path": "p", "base": "b", "env": {}})
    monkeypatch.setattr(targeted_tests, "install", lambda *a: None)
    monkeypatch.setattr(package_check, "install", lambda *a: installed.append(a[3]))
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
                        lambda ctx, *, attempt="": attempts.append(attempt) or FAILED)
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
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="": sandbox.SandboxResult(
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

    def passing(ctx, *, attempt=""):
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
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="": FAILED)
    verdict = design_ops.check_artifact(ctx, check_attempt="a1")
    assert verdict == "reloop" and "README is missing" in verdict.reason


def test_the_package_self_check_is_the_whole_package_check(tmp_path, monkeypatch):
    """`prepare_check`'s self-check on a package attempt is the whole package check -- the
    structure, the smoke on the brief's samples and the empty-input run -- under its own
    attempt label: what fails goes back as a fix-up naming the stage, spending no attempt;
    a pass goes on to the reviews. No test command runs."""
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
    assert verdict == "reloop"
    assert verdict.reason.startswith("self-check fix-up 1 of 2: the mode failed when run on "
                                     "the brief's samples, before any review ran")
    assert "is not a git repository" in verdict.reason
    assert ctx.facts["self_check_fixup_count"] == 1 and "attempts_used" not in ctx.facts
    verdict = design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a2")
    assert verdict.reason.startswith("self-check fix-up 2 of 2: the package check found "
                                     "problems in its structure")
    assert design_ops._fixup_self_check(ctx, package_check.COMMAND, 180, {}, "", "a3") == "proceed"
    assert labels == ["a1.self", "a2.self", "a3.self"]
    entries = design_ops._self_checks(ctx)
    assert [(e["outcome"], e["stage"]) for e in entries] == [
        ("fixup", "smoke"), ("fixup", "structure"), ("pass", "pass")]
    assert entries[-1]["selection"] == [package_check.COMMAND]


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
    """Count the smoke runs the package check makes (the new mode's, then the empty-input
    run's, each one `sandbox.smoke` call)."""
    calls: list[str] = []
    real = sandbox.smoke

    def smoke(identifier, workdir, **kwargs):
        calls.append(str(workdir))
        return real(identifier, workdir, **kwargs)

    monkeypatch.setattr(sandbox, "smoke", smoke)
    return calls


def test_the_check_reuses_the_self_checks_smoke_on_the_same_commit(tmp_path, project, plates,
                                                                    monkeypatch):
    """The check beside the reviews stands on the self-check's smoke and empty-input run
    when it checks the very tree the self-check passed, with the same samples, settings
    and input: one smoke per round, the receipts restored and the reuse recorded. The
    structure is checked again."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    calls = _counting_smokes(monkeypatch)
    assert package_check.check(ctx, attempt="a1" + package_check.SELF_CHECK).ok
    ran = len(calls)
    assert ran >= 1
    smoke = ctx.read_json("smoke.json")
    result = package_check.check(ctx, attempt="a1")
    assert result.ok, result.stdout
    assert len(calls) == ran, "the check ran the smoke again"
    assert result.payload["reused_from"] == "a1.self"
    assert "were the self-check's, a1.self" in result.stdout
    assert ctx.read_json("smoke.json") == smoke
    assert ctx.read_json(empty_input.RECEIPT)["status"] == "pass"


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
    assert len(calls) == 2 * ran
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
