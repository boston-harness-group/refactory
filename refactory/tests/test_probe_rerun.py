"""The verifier's probes are files, rerun by deterministic code (`probe_rerun`).

A PROBED claim without a probe file of its own is UNVERIFIED (the coverage rule's
re-run, then advisory); a probe file that fails is a blocking defect; one that passes
verifies its requirement. The rerun happens in a scratch checkout of the attempt, never
the run's worktree or the verifier's workspace, within a total cap.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import clones, design_ops, judges, nn, probe_rerun, worktree
from refactory_dsh.design import DesignMode
from refactory_dsh.verification import DESIGN_VERIFIER_PROMPT
from refactory_dsh.workspace import ROOT


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _repo(path: Path) -> tuple[str, str]:
    """A target with a base commit (calc and its test) and an attempt that changes calc."""
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@t")
    _git(path, "config", "user.name", "t")
    # The base's double is wrong (5 for 2) and the attempt fixes it: a probe that calls it
    # tells the two apart by behaviour, not by reading the source.
    (path / ".gitignore").write_text("lib/\n")
    (path / "calc.py").write_text("def double(x):\n    return x + x + 1\n")
    (path / "tests").mkdir()
    (path / "tests" / "test_calc.py").write_text(
        "from calc import double\n\n\ndef test_double():\n    assert double(2) == 4\n")
    # A package of its own in a subdirectory project, as refactory's is: importable only
    # with that project's root on the import path, never from the checkout's root.
    (path / "proj" / "mypkg").mkdir(parents=True)
    (path / "proj" / "pyproject.toml").write_text('[project]\nname = "mypkg"\nversion = "0"\n')
    (path / "proj" / "mypkg" / "__init__.py").write_text("def triple(x):\n    return 3 * x\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "base")
    base = _git(path, "rev-parse", "HEAD")
    (path / "calc.py").write_text("def double(x):\n    return 2 * x  # attempt\n")
    _git(path, "commit", "-qam", "attempt")
    return base, _git(path, "rev-parse", "HEAD")


def _setup(tmp_path: Path, monkeypatch, report: str, probes: dict[str, str],
           judgment: str = '{"verdict": "proceed", "must_fix": [], "follow_ups": []}',
           prepared: list | None = None) -> nn.RunContext:
    """A design run directory after the verifier: its report, its probe files in its
    workspace clone, the three reviews and the QA judge's verdict. `clones._prepare` makes
    a plain clone (at the base or the attempt) and records each call in ``prepared``."""
    target = tmp_path / "target"
    base, head = _repo(target)
    run = tmp_path / "run"
    run.mkdir()
    (run / worktree.RECORD).parent.mkdir(parents=True, exist_ok=True)
    (run / worktree.RECORD).write_text(json.dumps({
        "path": str(target), "branch": "b", "base": base, "head": head,
        "target": str(target), "run": str(run)}))
    verifier = run / ROOT / "verifier" / "repo"
    (verifier / probe_rerun.PROBES).mkdir(parents=True)
    for name, text in probes.items():
        (verifier / probe_rerun.PROBES / name).write_text(text)

    def prepare(workdir, root, of, *, facts, command_timeout_s, budget=None):
        repo = Path(root) / "repo"
        if prepared is not None:
            prepared.append(of)
        if not repo.exists():
            clones.clone_shared(target, repo, base if of == "base" else head)
        return {"path": str(repo), "env": {}}

    monkeypatch.setattr(clones, "_prepare", prepare)
    ctx = nn.RunContext(run, facts={})
    ctx.write_text("reviews/verification.md", report)
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    return ctx


def _run(tmp_path: Path, monkeypatch, report: str, probes: dict[str, str],
         judgment: str = '{"verdict": "pass", "must_fix": [], "follow_ups": [], "corrections": []}',
         prepared: list | None = None) -> nn.RunContext:
    """`_setup`, then `run_probes` in a scratch checkout of the attempt."""
    ctx = _setup(tmp_path, monkeypatch, report, probes, judgment, prepared)
    record = json.loads(ctx.read_text(worktree.RECORD))
    target, base, head = Path(record["target"]), record["base"], record["head"]
    run = Path(ctx.workdir)
    probes_dir = run / probe_rerun.PROBES
    probes_dir.mkdir(parents=True, exist_ok=True)
    verifier_probes = run / ROOT / "verifier" / "repo" / probe_rerun.PROBES
    if verifier_probes.is_dir():
        import shutil
        for f in verifier_probes.iterdir():
            if f.is_file():
                shutil.copyfile(f, probes_dir / f.name)
    checkout = run / "rerun_checkout"
    if not checkout.exists():
        clones.clone_shared(target, checkout, head)
    def reset(path):
        probe_rerun.reset_checkout(path)
    results = probe_rerun.run_probes(
        probes_dir, checkout, report, base=base, reset=reset,
        check=str(record.get("check", "")))
    probe_rerun.write_results(run, results)
    return ctx


REPORT = "#### Requirement: R1\n- Failure points: PROBED {}\n\nVERDICT: PASS\n"
OWN_PROBE = ("# R1: double at the last element; expected 2*x\nimport inspect\nfrom calc import double\n"
             "assert double(3) == 6\nassert '# attempt' in inspect.getsource(double)\n")


def test_a_probe_runs_in_the_sandbox_with_its_own_environment(tmp_path, monkeypatch):
    """A probe is model-authored code, so it runs the way base_check runs reverted code.

    `sandbox.run_command` bounds it (CPU and file-size limits, the process group stopped
    at the deadline, no stdin) and watches for it leaving its checkout; the probe keeps
    the environment and HOME the rerun built for it.
    """
    from refactory_dsh import sandbox

    seen = {}
    real = sandbox.run_command

    def spy(command, **kwargs):
        seen.update(kwargs, command=command)
        return real(command, **kwargs)

    monkeypatch.setattr(sandbox, "run_command", spy)
    code, output = probe_rerun._run_one(
        ["sh", "-c", "echo probed"], tmp_path, {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}, 30)
    assert (code, output.strip()) == (0, "probed")
    assert seen["exact_env"] is True and seen["env"]["HOME"] == str(tmp_path)
    assert seen["worktree_root"] == tmp_path and seen["workdir"] == tmp_path


def test_a_probe_that_leaves_its_checkout_says_so(tmp_path):
    """The sandbox's cwd watch reaches the probe's output, where the reviewers see it."""
    from refactory_dsh import sandbox

    result = sandbox.SandboxResult(ok=True, returncode=0, stdout="ran\n", cwd_outside="/elsewhere")
    original = sandbox.run_command
    try:
        sandbox.run_command = lambda *a, **k: result
        code, output = probe_rerun._run_one(["true"], tmp_path, {}, 5)
    finally:
        sandbox.run_command = original
    assert code == 0 and "left its checkout for /elsewhere" in output


def test_a_probe_timeout_is_reported_as_timed_out(tmp_path):
    code, _ = probe_rerun._run_one(["sh", "-c", "sleep 30"], tmp_path,
                                   {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}, 1)
    assert code is None


def test_ignored_files_do_not_survive_from_one_probe_to_the_next(tmp_path):
    """One probe must not change the next one's result through a gitignored path.

    `clones._clean` keeps ignored files (build caches); between probes that let a file
    under a gitignored directory such as reviews/ leak. Installed environments stay.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / ".gitignore").write_text("/scratch/\n.venv/\n")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    probes = tmp_path / "probes"
    probes.mkdir()
    (probes / "R1-1.sh").write_text("#!/bin/sh\n# R1: leaves state\nmkdir -p scratch .venv\n"
                                    "echo leak > scratch/leak.txt\necho env > .venv/kept.txt\n"
                                    "[ -f a.py ]\n")
    (probes / "R2-1.sh").write_text("#!/bin/sh\n# R2: must start clean\n[ ! -f scratch/leak.txt ]\n")

    results = probe_rerun.run_probes(probes, repo, "", base=base,
                                     env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
                                     reset=probe_rerun.reset_checkout)
    status = {entry["file"]: entry["status"] for entry in results["probes"]}
    assert status == {"R1-1.sh": "pass", "R2-1.sh": "pass"}, results["probes"]
    assert (repo / ".venv" / "kept.txt").exists(), "an installed environment must be kept"


def test_the_graph_and_the_cli_reset_probe_checkouts_with_ignored_files(monkeypatch):
    """The CLI's probe replay uses the reset that drops ignored files."""
    import inspect

    from refactory_dsh import cli

    assert "reset=probe_rerun.reset_checkout" in inspect.getsource(cli)


def test_a_probe_that_checks_nothing_is_unverified_not_a_pass(tmp_path, monkeypatch):
    """`print("ok")` exits 0. Without a floor, "every probe passed" says nothing.

    A probe is model-authored, so a pass only counts when the file contains a check of
    its own.
    """
    probe = '# R1: nothing\nprint("ok")\n'
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    results = probe_rerun.read_results(ctx)
    assert results["probes"][0]["status"] == "no_check", results["probes"][0]
    assert [item["id"] for item in results["unverified"]] == ["R1"]
    assert "without checking anything" in results["unverified"][0]["why"]


def test_a_probe_whose_run_collected_nothing_is_unverified(tmp_path, monkeypatch):
    """A pytest probe whose only test is skipped exits 0 and checks nothing."""
    probe = ("# R1: skipped\nimport pytest\n\n\n"
             "@pytest.mark.skip(reason='x')\ndef test_it():\n    assert False\n")
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    results = probe_rerun.read_results(ctx)
    assert results["probes"][0]["status"] == "no_check", results["probes"][0]
    assert [item["id"] for item in results["unverified"]] == ["R1"]


def test_an_exit_status_is_not_a_check_of_the_probes_own(tmp_path, monkeypatch):
    """`sys.exit(pytest(<existing test>))` is the obvious way to write the one thing a
    probe may not be, and it used to satisfy the own-check rule."""
    probe = ("# R1: reuse by exit status\nimport subprocess, sys\n"
             "sys.exit(subprocess.run([sys.executable, '-m', 'pytest', '-q',\n"
             "    'tests/test_calc.py::test_double']).returncode)\n")
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    results = probe_rerun.read_results(ctx)
    assert results["probes"][0]["existing_tests"] == ["tests/test_calc.py::test_double"]
    assert [item["id"] for item in results["unverified"]] == ["R1"]


def test_a_bare_exit_127_does_not_excuse_a_failing_probe(tmp_path, monkeypatch):
    """Exit 127 alone is not evidence of a missing command.

    A probe whose last line is `exit 127` would otherwise mark itself "environment",
    which `defects` skips — a blocking check any probe could opt out of.
    """
    probe = ("#!/bin/sh\n# R1: self-exempting\n"
             "python3 -c 'import calc; assert calc.double(2) == 99' || exit 127\n")
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.sh"), {"R1-1.sh": probe})
    results = probe_rerun.read_results(ctx)
    entry = results["probes"][0]
    assert entry["status"] == "fail", entry
    assert "environment" not in entry, entry
    assert [item["where"] for item in probe_rerun.defects(results)] == ["reviews/probes/R1-1.sh"]


def test_a_named_missing_command_is_still_an_environment_failure(tmp_path, monkeypatch):
    """The downgrade still applies when the output names what was not found."""
    probe = "#!/bin/sh\n# R1: missing tool\nthis-command-does-not-exist --version\n"
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.sh"), {"R1-1.sh": probe})
    entry = probe_rerun.read_results(ctx)["probes"][0]
    assert entry["status"] == "environment", entry
    assert "this-command-does-not-exist" in entry["environment"]


def test_a_probe_that_only_runs_an_existing_test_is_unverified(tmp_path, monkeypatch):
    probe = "#!/bin/sh\n# R1: reuse\npytest -q tests/test_calc.py::test_double\n"
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.sh"), {"R1-1.sh": probe})
    results = probe_rerun.read_results(ctx)
    assert results["probes"][0]["existing_tests"] == ["tests/test_calc.py::test_double"]
    assert "only invokes tests the repository already had" in results["unverified"][0]["why"]
    assert design_ops.gate_judges(ctx) == "proceed"


def test_a_probe_that_imports_and_calls_an_existing_test_is_unverified(tmp_path, monkeypatch):
    probe = "# R1: reuse\nfrom tests.test_calc import test_double\ntest_double()\n"
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    assert [item["id"] for item in probe_rerun.read_results(ctx)["unverified"]] == ["R1"]


def test_a_script_pytest_cannot_run_as_a_test_is_unverified_not_a_defect(tmp_path, monkeypatch):
    """A .py probe with a test_* name in it is run under pytest; when pytest finds
    nothing it can run (a method, a helper with arguments) it exits 5 or 1 with a missing
    fixture. That says the probe checked nothing, not that the change is wrong."""
    method = ("# R1: a checker class\nfrom calc import double\n\n\nclass Checker:\n"
              "    def __init__(self):\n        self.n = 2\n\n"
              "    def test_case(self):\n        assert double(self.n) == 4\n\n\n"
              "Checker().test_case()\n")
    helper = ("# R2: a helper\nfrom calc import double\n\n\n"
              "def test_value(v):\n    assert double(v) == 2 * v\n\n\ntest_value(3)\n")
    report = REPORT.format("reviews/probes/R1-1.py") + "\n" + REPORT.format(
        "reviews/probes/R2-1.py").replace("R1", "R2")
    ctx = _run(tmp_path, monkeypatch, report, {"R1-1.py": method, "R2-1.py": helper})
    results = probe_rerun.read_results(ctx)
    statuses = {entry["file"]: entry["status"] for entry in results["probes"]}
    assert statuses == {"R1-1.py": "no_check", "R2-1.py": "no_check"}, results["probes"]
    assert probe_rerun.defects(results) == []


def test_a_pytest_probe_whose_assertion_fails_is_still_a_defect(tmp_path, monkeypatch):
    """The pytest exceptions above must not excuse a real failure."""
    probe = ("# R1: double under pytest\nfrom calc import double\n\n\n"
             "def test_double():\n    assert double(3) == 7\n")
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    results = probe_rerun.read_results(ctx)
    assert results["probes"][0]["status"] == "fail", results["probes"][0]
    assert [item["where"] for item in probe_rerun.defects(results)] == ["reviews/probes/R1-1.py"]


def test_a_pytest_probe_that_cannot_import_the_change_is_still_a_defect(tmp_path, monkeypatch):
    """pytest exits 2 when collection fails -- here because the function the brief asked
    for was never added. That is the probe's verdict on the change, not a probe pytest
    could not run, so it must still block."""
    probe = ("# R1: triple, which the brief asks for\nfrom calc import triple\n\n\n"
             "def test_triple():\n    assert triple(2) == 6\n")
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    results = probe_rerun.read_results(ctx)
    assert (results["probes"][0]["status"], results["probes"][0]["exit_code"]) == ("fail", 2)
    assert [item["where"] for item in probe_rerun.defects(results)] == ["reviews/probes/R1-1.py"]


def test_a_timed_out_probe_is_a_blocking_defect():
    results = {"per_probe_s": 120, "probes": [
        {"file": "R1-1.sh", "requirement": "R1", "status": "timed_out", "exit_code": None,
         "tail": "still going", "existing_tests": [], "header": "R1: hangs"}]}
    [item] = probe_rerun.defects(results)
    assert "timed out after 120 s" in item["what"] and judges.blocks(item)


def test_a_passing_probe_file_verifies_its_requirement(tmp_path, monkeypatch):
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"),
               {"R1-1.py": OWN_PROBE})
    results = probe_rerun.read_results(ctx)
    assert results["probes"][0]["status"] == "pass" and results["unverified"] == []
    assert results["probes"][0]["header"].startswith("R1: double at the last element")
    assert design_ops.gate_judges(ctx) == "proceed"


def test_the_rerun_uses_a_scratch_checkout_and_leaves_the_workspaces_untouched(tmp_path, monkeypatch):
    """The probe sees the attempt's commit and may write anywhere in its checkout; the
    run's worktree and the verifier's workspace are as they were."""
    probe = ("# R1: the attempt's code; expected 2 * x\nimport pathlib\n"
             "assert '2 * x' in pathlib.Path('calc.py').read_text()\n"
             "pathlib.Path('calc.py').write_text('broken')\npathlib.Path('junk.txt').write_text('x')\n")
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"),
               {"R1-1.py": probe, "R1-2.py": OWN_PROBE})
    assert [p["status"] for p in probe_rerun.read_results(ctx)["probes"]] == ["pass", "pass"]
    target = tmp_path / "target"
    assert _git(target, "status", "--porcelain") == ""
    verifier = ctx.workdir / ROOT / "verifier" / "repo"
    assert sorted(p.name for p in verifier.rglob("*") if p.is_file()) == ["R1-1.py", "R1-2.py"]
    scratch = Path(ctx.workdir) / "rerun_checkout"
    assert "2 * x" in (scratch / "calc.py").read_text() and not (scratch / "junk.txt").exists()


def test_the_total_cap_leaves_the_remaining_probes_unrun_and_advisory(tmp_path, monkeypatch):
    # Thread-local clock: each thread (head-side, base-side, main) gets its own counter
    # so the parallel base-revert rerun does not consume the head thread's tick budget.
    import threading
    _local = threading.local()

    def _clock():
        if not hasattr(_local, "n"):
            _local.n = 0
        _local.n += 1
        return 10_000.0 if _local.n > 2 else 0.0

    monkeypatch.setattr(probe_rerun.time, "monotonic", _clock)
    failing = "# R2: expected 7\nfrom calc import double\nassert double(3) == 7\n"
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"),
               {"R1-1.py": OWN_PROBE, "R2-1.py": failing})
    results = probe_rerun.read_results(ctx)
    assert [p["status"] for p in results["probes"]] == ["pass", "unrun"]
    assert probe_rerun.defects(results) == []
    text = ctx.read_text(probe_rerun.RESULTS_MD)
    assert "not run (advisory)" in text and f"{probe_rerun.PROBES_TOTAL_S} s" in text
    assert design_ops.gate_judges(ctx) == "proceed"


def test_the_verifier_is_told_to_save_each_probe_as_a_file():
    for text in ("reviews/probes/", "<requirement-id>-<n>.py", "<requirement-id>-<n>.sh",
                 "the requirement, the failure point and the expected outcome",
                 "must not just call an\nexisting repository test",
                 "Each PROBED line in reviews/verification.md names its\nprobe file"):
        assert text in DESIGN_VERIFIER_PROMPT, text


def test_replay_verifier_reruns_the_probes_and_prints_the_table(tmp_path, monkeypatch, capsys):
    import refactory_dsh.model as model_mod
    from refactory_dsh import cli

    work = tmp_path / "work"
    _repo(work)
    run_dir = tmp_path / "run"
    (run_dir / ".refactory").mkdir(parents=True)
    (run_dir / "brief.json").write_text('{"brief": "double"}')
    (run_dir / ".refactory" / "worktree.json").write_text(json.dumps({"path": str(work)}))

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def context(self):
            return {"worker_backend": "dsh", "provider": "p", "model": "m", "effort": "",
                    "routes_resolved": True}

        def complete(self, prompt, *, cwd, **kwargs):
            (Path(cwd) / probe_rerun.PROBES).mkdir(parents=True)
            (Path(cwd) / probe_rerun.PROBES / "R1-1.py").write_text(OWN_PROBE)
            return REPORT.format("reviews/probes/R1-1.py")

    monkeypatch.setattr(model_mod, "DshModelClient", FakeClient)
    assert cli.main(["replay-verifier", "--run-dir", str(run_dir), "--provider", "p",
                     "--model", "m"]) == 0
    out = capsys.readouterr().out
    assert "# Probe results" in out and "| R1-1.py | R1 | 0 | pass |" in out
    assert (run_dir / probe_rerun.RESULTS_MD).is_file()
    assert not (work / "reviews").exists() and (run_dir / probe_rerun.PROBES / "R1-1.py").is_file()


PACKAGE_REPORT = "#### Requirement: R1\n- Failure points: PROBED reviews/probes/R1-1.py\n\nVERDICT: PASS\n"


def test_the_projects_package_not_importable_is_could_not_run_not_a_defect(tmp_path, monkeypatch):
    """ModuleNotFoundError for the project's own package: the probe never reached the change.
    Listed for the person; not a defect, and the change is not sent back."""
    probe = "# R1: triple\nraise ModuleNotFoundError(\"No module named 'mypkg'\")\n"
    ctx = _run(tmp_path, monkeypatch, PACKAGE_REPORT, {"R1-1.py": probe})
    results = probe_rerun.read_results(ctx)
    [entry] = results["probes"]
    assert entry["status"] == "environment" and "mypkg" in entry["environment"]
    assert probe_rerun.defects(results) == [] and results["unverified"] == []
    table = ctx.read_text(probe_rerun.RESULTS_MD)
    assert "could not run (environment)" in table
    assert "## Could not run (environment, advisory)" in table and "Failing probes" not in table
    assert design_ops.gate_judges(ctx) == "proceed"


def test_a_missing_module_the_change_was_to_add_stays_a_defect(tmp_path, monkeypatch):
    """Only the project's own, existing package is the environment: a submodule or a module
    the checkout does not have is the probe's verdict on the change."""
    for missing in ("mypkg.added", "nothere"):
        probe = f"# R1: x\nimport {missing}\n"
        ctx = _run(tmp_path / missing, monkeypatch, PACKAGE_REPORT, {"R1-1.py": probe})
        [entry] = probe_rerun.read_results(ctx)["probes"]
        assert entry["status"] == "fail", missing
        assert len(probe_rerun.defects(probe_rerun.read_results(ctx))) == 1


def test_a_missing_interpreter_is_could_not_run(tmp_path):
    out = tmp_path / "probes"
    out.mkdir()
    (out / "R1-1.sh").write_text("#!/bin/sh\n# R1: x\nno-such-tool-xyz --version\n")
    target = tmp_path / "target"
    base, _ = _repo(target)
    results = probe_rerun.run_probes(out, target, PACKAGE_REPORT.replace(".py", ".sh"), base=base)
    [entry] = results["probes"]
    assert entry["status"] == "environment" and "no-such-tool-xyz" in entry["environment"]
    assert probe_rerun.defects(results) == []


def test_a_probe_importing_refactory_dsh_runs_from_the_scratch_checkout(tmp_path):
    """This repository: a scratch clone has no environment of its own; the probe runs with
    the check's interpreter (found in the source checkout) and imports refactory_dsh from
    the clone's sources, not an installed copy."""
    repo = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "repo"
    clones.clone_shared(repo, checkout, "HEAD")
    out = tmp_path / "probes"
    out.mkdir()
    (out / "R1-1.py").write_text(
        "# R1: refactory_dsh imports from the checkout\nimport sys\nimport refactory_dsh.probe_rerun as m\n"
        f"assert m.__file__.startswith({str(checkout)!r}), m.__file__\n")
    check = "pnpm test && .venv/bin/python -m pytest -q refactory/tests"
    env = {key: value for key, value in __import__("os").environ.items() if key != "PYTHONPATH"}
    env["PATH"] = "/usr/bin:/bin"
    results = probe_rerun.run_probes(out, checkout, PACKAGE_REPORT, base="HEAD", env=env,
                                     check=check, roots=[repo])
    [entry] = results["probes"]
    assert entry["status"] == "pass", entry["tail"]


# ── base-revert discrimination ──

#: Calls the changed function: 6 on the attempt, 7 on the base, so it fails there.
CALLING_PROBE = "# R1: double(3) is 6\nfrom calc import double\nassert double(3) == 6\n"
#: Carries its own copy of the logic: passes with or without the change.
COPYING_PROBE = "# R1: a copy of double works\ndef my_double(x):\n    return 2 * x\n\nassert my_double(3) == 6\n"
#: Declares preserved behaviour, and checks code the change does not touch.
PRESERVED_PROBE = "# R1: non-regression: triple is unchanged\nfrom mypkg import triple\nassert triple(2) == 6\n"


def _report(*claims: tuple[str, str]) -> str:
    """A verifier report: one PROBED line per (requirement, probe file)."""
    out: dict[str, list[str]] = {}
    for requirement, name in claims:
        out.setdefault(requirement, []).append(f"- Failure points: PROBED reviews/probes/{name}")
    return "".join(f"#### Requirement: {req}\n" + "\n".join(lines) + "\n\n" for req, lines in out.items()
                   ) + "VERDICT: PASS\n"


def test_the_verifier_is_told_never_to_reimplement_the_changed_functions():
    assert "never re-implement or copy their logic into the probe" in DESIGN_VERIFIER_PROMPT
    assert "by importing them from the\nworkspace" in DESIGN_VERIFIER_PROMPT


def _failing(file: str, requirement: str, header: str, tail: str) -> dict:
    return {"file": file, "requirement": requirement, "status": "fail", "exit_code": 1,
            "existing_tests": [], "header": header, "tail": tail}


#: A recorded run's first QA round: the judge proceeded, and the one probe that failed
#: tests an ask that, the judge found, cannot be met without breaking another ask.
REPLAY_PROBE = _failing("r1-1.py", "r1", "R1: a wrapped line never starts a finding",
                        "AssertionError: expected no findings, got 1")
REPLAY_ASK = "every form accepted today is still accepted (keep the existing tests passing)"
#: A brief whose two asks conflict: the output must stay byte-identical, and gain a field.
CLI_PROBE = _failing("r2-1.py", "r2", "R2: `tool list --json` output is unchanged",
                     "AssertionError: output differs: new key 'owner'")
CLI_ASK = "add an owner field to the output"
#: A probe that fails because the change is wrong, with no conflict behind it.
DEFECT_PROBE = _failing("r3-1.py", "r3", "R3: parse('') returns []",
                        "TypeError: 'NoneType' object is not iterable")


def _qa_round(tmp_path, probe: dict, dismissal: dict | None = None,
              must_fix: list | None = None, overwatch_dismisses: bool = True) -> nn.RunContext:
    """A QA round after the reviews: ``probe`` failed on rerun and the judge (C62: one
    judge) passed (or, with ``must_fix``, asked for a redo), dismissing what ``dismissal``
    names. ``overwatch_dismisses`` controls whether the dismissal appears in the verdict."""
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(probe_rerun.RESULTS_JSON,
                   json.dumps({"per_probe_s": 120, "probes": [probe], "unverified": []}))
    dismissed = [dismissal] if dismissal and overwatch_dismisses else []
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({
        "verdict": "redo" if must_fix else "pass", "must_fix": must_fix or [],
        "follow_ups": [], "corrections": [],
        "dismissed": dismissed}))
    return ctx


def _dismissal(failing: dict, **fields: str) -> dict:
    return {"source": "reviews/probe-results.md", "finding": f"{failing['file']} fails",
            "why": "meeting it breaks the other ask",
            "probe": f"reviews/probes/{failing['file']}", **fields}


ANOTHER_MUST_FIX = [{"source": "reviews/code-review.md", "where": "app.py:3", "what": "crashes",
                     "kind": "defect", "severity": "high", "breaks": "ask"}]


def test_a_redo_for_another_item_leaves_the_conflicting_probe_out_of_its_feedback(tmp_path):
    ctx = _qa_round(tmp_path, CLI_PROBE, _dismissal(CLI_PROBE, conflicts_with=CLI_ASK),
                    must_fix=ANOTHER_MUST_FIX)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "crashes" in verdict.reason
    assert "reviews/probes/r2-1.py" not in verdict.reason


def _gate_on(runtime: str, ctx: nn.RunContext) -> str:
    """``gate_judges``'s verdict on ``runtime``: the walker calls it in-process; the spine runs
    the gate's lowered command (`python -m refactory_dsh.run ...:gate_judges`) and routes on
    the last stdout line."""
    if runtime == "walker":
        return str(design_ops.gate_judges(ctx))
    import os
    import sys

    from refactory_dsh import lowering
    from refactory_dsh.run import NODE_ENV, WORKDIR_ENV

    state = DesignMode().state_dict()
    lowering.write_declarations(state, Path(ctx.workdir))
    command = lowering.to_workflow(state).nodes["gate_judges"].evaluator_command
    assert command.split()[:3] == ["python", "-m", "refactory_dsh.run"]
    env = {**os.environ, WORKDIR_ENV: str(ctx.workdir),
           NODE_ENV: json.dumps({"id": "gate_judges", "type": "GateNode"})}
    proc = subprocess.run([sys.executable, *command.split()[1:]], cwd=ctx.workdir, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return [line for line in proc.stdout.splitlines() if line.strip()][-1]


# ── a whole design run: the finding reaches the pull request with no extra agent call ──

COPY_REPORT = ("#### Requirement: R1\n- Failure points: PROBED reviews/probes/R1-1.py\n\n"
               "No blocking findings.\n\nVERDICT: PASS\n")
TOOL_COPY_PROBE = ("# R1: build prints built\ndef build():\n    return 'built'\n\n"
                   "assert build() == 'built'\n")


def _design_run_with_verifier(tmp_path: Path, verifier_answer: str):
    """A scripted design run (`test_follow_ups`'s) whose verifier, when it answers
    ``COPY_REPORT``, saves a probe that carries its own copy of the logic."""
    import sys

    from tests_support import (DESIGN_DOC_ANSWER, PITFALLS_ANSWER, RESEARCH_ANSWER, FakeModel,
                               git_repo, render)

    class Model(FakeModel):
        def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
            answer = super().complete(prompt, system=system, workdir=workdir, cwd=cwd, env=env,
                                      confine=confine)
            if answer.startswith(COPY_REPORT.split("\n\n")[0]) and cwd is not None:
                probes = Path(cwd) / probe_rerun.PROBES
                probes.mkdir(parents=True, exist_ok=True)
                (probes / "R1-1.py").write_text(TOOL_COPY_PROBE)
            return answer

    repo = git_repo(tmp_path / "repo")
    model = Model([RESEARCH_ANSWER, "one plan", DESIGN_DOC_ANSWER,
                   render({"tool.py": "def build():\n    print('built')\n"}),
                   "code review: ok", "qa: ok", verifier_answer])
    mode = DesignMode()
    state = mode.state_dict()
    state["knobs"]["pr"]["value"] = False
    mode.load_state_dict(state)
    run = mode.run(tmp_path / "run", model=model, verdicts={"gate_strategy": "proceed"},
                   task={"name": "nd_tool", "brief": "a tool", "check": f"{sys.executable} tool.py",
                         "target": str(repo)})
    return run, model


# ── C50: a probe's own error is not the product's defect ─────────────────────────────

#: A package as create builds one: its mode subclasses `nn.Mode`, its op raises on a bad input.
_PACKAGE_FILES = {
    "mode.py": "from refactory_dsh import nn\n\n\nclass Counter(nn.Mode):\n    name = 'counter'\n",
    "ops.py": ("import mode\n\n\ndef prepare(target):\n    if target < 1:\n"
               "        raise ValueError('target must be at least 1')\n    return target\n"),
}
#: d2_m6 (reviews/probes/R1-3.py): stand-ins for refactory_dsh, then the package's ops.
_STUB = ("import sys\nimport types\n\nnn_mod = types.ModuleType('refactory_dsh.nn')\n"
         "sys.modules.setdefault('refactory_dsh', types.ModuleType('refactory_dsh'))\n"
         "sys.modules['refactory_dsh'].nn = nn_mod\nsys.modules['refactory_dsh.nn'] = nn_mod\n\n")
STUBBED_PYTEST_PROBE = ("# R1: prepare works with a sample target\n" + _STUB + "from ops import prepare\n\n\n"
                        "def test_prepare():\n    assert prepare(3) == 3\n")
STUBBED_SCRIPT_PROBE = ("# R1: prepare works with a sample target\n" + _STUB + "from ops import prepare\n"
                        "assert prepare(3) == 3\n")


def _package_checkout(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "package"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    for name, text in _PACKAGE_FILES.items():
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "attempt")
    return repo, base


def _probe_package(tmp_path: Path, probes: dict[str, str]) -> dict:
    """Each probe run on the package on refactory's own interpreter, as a package run's are."""
    import sys

    repo, base = _package_checkout(tmp_path)
    out = tmp_path / "probes"
    out.mkdir()
    for name, text in probes.items():
        (out / name).write_text(text)
    env = {key: value for key, value in __import__("os").environ.items() if key != "PYTHONPATH"}
    return probe_rerun.run_probes(out, repo, "", base=base, env=env, python=sys.executable)


@pytest.mark.parametrize("probe", [STUBBED_PYTEST_PROBE, STUBBED_SCRIPT_PROBE],
                         ids=["pytest", "script"])
def test_a_probe_that_stubs_refactory_dsh_is_broken_not_a_defect(tmp_path, probe):
    """d2_m6: seven probes replaced refactory_dsh with an empty module, crashed on the
    stand-in at import (mode.py: AttributeError) and became the builder's must-fix items."""
    results = _probe_package(tmp_path, {"R1-1.py": probe})
    [entry] = results["probes"]
    assert entry["status"] == "probe_error", entry
    assert entry["probe_error"].startswith(
        "probe broken: it replaces refactory_dsh with a stand-in of its own")
    assert "AttributeError" in entry["probe_error"]
    assert probe_rerun.defects(results) == []
    table = probe_rerun.render(results)
    assert "probe broken (not counted)" in table and "## Broken probes" in table
    assert "Failing probes" not in table


def test_the_same_probe_without_its_stub_imports_refactory_dsh_and_passes(tmp_path):
    """The root cause: a package's probe runs on refactory's interpreter, so it needs no
    stand-in."""
    probe = STUBBED_PYTEST_PROBE.replace(_STUB, "")
    [entry] = _probe_package(tmp_path, {"R1-1.py": probe})["probes"]
    assert entry["status"] == "pass", entry["tail"]


def test_a_package_probe_whose_assertion_fails_is_still_a_defect(tmp_path):
    probe = ("# R1: prepare(3)\nfrom ops import prepare\n\n\n"
             "def test_prepare():\n    assert prepare(3) == 4\n")
    results = _probe_package(tmp_path, {"R1-1.py": probe})
    assert results["probes"][0]["status"] == "fail"
    assert len(probe_rerun.defects(results)) == 1


@pytest.mark.parametrize("probe", [
    "# R1: prepare(0) is rejected politely\nfrom ops import prepare\n\n\n"
    "def test_prepare_zero():\n    assert prepare(0) == 0\n",
    "# R1: prepare(0) is rejected politely\nfrom ops import prepare\nprepare(0)\n",
], ids=["pytest", "script"])
def test_a_crash_in_the_products_code_is_a_defect(tmp_path, probe):
    """The ValueError is raised in the package's ops.py: the product's, so a defect."""
    results = _probe_package(tmp_path, {"R1-1.py": probe})
    [entry] = results["probes"]
    assert entry["status"] == "fail", entry
    assert len(probe_rerun.defects(results)) == 1


@pytest.mark.parametrize("probe, kind", [
    ("# R1: x\nfrom ops import prepare\n\n\ndef test_it():\n    assert prepare(undefined_target) == 3\n",
     "NameError"),
    ("# R1: x\nimport pytest\nfrom ops import prepare\n\n\n@pytest.fixture\ndef target():\n"
     "    return {}['missing']\n\n\ndef test_it(target):\n    assert prepare(target) == 3\n",
     "KeyError"),
    ("# R1: x\nfrom ops import prepare\n\n\ndef test_it(:\n    assert prepare(3) == 3\n", "SyntaxError"),
], ids=["name-error", "fixture-error", "syntax-error"])
def test_a_probes_own_mistake_is_broken_not_a_defect(tmp_path, probe, kind):
    results = _probe_package(tmp_path, {"R1-1.py": probe})
    [entry] = results["probes"]
    assert entry["status"] == "probe_error", entry
    assert entry["probe_error"].startswith(f"probe broken: {kind} in the probe's own code")
    assert probe_rerun.defects(results) == []


def test_a_missing_attribute_of_the_product_stays_a_defect(tmp_path):
    """The probe uses what the change was to add, and the product lacks it."""
    probe = "# R1: x\nimport ops\n\n\ndef test_it():\n    assert ops.finish(3) == 3\n"
    results = _probe_package(tmp_path, {"R1-1.py": probe})
    assert results["probes"][0]["status"] == "fail"


def _broken_round(tmp_path: Path, commit: str = "c1", **facts) -> nn.RunContext:
    ctx = nn.RunContext(tmp_path / "run", facts={"commit": commit, **facts})
    probe_rerun.write_results(Path(ctx.workdir), {"probes": [
        {"file": "R1-1.py", "requirement": "R1", "header": "R1: x", "status": "probe_error",
         "exit_code": 2, "tail": "", "probe_error": "probe broken: it replaces refactory_dsh"},
        {"file": "R2-1.py", "requirement": "R2", "header": "R2: y", "status": "fail",
         "exit_code": 1, "tail": "AssertionError"}], "unverified": []})
    return ctx


def test_a_real_failure_beside_a_probes_own_mistake_is_still_a_defect(tmp_path):
    """One test's assertion fails on the product; another has a mistake of its own. The
    assertion decides: a defect."""
    probe = ("# R1: prepare\nfrom ops import prepare\n\n\ndef test_real():\n    assert prepare(3) == 4\n\n\n"
             "def test_mistake():\n    assert prepare(undefined_target) == 3\n")
    results = _probe_package(tmp_path, {"R1-1.py": probe})
    assert results["probes"][0]["status"] == "fail"
    assert len(probe_rerun.defects(results)) == 1


# ── product defects that _crash_fault must not hide ───────────────────────────────────

@pytest.mark.parametrize("probe", [
    "# R1: strict mode\nfrom calc import double\ndouble(3, strict=True)\n",
    "# R1: strict mode\nfrom calc import double\n\n\ndef test_strict():\n    double(3, strict=True)\n",
], ids=["script", "pytest"])
def test_typeerror_unexpected_keyword_is_a_defect(tmp_path, monkeypatch, probe):
    """prepare(3, strict=True) when the product lacks the strict keyword."""
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    entry = probe_rerun.read_results(ctx)["probes"][0]
    assert entry["status"] == "fail", entry
    assert "probe_error" not in entry, f"should be defect: {entry.get('probe_error')}"


@pytest.mark.parametrize("probe", [
    "# R1: load returns dict\nfrom calc import double\nresult = double(3)\nresult['value']\n",
    ("# R1: load returns dict\nfrom calc import double\n\n\n"
     "def test_subscript():\n    result = double(3)\n    result['value']\n"),
], ids=["script", "pytest"])
def test_typeerror_subscript_none_is_a_defect(tmp_path, monkeypatch, probe):
    """load()['value'] when the product returns None (or here, an int)."""
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    entry = probe_rerun.read_results(ctx)["probes"][0]
    assert entry["status"] == "fail", entry
    assert "probe_error" not in entry, f"should be defect: {entry.get('probe_error')}"


@pytest.mark.parametrize("probe", [
    "# R1: has total\nfrom calc import double\nresult = double(3)\nresult.total()\n",
    ("# R1: has total\nfrom calc import double\n\n\n"
     "def test_total():\n    result = double(3)\n    result.total()\n"),
], ids=["script", "pytest"])
def test_attributeerror_on_product_object_is_a_defect(tmp_path, monkeypatch, probe):
    """make().total() when the method is missing (AttributeError on an object)."""
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    entry = probe_rerun.read_results(ctx)["probes"][0]
    assert entry["status"] == "fail", entry
    assert "probe_error" not in entry, f"should be defect: {entry.get('probe_error')}"


@pytest.mark.parametrize("probe", [
    ("# R1: config is valid\nimport json, tempfile\nfrom calc import double\n"
     "with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:\n"
     "    f.write('{broken')\n    name = f.name\n"
     "with open(name) as f:\n    json.load(f)\n"),
    ("# R1: config is valid\nimport json, tempfile\nfrom calc import double\n\n\n"
     "def test_json():\n"
     "    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:\n"
     "        f.write('{broken')\n        name = f.name\n"
     "    with open(name) as f:\n        json.load(f)\n"),
], ids=["script", "pytest"])
def test_json_decode_error_from_product_output_is_a_defect(tmp_path, monkeypatch, probe):
    """The product writes broken config.json, and the probe's json.load raises."""
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    entry = probe_rerun.read_results(ctx)["probes"][0]
    assert entry["status"] == "fail", entry
    assert "probe_error" not in entry, f"should be defect: {entry.get('probe_error')}"


@pytest.mark.parametrize("probe", [
    ("# R1: CLI works\nimport subprocess, sys\n"
     "subprocess.run([sys.executable, '-c', 'import sys; sys.exit(1)'], check=True)\n"),
    ("# R1: CLI works\nimport subprocess, sys\n\n\n"
     "def test_cli():\n"
     "    subprocess.run([sys.executable, '-c', 'import sys; sys.exit(1)'], check=True)\n"),
], ids=["script", "pytest"])
def test_called_process_error_is_a_defect(tmp_path, monkeypatch, probe):
    """The product's CLI exits non-zero under subprocess.run(check=True)."""
    ctx = _run(tmp_path, monkeypatch, REPORT.format("reviews/probes/R1-1.py"), {"R1-1.py": probe})
    entry = probe_rerun.read_results(ctx)["probes"][0]
    assert entry["status"] == "fail", entry
    assert "probe_error" not in entry, f"should be defect: {entry.get('probe_error')}"


# ── mutation tests for _INSTALLED and _module_is_product ──────────────────────────────

def test_installed_code_frames_are_not_product(tmp_path):
    """Removing the _INSTALLED check would count installed-code frames as product frames,
    turning a probe's own NameError into a defect."""
    checkout = tmp_path
    (checkout / "calc.py").write_text("x = 1\n")
    venv = checkout / ".venv" / "lib" / "python" / "site-packages" / "pytest" / "__init__.py"
    venv.parent.mkdir(parents=True)
    venv.write_text("x = 1\n")
    tb = (f'File "{checkout / "reviews/probes/R1-1.py"}", line 2, in test_it\n'
          f'    assert undefined_name == 3\n'
          f'File "{venv}", line 1, in <module>\n'
          f'    x = 1\n'
          f'NameError: name \'undefined_name\' is not defined')
    result = probe_rerun._crash_fault("NameError", "name 'undefined_name' is not defined",
                                      tb, checkout, [checkout], [])
    assert result.startswith("probe broken:"), f"should be probe broken: {result}"


def test_module_is_product_identifies_checkout_modules(tmp_path):
    """Narrowing _module_is_product would miss product modules in the checkout."""
    roots = [tmp_path]
    (tmp_path / "ops.py").write_text("x = 1\n")
    (tmp_path / "mypkg").mkdir()
    (tmp_path / "mypkg" / "__init__.py").write_text("x = 1\n")
    assert probe_rerun._module_is_product("ops", roots)
    assert probe_rerun._module_is_product("mypkg", roots)
    assert not probe_rerun._module_is_product("json", roots)
    assert not probe_rerun._module_is_product("os", roots)
