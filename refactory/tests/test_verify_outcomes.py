"""The verifier judges a package's declared success condition (C57), and a run's
outcome says when it finished unverified (C60).

C57: a package declares what it produces and when that has succeeded (its plan's
``output``, passed to `verification.wire_verification`). Its verifier is then told to
judge the output against that condition, with the run's brief and inputs in full, not a
shortened brief and "was the bug fixed?". A package that declares none keeps today's
verifier, with a warning.

C60: a run that finished with ``verified: false`` ends "done, unverified", with its own
exit code (`verification.UNVERIFIED_EXIT_CODE`) unless ``--unverified-ok``, its own
status state, and ``RunResult.outcome`` on the walker. What a run's copy of the person's
folder left out is listed in the report and the run's ending.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import interactive, nn, registry, repo_change, target_snapshot, verification
from refactory_dsh.paths import REPO_ROOT
from tests_support import VERIFICATION_ANSWER, FakeModel, git, git_repo

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
DRAIN_AGENT = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/data-drain-agent.mts"
PYTHON_BIN = str(REPO_ROOT / ".venv/bin")

CHECK = 'python -c "from app import answer; assert answer() == 42, answer()"'
FIX = (f"===EDIT: app.py===\n{repo_change.SEARCH}\n    return 41\n{repo_change.DIVIDER}\n"
       f"    return 42\n{repo_change.REPLACE}\n")
VERIFY_FAIL = "BLOCKING: app.py:2: answer() is hard-coded, not computed\n\nVERDICT: FAIL"
#: A brief longer than any shortened form: its last words must reach the verifier.
LONG_BRIEF = "make answer() return 42. " + "The report goes on with detail. " * 20 + "LAST-WORDS-OF-THE-BRIEF"


def _graph(**declared: str) -> nn.Graph:
    graph = nn.Graph()
    graph.add(nn.Node("emit", "agent", prompt_template="x", writes=("emit.txt",)))
    graph.add(nn.Node("check", "gate", evaluator="m:check"))
    graph.add(nn.Node("report", "op", call="m:report"))
    graph.connect("emit", "check")
    graph.connect("check", "emit", condition="reloop")
    graph.connect("check", "report", condition="proceed")
    verification.wire_verification(graph, check_node="check", proceed_target="report", **declared)
    return graph


# ── C57: the verifier judges the declared success condition ─────────────────
def test_a_declared_test_writer_is_judged_by_its_condition(capsys):
    graph = _graph(output_kind="writes_test",
                   success_condition="the test fails on the code as it is, for the reported off-by-one")
    prompt = graph.nodes["verifier"].prompt_template
    assert "Output kind: writes_test" in prompt
    assert "the test fails on the code as it is, for the reported off-by-one" in prompt
    assert "the defect is not this run's to fix" in prompt
    assert verification.VERIFICATION_INPUTS in graph.nodes["verifier"].reads
    assert [(e.source, e.target) for e in graph.edges if e.target in ("verification_inputs", "verifier")] == [
        ("check", "verification_inputs"), ("verification_inputs", "verifier")]
    assert "declares no output kind" not in capsys.readouterr().err


def test_a_package_that_declares_nothing_keeps_todays_verifier_and_is_warned(capsys, tmp_path):
    graph = _graph()
    assert graph.nodes["verifier"].prompt_template == verification.FULL_VERIFIER_PROMPT
    assert "verification_inputs" not in graph.nodes
    assert "declares no output kind" not in capsys.readouterr().err, "no line at every graph build"
    # At the run's verification gate, once, as a run warning.
    ctx = nn.RunContext(tmp_path)
    ctx.enforce_writes = False
    ctx.write_text("reviews/verification.md", "No blocking findings.\n\nVERDICT: PASS")
    assert verification.gate_verification_generic(ctx) == "proceed"
    assert "refactory: run warning: this mode declares no output kind" in capsys.readouterr().err
    ctx.write_text(verification.VERIFICATION_INPUTS, "# inputs\n")
    verification.gate_verification_generic(ctx)
    assert "declares no output kind" not in capsys.readouterr().err


def test_the_verifier_is_told_to_judge_by_the_condition_alone_and_not_to_read_transcripts():
    prompt = _graph(output_kind="changes_code").nodes["verifier"].prompt_template
    assert "Do not judge it by another standard" in prompt
    for prompt in (verification.FULL_VERIFIER_PROMPT, verification.DESIGN_VERIFIER_PROMPT):
        assert "or the session transcripts under .refactory/workers/" in prompt


@pytest.mark.parametrize("declared", [{"output_kind": "fixes_things"}, {"success_condition": "it works"}])
def test_an_unknown_kind_or_a_condition_without_a_kind_is_refused(declared):
    with pytest.raises(ValueError, match="wire_verification"):
        _graph(**declared)


@pytest.fixture
def repo(tmp_path) -> Path:
    root = git_repo(tmp_path / "repo")
    (root / "app.py").write_text("def answer():\n    return 41\n")
    git(root, "commit", "-qam", "off by one")
    return root


def _fix_pack(workdir: Path, repo: Path, *answers: str, **task: str):
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    model = FakeModel([FIX, *answers])
    return mode.run(workdir, model=model, task={"check": CHECK, "target": str(repo), **task}), model


def test_the_verifier_reads_the_whole_brief_and_its_condition(repo, tmp_path):
    result, model = _fix_pack(tmp_path / "run", repo, VERIFICATION_ANSWER, brief=LONG_BRIEF,
                              emit__system_prompt="SYSTEM-PROMPT-TEXT")
    assert result.exit_ok, result.error
    written = (tmp_path / "run" / verification.VERIFICATION_INPUTS).read_text()
    assert "LAST-WORDS-OF-THE-BRIEF" in written and CHECK in written
    assert "### attempts" in written, "a knob the task does not name is an input too"
    assert "emit__system_prompt" not in written, "the mode's own prompt text is no input"
    verifier_prompt = model.prompts[-1]
    assert "Success condition, as the package declares it: the check command passes" in verifier_prompt
    assert verification.VERIFICATION_INPUTS in verifier_prompt


def _plan(tmp_path: Path, condition: str) -> None:
    (tmp_path / "strategy.json").write_text(json.dumps({
        "considered": [{"approach": "a", "why_not": ""}, {"approach": "b", "why_not": ""}],
        "chosen": "a", "why": "simpler", "will_not": [], "closest_existing": "none",
        "knobs": [], "nodes": [{"id": "write", "kind": "op", "call": "ops:write", "writes": ["t.py"]}],
        "edges": [], "start": "write", "score": "none", "inputs": [], "findings": {},
        "output": {"kind": "writes_test", "success": condition}}))


def test_the_success_check_is_the_designs_section_after_corrections_else_the_plans(tmp_path):
    from refactory_dsh import success_check

    check = success_check.read(tmp_path)
    assert not check.kind and not check.condition
    _plan(tmp_path, "it fails on today's code")
    check = success_check.read(tmp_path)
    assert check.kind == "writes_test" and check.condition == "it fails on today's code"
    assert check.source == "strategy"
    (tmp_path / "design.md").write_text("# Repro\n\n## Summary\nx\n\n## Success check\n"
                                        "Condition: The test fails on today's code with the off-by-one.\n"
                                        "- writes_test: the regression test\n\n## Changes\ny\n")
    check = success_check.read(tmp_path)
    assert check.kind == "writes_test" and check.source == "design"
    assert check.condition == "The test fails on today's code with the off-by-one."


def test_the_review_gate_no_longer_copies_the_plans_output(tmp_path):
    """The copy into brief.json waits for the corrections: the plan's is not the approved one."""
    from refactory_dsh import create_ops

    ctx = nn.RunContext(tmp_path, knobs={"design_attempts": 0})
    ctx.enforce_writes = False
    ctx.write_json("brief.json", {"name": "repro", "brief": "write a test that reproduces the bug"})
    _plan(tmp_path, "it fails on today's code")
    assert create_ops.review_design(ctx) == "proceed"
    assert "output_kind" not in ctx.read_json("brief.json")
    # The person sees it on the gate card, to approve or correct (`design_review_status`).
    assert ("Success check (from the plan): writes_test -- it fails on today's code"
            in ctx.facts["strategy_review_status"])
    from refactory_dsh.design_ops import design_review_status

    card = design_review_status({**ctx.facts, "design_review_attempts_used": 1,
                                 "design_review_findings": "", "design_review_blocking": ""})
    assert "Success check (from the plan): writes_test -- it fails on today's code" in card
    assert '"output": {"kind": "changes_code|writes_test|writes_check|writes_report"' in create_ops.STRATEGY_SCHEMA


def _staged_fix_pack(tmp_path: Path, name: str, condition: str, *, undeclared: bool = False) -> None:
    """fix_pack, copied as the workspace package ``name``, declaring ``condition``."""
    from refactory_dsh import registry as packages

    source = REPO_ROOT / "refactory" / "refactory_packages" / "fix_pack"
    root = packages.workspace_root(tmp_path) / name
    root.mkdir(parents=True)
    for file in ("__init__.py", "mode.py", "ops.py"):
        text = (source / file).read_text().replace("fix_pack", name)
        if file == "mode.py" and undeclared:
            start = text.index(', output_kind="changes_code"')
            text = text[:start] + text[text.index(")", text.index("does what the brief asks")):]
        elif file == "mode.py":
            text = text.replace('output_kind="changes_code"', 'output_kind="writes_test"')
            text = text.replace('success_condition="the check command passes on the changed code, and the change "\n'
                                '                                            "does what the brief asks"',
                                f"success_condition={condition!r}")
        (root / file).write_text(text)
    packages.install_workspace(tmp_path)


def test_a_gate_correction_to_the_success_condition_reaches_the_verifier(tmp_path, monkeypatch):
    """The plan said one condition; the person corrected it at the gate, which rewrote the
    design's section. brief.json then holds the corrected one, and a package whose
    verifier still declares the plan's is sent back; one declaring the corrected passes."""
    from refactory_dsh import create_ops

    run = tmp_path / "run"
    run.mkdir()
    (run / "brief.json").write_text(json.dumps({"name": "repro", "brief": "a test for the bug"}))
    _plan(run, "the test fails on today's code")
    corrected = "the test fails on today's code, at the off-by-one in answer()"
    (run / "design.md").write_text(f"# Repro\n\n## Success check\nCondition: {corrected}\n- writes_test: the regression test\n")
    declared = create_ops.adopt_success_check(run)
    assert declared == {"kind": "writes_test", "condition": corrected}
    assert json.loads((run / "brief.json").read_text())["success_condition"] == corrected
    # Both checks the builder meets read it: the structural check's requirements, and the
    # package-check command written for each dispatch.
    from refactory_dsh import package_check

    ctx = nn.RunContext(run, facts={"name": "repro"})
    assert create_ops.package_requirements(ctx)["requires_success"] == declared
    tools = tmp_path / "tools"
    tools.mkdir()
    package_check.install(run, tools, {"path": str(tmp_path / "clone")}, {"name": "repro"})
    assert json.loads((tools / package_check.CONTEXT).read_text())["requires_success"] == declared

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    _staged_fix_pack(tmp_path, "stale_repro", "the test fails on today's code")
    _staged_fix_pack(tmp_path, "kept_repro", corrected)
    stale = create_ops.check_package("stale_repro", is_new=False, requires_success=declared)
    assert any("its verifier does not declare the design success check" in p and corrected in p for p in stale), stale
    _staged_fix_pack(tmp_path, "silent_repro", "", undeclared=True)
    silent = create_ops.check_package("silent_repro", is_new=False, requires_success=declared)
    assert any("its verifier does not declare the design success check" in p for p in silent), silent
    kept = create_ops.check_package("kept_repro", is_new=False, requires_success=declared)
    assert not [p for p in kept if "success check" in p], kept


# ── C60: done, unverified ───────────────────────────────────────────────────
def test_a_run_that_failed_is_failed_whatever_a_verification_file_says(tmp_path):
    run = _unverified_run(tmp_path / "run")
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    failed = mode.run(run, model=FakeModel([]), task={"target": str(tmp_path)})  # no check: refused
    assert not failed.exit_ok and failed.verified is None and failed.outcome == "failed"


def test_a_run_the_verifier_did_not_pass_is_done_unverified_on_the_walker(repo, tmp_path):
    result, _ = _fix_pack(tmp_path / "run", repo, VERIFY_FAIL)
    assert result.exit_ok and result.verified is False
    assert result.outcome == "done, unverified"
    clean, _ = _fix_pack(tmp_path / "clean", repo, VERIFICATION_ANSWER)
    assert (clean.verified, clean.outcome) == (None, "done")


def _unverified_run(path: Path) -> Path:
    (path / "reviews").mkdir(parents=True)
    (path / verification.VERIFICATION_RESULT_FILE).write_text(
        json.dumps({"verified": False, "unresolved": ["app.py:2: hard-coded"]}))
    return path


def test_the_spine_run_exits_with_its_own_code_and_says_done_unverified(tmp_path, monkeypatch, capsys):
    run = _unverified_run(tmp_path / "run")
    monkeypatch.setattr(interactive, "run", lambda *args, **kwargs: 0)
    assert interactive.main(["fix_pack/make_pass", "--workdir", str(run)]) == verification.UNVERIFIED_EXIT_CODE
    assert "refactory: done, unverified" in capsys.readouterr().err
    assert interactive.main(["fix_pack/make_pass", "--workdir", str(run), "--unverified-ok"]) == 0
    assert interactive.verified_exit(2, run) == 2, "a failed run keeps its own code"
    assert interactive.verified_exit(0, tmp_path) == 0, "a verified run is done"


def test_ceo_forwards_unverified_ok():
    from refactory_dsh import cli

    args = cli.build_parser().parse_args(["ceo", "fix_pack/make_pass", "--unverified-ok"])
    assert "--unverified-ok" in cli._run_argv("fix_pack/make_pass", args)


def test_status_names_a_finished_unverified_run(tmp_path):
    from refactory_dsh import console

    run = _unverified_run(tmp_path / "run")
    (run / ".refactory").mkdir()
    (run / ".refactory" / "spine-status.json").write_text(json.dumps({"status": "done"}))
    found = console.status(run)
    assert (found["state"], found["finished"], found["verified"]) == (verification.UNVERIFIED_STATE, True, False)
    assert found["unverified"] == ["app.py:2: hard-coded"]
    # A run still going, or stopped, is not done, unverified or otherwise.
    (run / ".refactory" / "spine-status.json").write_text(json.dumps({"status": "failed"}))
    stopped = console.status(run)
    assert stopped["state"] != verification.UNVERIFIED_STATE and "verified" not in stopped


def test_the_console_reports_a_run_done_unverified_as_ok_and_flagged(tmp_path, monkeypatch, capsys):
    """console `run` (what the GUI bridge and the CEO's tool call): exit 5 is a finished
    run, ok, with the verifier's one line, never the console's failure."""
    from types import SimpleNamespace

    from refactory_dsh import console, owned_process

    run = _unverified_run(tmp_path / "run")
    (run / ".refactory").mkdir()
    (run / ".refactory" / "spine-status.json").write_text(json.dumps({"status": "done"}))
    note = "refactory: done, unverified — the independent verifier did not pass this result (1 finding(s))"
    seen: list[list[str]] = []

    def finished(argv, **kwargs):
        seen.append(list(argv))
        return SimpleNamespace(returncode=5, stdout="", stderr=f"a long log\n{note}\nanother line")

    monkeypatch.setattr(owned_process, "run_owned", finished)
    assert console.main(["run", "fix_pack/make_pass", "--workdir", str(run)]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["ok"], answer["unverified"], answer["outcome"]) == (True, True, "done, unverified")
    assert answer["unverified_note"] == note and "error" not in answer
    assert answer["run"]["state"] == verification.UNVERIFIED_STATE
    assert console.main(["run", "fix_pack/make_pass", "--workdir", str(run), "--unverified-ok"]) == 0
    assert "--unverified-ok" in seen[-1]


# ── C60: what the run's copy left out is listed ─────────────────────────────
def test_everything_left_out_is_in_the_report_and_the_ending_by_class(repo, tmp_path, capsys, monkeypatch):
    """Ignored files (an .env among them), a submodule with changes of its own, and an
    untracked nested repository: each class with its count and names, never silently."""
    # The worktree's environment checks the submodule out, from a local path.
    allow = tmp_path / "gitconfig"
    allow.write_text("[protocol \"file\"]\n\tallow = always\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(allow))
    lib = git_repo(tmp_path / "lib")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), "lib")
    (repo / ".gitignore").write_text(".env\nbuild/\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "lib and ignores")
    (repo / "lib" / "app.py").write_text("print('changed in the submodule')\n")
    (repo / ".env").write_text("TOKEN=secret\n")
    (repo / "build").mkdir()
    (repo / "build" / "out.bin").write_bytes(b"\0")
    git_repo(repo / "vendor")
    result, _ = _fix_pack(tmp_path / "run", repo, VERIFICATION_ANSWER)
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    left_out = {entry["what"]: (entry["count"], entry["paths"]) for entry in payload["skipped"]}
    assert left_out == {"ignored": (2, [".env", "build/"]), "dirty_submodule": (1, ["lib"]),
                        "nested_repository": (1, ["vendor"])}
    clone = Path(payload["target"])
    assert ".env" not in git(clone, "ls-tree", "-r", "--name-only", payload["base"]).splitlines()
    ending = target_snapshot.skipped_ending(tmp_path / "run")
    assert "2 ignored (.env, build/)" in ending and "1 dirty submodule (lib)" in ending
    assert "1 nested repository (vendor)" in ending
    assert "the run's copy of your folder left out: 2 ignored (.env, build/)" in capsys.readouterr().err
    assert "1 dirty submodule (lib)" in payload["apply"]


def test_the_runs_ending_lists_what_was_left_out(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    (run / target_snapshot.RESULT).mkdir(parents=True)
    (run / target_snapshot.RESULT / target_snapshot.SKIPPED).write_text(json.dumps(
        [{"what": "ignored", "count": 1, "paths": [".env"], "why": "ignored"}]))
    monkeypatch.setattr(interactive, "run", lambda *args, **kwargs: 0)
    assert interactive.main(["fix_pack/make_pass", "--workdir", str(run)]) == 0
    assert "left out, so the result does not touch them: 1 ignored (.env): ignored" in capsys.readouterr().out


def test_the_clone_starts_from_uncommitted_changes_by_default(repo, tmp_path):
    (repo / "app.py").write_text("def answer():\n    return 41  # edited, not committed\n")
    (repo / "notes.txt").write_text("untracked\n")
    fix = FIX.replace("    return 41\n", "    return 41  # edited, not committed\n", 1)
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    result = mode.run(tmp_path / "run", model=FakeModel([fix, VERIFICATION_ANSWER]),
                      task={"check": CHECK, "target": str(repo)})
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    clone = Path(payload["target"])
    assert "notes.txt" in git(clone, "ls-tree", "--name-only", payload["base"]).splitlines()
    assert payload["skipped"] == []


# ── both runtimes ───────────────────────────────────────────────────────────
@pytest.mark.slow
@pytest.mark.skipif(NODE is None or not (REPO_ROOT / "packages/workflow/workflow-spine/node_modules/"
                                         "@deepseek-ai/cordis").exists(),
                    reason="the spine drain needs Node and the installed workspace (pnpm install)")
def test_on_the_spine_the_verifier_gets_the_inputs_and_an_unverified_run_is_marked(repo, tmp_path):
    from refactory_dsh import lowering

    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    state = mode.state_dict()
    for name, value in {"check": CHECK, "target": str(repo), "brief": LONG_BRIEF}.items():
        state["knobs"][name]["value"] = value
    workdir = tmp_path / "run"
    workdir.mkdir()
    graphs = tmp_path / "graphs"
    lowering.write_declarations(state, workdir)
    graph_path, _ = lowering.write_mode_graph(state, graphs, name="fix")
    responses = graphs / "responses.json"
    responses.write_text(json.dumps({"emit": FIX, "verifier": VERIFY_FAIL}))
    env = {**os.environ, "REFACTORY_WORKDIR": str(workdir), "PYTHONPATH": str(HERE),
           **lowering.knob_environment(state)}
    env["PATH"] = f"{PYTHON_BIN}:{env.get('PATH', '')}"
    done = subprocess.run([str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path), str(workdir),
                           f"{PYTHON_BIN}/python", "120000", str(responses)],
                          capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=600, env=env)
    assert (workdir / "result.json").exists(), done.stderr[-3000:]
    assert "LAST-WORDS-OF-THE-BRIEF" in (workdir / verification.VERIFICATION_INPUTS).read_text()
    assert json.loads((workdir / "result.json").read_text())["verified"] is False
    assert interactive.verified_exit(0, workdir) == verification.UNVERIFIED_EXIT_CODE
