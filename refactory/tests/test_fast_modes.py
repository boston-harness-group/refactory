from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from refactory_dsh import nn, registry
from refactory_dsh.fast import CreateFastMode, DesignFastMode, EditFastMode
from tests_support import FakeModel, git, good_files, render


PLAN = "Change only the requested file, preserve its public behavior, and review the required check result."
RESEARCH = json.dumps([{"focus": "target structure", "slug": "structure",
                        "finding": "the change modifies a single file", "ids": ["FND-structure-1"]}])
DESIGN = json.dumps({"chosen": "direct edit", "why": "smallest change", "will_not": "refactor",
                      "nodes": [{"file": "answer.py", "change": "fix the assertion"}],
                      "edges": [], "score": 1})
QA_PASS = json.dumps({"status": "pass", "checks": [{"name": "requested behavior", "command": "source inspection",
                     "status": "pass", "evidence": "the implementation returns the requested literal"}],
                     "findings": [], "not_run": ["broad research and full reviewer campaign not requested"]})


@pytest.mark.parametrize("cls", [CreateFastMode, EditFastMode, DesignFastMode])
def test_fast_graphs_are_inspectable_and_have_one_focused_review(cls):
    mode = cls()
    assert nn.validate_state(mode.state_dict(), resolve_calls=True) == []
    agents = [node.id for node in mode.graph().nodes.values() if node.kind == "agent"]
    expected = {"emit", "focused_qa"} if cls is EditFastMode else (
        {"short_research", "short_design", "emit", "focused_qa"})
    assert set(agents) == expected
    assert not any(node.kind in ("fork", "join") for node in mode.graph().nodes.values())
    if cls is EditFastMode:
        assert mode.graph().out_edges("survey")[0].target == "emit"
        assert "design.md" not in mode.graph().nodes["emit"].reads
    else:
        # short front end: gate_strategy "proceed" → emit
        proceed_edges = [e for e in mode.graph().out_edges("gate_strategy") if e.condition == "proceed"]
        assert proceed_edges and proceed_edges[0].target == "emit"
        assert "design.md" in mode.graph().nodes["emit"].reads
    assert mode.values()["repair_attempts"] == 2
    assert not mode.is_scored()


def test_design_catches_known_defect_and_repairs_within_bound(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    bad = "===FILE: answer.py===\nassert 1 + 1 == 3\n"
    good = "===FILE: answer.py===\nassert 1 + 1 == 2\n"
    # short_research → short_design → gate → emit(bad) → check(fail) → reloop → emit(good) → check(pass) → qa → report
    client = FakeModel([RESEARCH, DESIGN, bad, good, QA_PASS])
    run = DesignFastMode().run(tmp_path / "run", model=client,
                               verdicts={"gate_strategy": "proceed"},
                               task={"name": "small", "brief": "assert two", "check": f"{sys.executable} answer.py"})
    assert run.exit_ok, run.error
    report = json.loads((tmp_path / "run/fast-report.json").read_text())
    assert report["repairs_used"] == 1 and report["repair_limit"] == 2
    assert report["runtime_check"]["status"] == "pass"
    assert report["research"] == "not requested/run"
    assert report["canonical_smoke"] == "not run"
    assert (tmp_path / "run/repair.txt").read_text().startswith("requested runtime check failed")
    assert len(client.prompts) == 5, "research + design + repairs repeat coder then qa"
    design_md = (tmp_path / "run/design.md").read_text()
    assert "answer.py" in design_md and "assertion" in design_md, \
        f"design.md should carry the design's file and change, got: {design_md!r}"


def test_design_fast_validation_fact_reports_check_result(tmp_path, monkeypatch):
    """The validation fact must report the actual check result, not the placeholder."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    good = "===FILE: answer.py===\nassert 1 + 1 == 2\n"
    client = FakeModel([RESEARCH, DESIGN, good, QA_PASS])
    run = DesignFastMode().run(tmp_path / "run", model=client,
                               verdicts={"gate_strategy": "proceed"},
                               task={"name": "val_fact", "brief": "assert two", "check": f"{sys.executable} answer.py"})
    assert run.exit_ok, run.error
    assert run.facts["validation"] == "(the check passed)", (
        f"validation fact should report check result, got {run.facts['validation']!r}")


def test_a_check_with_no_target_imports_refactory_however_the_shell_path_reads(tmp_path, monkeypatch):
    """An artifact built for refactory is checked with refactory's interpreter, even when the
    launching shell's PATH does not have refactory's venv (as `.venv/bin/refactory` leaves it)."""
    import os

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    # Refactory's interpreter is this one; the shell's `python` is one that cannot run it.
    monkeypatch.setenv("VENV_BIN", str(Path(sys.executable).parent))
    shell = tmp_path / "shell-bin"
    shell.mkdir()
    (shell / "python").write_text("#!/bin/sh\necho 'not refactory interpreter' >&2\nexit 3\n")
    (shell / "python").chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(shell), "/usr/bin", "/bin"]))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["worktree"]["value"] = False  # the artifact directory, not a worktree
    mode.load_state_dict(state)
    run = mode.run(tmp_path / "run", model=FakeModel([RESEARCH, DESIGN, "===FILE: answer.py===\nanswer = 1\n", QA_PASS]),
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": "imports", "brief": "import refactory",
                         "check": "python -c 'import refactory_dsh, answer'"})
    assert run.exit_ok, run.error
    assert json.loads((tmp_path / "run/fast-report.json").read_text())["runtime_check"]["status"] == "pass"


def test_design_exhausted_repair_is_unresolved_and_has_no_success(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["repair_attempts"]["value"] = 0
    mode.load_state_dict(state)
    run = mode.run(tmp_path / "run", model=FakeModel([RESEARCH, DESIGN, "===FILE: answer.py===\nassert False\n", QA_PASS]),
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": "unresolved", "brief": "assert true", "check": f"{sys.executable} answer.py"})
    assert not run.exit_ok
    assert "repair attempts (0) exhausted" in run.error
    assert not (tmp_path / "run/design.json").exists()
    assert json.loads((tmp_path / "run/fast-report.json").read_text())["status"] == "unresolved"


def test_design_project_change_preserves_source_and_unmodified_files(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    source = tmp_path / "source"
    source.mkdir()
    (source / "feature.py").write_text("answer = 1\n")
    (source / "keep.txt").write_text("preserve me\n")
    (source / ".env").write_text("PRIVATE=never-copy\n")
    client = FakeModel([RESEARCH, DESIGN, "===FILE: feature.py===\nanswer = 2\n", QA_PASS])
    run = DesignFastMode().run(tmp_path / "run", model=client,
                               verdicts={"gate_strategy": "proceed"},
                               task={"name": "feature", "brief": "set answer to two", "source_project": str(source),
                                     "check": f'{sys.executable} -c "from feature import answer; assert answer == 2"'})
    assert run.exit_ok, run.error
    output = Path(run.facts["artifact"])
    assert (source / "feature.py").read_text() == "answer = 1\n"
    assert (output / "feature.py").read_text() == "answer = 2\n"
    assert (output / "keep.txt").read_text() == "preserve me\n"
    assert not (output / ".env").exists()
    assert run.facts["source_files"] == '["feature.py", "keep.txt"]'
    assert run.facts["review_files"] == '["feature.py"]'
    assert 'Emitted or changed files to review: ["feature.py"]' in client.prompts[3]
    assert json.loads((tmp_path / "run/focused-source.json").read_text())["review_files"] == ["feature.py"]


def test_create_fast_keeps_admission_and_canonical_smoke(tmp_path, monkeypatch):
    """create_fast on design_fast's pieces: its builder writes the package in a clone of
    the run's scratch repository, its focused check is the package check (the structure
    and the smoke), and the package is installed once its QA passes."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    name = "fast_counter"
    mode = CreateFastMode()
    state = mode.state_dict()
    state["knobs"]["single_shot"]["value"] = True
    mode.load_state_dict(state)
    model = FakeModel([RESEARCH, DESIGN, render(good_files(name)), QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": name, "brief": "a reusable counter"})
    assert run.exit_ok, run.error
    result = json.loads((tmp_path / "run/create.json").read_text())
    assert result["fast"]["structural_admission"] == "passed"
    assert result["fast"]["canonical_smoke"] == "passed"
    assert result["fast"]["runtime_check"]["command"] == "refactory-package-check"
    assert result["fast"]["runtime_check"]["status"] == "pass"
    assert result["installed"] is True
    assert registry.load(name, tmp_path).ids() == [f"{name}/counter"]
    assert json.loads((tmp_path / "run/survey.json").read_text()) == {"packages": []}
    # One build, in a workspace.
    builds = [i for i, prompt in enumerate(model.prompts) if "Current stage: write the package" in prompt]
    assert len(builds) == 1 and model.cwds[builds[0]] is not None


def test_create_fast_sends_a_failing_package_check_back_once(tmp_path, monkeypatch):
    """The self-check catches a missing README as a free fix-up: the builder is sent back
    without spending a repair attempt, and the focused check reuses the receipt."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    name = "fast_counter"
    files = good_files(name)
    readme = files.pop("README.md")
    mode = CreateFastMode()
    state = mode.state_dict()
    state["knobs"]["single_shot"]["value"] = True
    mode.load_state_dict(state)
    model = FakeModel([RESEARCH, DESIGN, render(files), render({"README.md": readme}), QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": name, "brief": "a reusable counter"})
    assert run.exit_ok, run.error
    builds = [prompt for prompt in model.prompts if "Current stage: write the package" in prompt]
    assert len(builds) == 2
    assert "self-check fix-up" in builds[1] or "README" in builds[1]
    assert json.loads((tmp_path / "run/fast-report.json").read_text())["repairs_used"] == 0
    assert (registry.workspace_root(tmp_path) / name / "README.md").read_text() == readme


def test_edit_fast_starts_from_the_source_and_keeps_its_readme(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    name = "fast_counter"
    source = registry.workspace_root(tmp_path) / name
    source.mkdir(parents=True)
    for relative, text in good_files(name).items():
        (source / relative).write_text(text)
    readme = (source / "README.md").read_text()
    revised = good_files(name)["ops.py"].replace("for the counter mode", "for the revised counter")
    mode = EditFastMode()
    model = FakeModel([render({"ops.py": revised}), QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   task={"name": name, "brief": "say it is revised", "mode": f"{name}/counter"})
    assert run.exit_ok, run.error
    assert (source / "ops.py").read_text() == revised
    assert (source / "README.md").read_text() == readme


def test_qa_cannot_silently_repair_or_invalidate_checked_source(tmp_path, monkeypatch):
    """With its worktree off, the checked files are the artifact directory's."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    class MutatingQA(FakeModel):
        def complete(self, *args, workdir=None, **kwargs):
            if len(self.prompts) == 3:
                artifact = tmp_path / ".factory/artifacts/immutable_qa/answer.py"
                artifact.write_text("assert False\n")
            return super().complete(*args, workdir=workdir, **kwargs)
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["repair_attempts"]["value"] = 0
    state["knobs"]["worktree"]["value"] = False
    mode.load_state_dict(state)
    run = mode.run(tmp_path / "run", model=MutatingQA([RESEARCH, DESIGN, "===FILE: answer.py===\nassert True\n", QA_PASS]),
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": "immutable_qa", "brief": "assert true", "check": f"{sys.executable} answer.py"})
    assert not run.exit_ok and "focused QA changed the checked output" in run.error
    assert json.loads((tmp_path / "run/focused-check.json").read_text())["status"] == "pass"
    assert json.loads((tmp_path / "run/fast-report.json").read_text())["status"] == "unresolved"
    assert not (tmp_path / "run/design.json").exists()


def test_fast_qa_reads_a_summary_of_the_check_and_the_whole_record_stays_in_its_file(tmp_path, monkeypatch):
    """The focused QA's prompt shows the check's status, which checks ran and the tail of
    its output, pointing at focused-check.json, which keeps the whole output; a long check
    output is not pasted whole."""
    from refactory_dsh import authoring_evidence as evidence

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["worktree"]["value"] = False
    mode.load_state_dict(state)
    answer = ("for i in range(3000):\n    print(f'test_case_{i} PASSED')\n"
              "print('the last line of the check')\n")
    model = FakeModel([RESEARCH, DESIGN, render({"answer.py": answer}), QA_PASS])
    check = f"{sys.executable} answer.py"
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": "long_output", "brief": "print the cases", "check": check})
    assert run.exit_ok, run.error
    record = json.loads((tmp_path / "run/focused-check.json").read_text())
    assert "test_case_0 PASSED" in record["stdout"] and len(record["stdout"]) > 50000
    summary = json.loads(run.facts["focused_check"])
    assert summary["status"] == "pass" and summary["checks_ran"] == [check]
    assert summary["summary_of"] == evidence.CHECK_RECORD and "stdout" not in summary
    assert "the last line of the check" in summary["output_tail"]
    assert len(summary["output_tail"]) < evidence.OUTPUT_TAIL_CHARS + 200
    qa_prompt = model.prompts[3]
    assert "the last line of the check" in qa_prompt and "test_case_0 PASSED" not in qa_prompt
    assert evidence.CHECK_RECORD in qa_prompt


def test_qa_cannot_rewrite_even_a_provenance_record_of_an_output_directory_unnoticed(tmp_path, monkeypatch):
    """Outside a worktree the checked files are every file of the output, provenance included."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))

    class ProvenanceQA(FakeModel):
        def complete(self, *args, workdir=None, **kwargs):
            if len(self.prompts) == 3:
                (tmp_path / ".factory/artifacts/provenance_qa/.origin.json").write_text("{}\n")
            return super().complete(*args, workdir=workdir, **kwargs)
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["repair_attempts"]["value"] = 0
    state["knobs"]["worktree"]["value"] = False
    mode.load_state_dict(state)
    model = ProvenanceQA([RESEARCH, DESIGN, "===FILE: answer.py===\nassert True\n", QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={
        "name": "provenance_qa", "brief": "assert true", "check": f"{sys.executable} answer.py"})
    assert not run.exit_ok and "focused QA changed the checked output" in run.error

def test_qa_cannot_move_the_branch_it_reviews(tmp_path):
    """In a worktree the checked files are the committed attempt, so a commit QA makes is refused."""
    class CommittingQA(FakeModel):
        def complete(self, *args, workdir=None, **kwargs):
            if len(self.prompts) == 3:
                path = Path(json.loads((tmp_path / "run/focused-source.json").read_text())["root"])
                (path / "answer.py").write_text("assert False\n")
                git(path, "-c", "user.email=qa@example.com", "-c", "user.name=qa", "commit", "-qam", "qa")
            return super().complete(*args, workdir=workdir, **kwargs)
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["repair_attempts"]["value"] = 0
    mode.load_state_dict(state)
    model = CommittingQA([RESEARCH, DESIGN, "===FILE: answer.py===\nassert True\n", QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={
        "name": "immutable_branch", "brief": "assert true", "check": f"{sys.executable} answer.py"})
    assert not run.exit_ok and "focused QA changed the checked output" in run.error
    assert not (tmp_path / "run/design.json").exists()


def test_qa_build_output_does_not_invalidate_the_checked_attempt(tmp_path):
    """In a worktree the checked files are the committed attempt, not whatever a command leaves on disk."""
    class BuildingQA(FakeModel):
        def complete(self, *args, workdir=None, **kwargs):
            if len(self.prompts) == 3:
                root = Path(json.loads((tmp_path / "run/focused-source.json").read_text())["root"])
                (root / "dist").mkdir()
                (root / "dist" / "out.txt").write_text("built\n")
            return super().complete(*args, workdir=workdir, **kwargs)
    model = BuildingQA([RESEARCH, DESIGN, "===FILE: answer.py===\nassert True\n", QA_PASS])
    run = DesignFastMode().run(tmp_path / "run", model=model,
                               verdicts={"gate_strategy": "proceed"},
                               task={
        "name": "built_by_qa", "brief": "assert true", "check": f"{sys.executable} answer.py"})
    assert run.exit_ok, run.error


@pytest.mark.parametrize("needs_repair,qa_tokens", [(True, 25), (False, 25), (False, 40)])
def test_design_validation_reserve_cannot_fund_repair(tmp_path, monkeypatch, needs_repair, qa_tokens):
    from refactory_dsh.budgets import RunBudget

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    good = "===FILE: answer.py===\nassert True\n"
    initial = "===FILE: answer.py===\nassert False\n" if needs_repair else good

    class MeteredModel(FakeModel):
        def with_budget(self, budget):
            self.budget = budget
            return self

        def complete(self, prompt, *, system="", workdir=None, **workspace):
            index = len(self.prompts)
            self.budget.record_usage(f"request-{index}", [2, 3, 55, qa_tokens, 0, qa_tokens][index])
            return super().complete(prompt, system=system, workdir=workdir, **workspace)

    client = MeteredModel([RESEARCH, DESIGN, initial, QA_PASS, good, QA_PASS])
    workdir = tmp_path / "run"
    result = DesignFastMode().run(
        workdir, model=client,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "reserved", "brief": "assert true", "check": f"{sys.executable} answer.py"},
        resource_limits={"max_tokens": 100, "validation_reserve_tokens": 20},
    )
    if needs_repair or qa_tokens == 40:
        assert len(client.prompts) == 4
    else:
        assert len(client.prompts) == 4, "implementation must not restart using validation reserve"
    state = RunBudget.open(workdir).snapshot()
    assert state["known_tokens"] == 60 + qa_tokens
    if needs_repair:
        assert not result.exit_ok and "reserve retained" in result.error
        assert state["phase"] == "work"
        assert not (workdir / "design.json").exists()
    elif qa_tokens == 40:
        assert not result.exit_ok and "token budget exhausted" in result.error
        assert not (workdir / "design.json").exists()
    else:
        assert result.exit_ok, result.error
        assert json.loads((workdir / "fast-report.json").read_text())["status"] == "completed"
        assert state["phase"] == "final_validation"


def test_fast_survey_keeps_selected_reference_without_discovering_other_packages(tmp_path, monkeypatch):
    from refactory_dsh import fast_ops
    from refactory_dsh.nn.executor import RunContext

    def forbidden(*args, **kwargs):
        raise AssertionError("fast authoring must not discover unrelated package sources")

    monkeypatch.setattr(registry, "discover_names", forbidden)
    ctx = RunContext(tmp_path)
    ctx.facts.update(revision_of="counting_pack/fixed_step", extends="other_pack")
    result = fast_ops.survey_package(ctx)
    assert result["existing"] == ["counting_pack"]
    assert "counting_pack/fixed_step" in result["survey"]
    assert ctx.read_json("survey.json")["packages"] == [
        {"package": "counting_pack", "reference": "counting_pack/fixed_step"}]


def test_a_fast_repair_says_why_it_sends_the_build_back(tmp_path):
    """Fast modes repair through `_repair`; its verdict carries the findings too."""
    from refactory_dsh import fast_ops

    ctx = nn.RunContext(tmp_path, knobs={"repair_attempts": 1}, facts={"name": "no_such_package_here"}, task={})
    verdict = fast_ops._repair(ctx, ["the package no_such_package_here is not installed"])
    assert verdict == "reloop" and verdict.reason and verdict.reason == ctx.facts["repair_feedback"]
    assert "no_such_package_here is not installed" in verdict.reason


def test_fast_focused_check_timeout_writes_timeout_output_txt(tmp_path, monkeypatch):
    """A timed-out focused_check writes timeout-output.txt via ctx.write_text
    and raises ValueError with the timeout reason.

    Mutation: reverting the check_timeout intercept at fast_ops.py:481 would route
    through stop_unrepairable instead, raising a different error.
    """
    from refactory_dsh import fast_ops, repo_change
    from refactory_dsh.sandbox import SandboxResult
    from refactory_dsh import authoring_evidence as evidence

    ctx = nn.RunContext(tmp_path, knobs={"check_timeout_s": 60, "repair_attempts": 0},
                        facts={"name": "timeout-test", "artifact": str(tmp_path / "art"),
                               "check": "echo test"}, task={})
    # Create a minimal artifact directory and emit.txt
    art = tmp_path / "art"
    art.mkdir()
    (art / "answer.py").write_text("x = 1\n")
    ctx.write_text("emit.txt", "===FILE: answer.py===\nx = 1\n")

    timed_out_result = SandboxResult(
        ok=False, timed_out=True, returncode=124,
        timeout_kind="inactivity", timeout_s=60,
        stdout="progress line 1\nprogress line 2\n",
        stderr="", elapsed_s=60.0,
    )
    monkeypatch.setattr(repo_change, "run_check",
        lambda ctx_arg, command, timeout, **kw: timed_out_result)
    monkeypatch.setattr(evidence, "record", lambda ctx, outcome: outcome)

    with pytest.raises(ValueError, match="check_timeout"):
        fast_ops.focused_check(ctx)

    # timeout-output.txt was written via ctx.write_text
    timeout_out = (tmp_path / "timeout-output.txt").read_text()
    assert "inactivity" in timeout_out
    assert "progress line 1" in timeout_out


def test_create_fast_catches_a_focused_qa_write_into_the_persons_input(tmp_path, monkeypatch):
    """The focused QA's round has its own window on the person's input (opened by the
    package check): a QA run of the package that writes into the input goes back to the
    builder, as create's reviews do."""
    from test_empty_input_check import REFUSES, plate_files

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    name = "fast_plates"
    # Outside the project, which the target guard watches for any agent's write.
    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\n")

    class WritingQA(FakeModel):
        wrote = False

        def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
            if "focused-qa.json" in prompt and not self.wrote:
                (plates / "p1.csv").write_text("well,value\nA1,9\n")
                self.wrote = True
            return super().complete(prompt, system=system, workdir=workdir, cwd=cwd, env=env,
                                    confine=confine)

    files = plate_files(name, REFUSES)
    mode = CreateFastMode()
    state = mode.state_dict()
    state["knobs"]["single_shot"]["value"] = True
    state["knobs"]["requires_input"]["value"] = "input_dir"
    state["knobs"]["sample_knobs"]["value"] = json.dumps([f"input_dir={plates}"])
    mode.load_state_dict(state)
    model = WritingQA([RESEARCH, DESIGN, render(files),
                       render({"README.md": files["README.md"] + "\nNever writes its input.\n"}),
                       QA_PASS, QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": name, "brief": "summarise plates"})
    builds = [p for p in model.prompts if "Current stage: write the package" in p]
    assert len(builds) == 2, run.error
    assert "modified the person's input" in builds[1]


def test_fast_package_survey_declares_only_what_it_writes():
    """The fast graphs' survey records the selected reference only, so it declares no
    `survey.md` (the full graph's survey writes its whole text there)."""
    from refactory_dsh.create_ops import SURVEY_FILE
    from refactory_dsh.fast import CreateFastMode, EditFastMode

    for cls in (CreateFastMode, EditFastMode):
        assert cls().build().nodes["survey"].writes == ("survey.json",), cls.__name__
    from refactory_dsh.create import CreateMode
    assert SURVEY_FILE in CreateMode().build().nodes["survey"].writes


def test_focused_check_declares_package_advice_write():
    """focused_check must declare package-advice.md so the hygiene advisories
    don't trip the undeclared-write guard (d1_m8)."""
    from refactory_dsh.hygiene import ADVICE
    for cls in (CreateFastMode, EditFastMode):
        node = cls().build().nodes["focused_check"]
        assert ADVICE in node.writes, f"{cls.__name__} focused_check is missing {ADVICE}"


def test_repair_cap_knob_controls_progress_extension():
    """The repair_cap knob sets the hard cap on progress-based repair extensions."""
    for cls in (CreateFastMode, DesignFastMode, EditFastMode):
        state = cls().state_dict()
        assert "repair_cap" in state["knobs"], f"{cls.__name__} missing repair_cap knob"
        assert state["knobs"]["repair_cap"]["value"] == 4


def test_progress_extension_does_not_double_count_rounds(tmp_path):
    """In the progress extension path, record_round should be called once, not twice."""
    from refactory_dsh import repair_budget
    from refactory_dsh.fast_ops import _repair_fast
    from refactory_dsh.nn.executor import RunContext

    run = tmp_path / "run"
    ctx = RunContext(run, facts={"name": "n", "brief": "b"})
    ctx.knobs = {"repair_attempts": 1, "repair_cap": 3, "fix_rounds": 5}
    ctx._declared = ("fast-report.json", "repair.txt", "repairs_used",
                     "check_repairs_used", "review_repairs_used",
                     "repair_feedback", repair_budget.OPEN_FINDINGS_FACT,
                     repair_budget.ROUNDS_USED_FACT, "finish_rounds",
                     "convergence_extras_used", "convergence_granted",
                     "check_failures_history", "check_blocker_history")
    ctx.set_fact("repairs_used", 1)
    ctx.set_fact(repair_budget.OPEN_FINDINGS_FACT, ["old-finding"])
    repair_budget.record_round(ctx, ["old-finding"])

    _repair_fast(ctx, ["new-finding-A"], kind="review")

    rounds = repair_budget.rounds_used(ctx.facts)
    assert rounds == 2, f"expected 2 rounds, got {rounds} (double-counted?)"


# ── headless fast-mode gate_strategy auto-proceed ──


def test_headless_create_fast_reaches_emit_without_verdicts(tmp_path, monkeypatch):
    """A headless create_fast run auto-proceeds at gate_strategy without explicit
    verdicts. The CLI writes gate_strategy=proceed to the steering ledger; here
    we do the same and verify the walker reaches the emit node."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from refactory_dsh import steering

    good = render(good_files("headless_create"))
    client = FakeModel([RESEARCH, DESIGN, good, QA_PASS])
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    steering.Ledger(run).verdict("gate_strategy", "proceed", approval=True)
    mode = CreateFastMode()
    state = mode.state_dict()
    state["knobs"]["single_shot"]["value"] = True
    mode.load_state_dict(state)
    result = mode.run(run, model=client,
                      task={"name": "headless_create", "brief": "a reusable counter"})
    assert result.exit_ok, result.error
    emits = [p for p in client.prompts if "write the package" in p.lower() or "current stage" in p.lower()]
    assert len(emits) >= 1, "the run should reach the emit node"


def test_headless_design_fast_reaches_emit_without_verdicts(tmp_path, monkeypatch):
    """A headless design_fast run auto-proceeds at gate_strategy without explicit
    verdicts, via the steering ledger."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from refactory_dsh import steering

    good = "===FILE: answer.py===\nassert 1 + 1 == 2\n"
    client = FakeModel([RESEARCH, DESIGN, good, QA_PASS])
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    steering.Ledger(run).verdict("gate_strategy", "proceed", approval=True)
    result = DesignFastMode().run(run, model=client,
                                  task={"name": "headless_design", "brief": "assert two",
                                        "check": f"{sys.executable} answer.py"})
    assert result.exit_ok, result.error


def test_fast_mode_without_ledger_verdict_stops_at_gate(tmp_path, monkeypatch):
    """Without the ledger verdict (an interactive run), the walker stops at gate_strategy."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))

    good = "===FILE: answer.py===\nassert 1 + 1 == 2\n"
    client = FakeModel([RESEARCH, DESIGN, good, QA_PASS])
    run = tmp_path / "run"
    result = DesignFastMode().run(run, model=client,
                                  task={"name": "wait_test", "brief": "assert two",
                                        "check": f"{sys.executable} answer.py"})
    assert result.gate_stop, "an interactive run should stop at gate_strategy"


# ── no-tty headless signal through the CLI layer ──


def _patch_interactive_run_infra(monkeypatch, tmp_path):
    """Patch away DSH infrastructure so interactive.run reaches the ledger write
    without launching a real DSH process."""
    import io
    import types
    from unittest.mock import MagicMock

    from refactory_dsh import interactive, steering

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    monkeypatch.setattr(interactive, "require_build", lambda **kw: None)
    monkeypatch.setattr("refactory_dsh.steer_probe.find_steer_module", lambda: True)
    monkeypatch.setattr("refactory_dsh.dsh_profile.require", lambda **kw: None)

    class _FakeRoute:
        def __init__(self, *a, **kw): pass
        def context(self):
            return {"provider": "fake", "model": "fake", "worker_backend": "dsh",
                    "permission_mode": "default"}

    monkeypatch.setattr("refactory_dsh.model.DshModelClient", _FakeRoute)
    monkeypatch.setattr(interactive, "require_route", lambda ctx, **kw: ctx)
    monkeypatch.setattr(interactive, "ceo_route", lambda ctx, **kw: ("fake", "fake"))
    monkeypatch.setattr(interactive, "calls_models", lambda s: False)

    workdir = tmp_path / "run"
    workdir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(interactive, "prepare",
                        lambda *a, **kw: ("test-graph", [str(workdir / "g")]))
    monkeypatch.setattr(interactive, "command",
                        lambda *a, **kw: ["true"])

    import contextlib

    @contextlib.contextmanager
    def _fake_ownership(wd):
        yield 0

    monkeypatch.setattr("refactory_dsh.interactive.ownership", _fake_ownership)
    result = types.SimpleNamespace(returncode=0)
    monkeypatch.setattr("refactory_dsh.interactive.run_owned",
                        lambda *a, **kw: result)
    monkeypatch.setattr("refactory_dsh.workers.run_graph_command",
                        lambda *a, **kw: result)
    monkeypatch.setattr("refactory_dsh.workers.environment", lambda ctx: {})
    return workdir


def test_no_tty_fast_mode_auto_proceeds_through_cli(tmp_path, monkeypatch):
    """With no tty (stdin not a terminal) and no --headless flag, a fast mode
    auto-proceeds at gate_strategy through interactive.run."""
    from refactory_dsh import interactive, steering

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    workdir = _patch_interactive_run_infra(monkeypatch, tmp_path)
    interactive.run("default_pack/design_fast", workdir=workdir, headless=False,
                    knobs=["check=true"])
    ledger = steering.Ledger(workdir)
    assert ledger.verdicts().get("gate_strategy") == "proceed", \
        "no-tty fast mode should auto-proceed at gate_strategy"


def test_tty_fast_mode_does_not_auto_proceed_through_cli(tmp_path, monkeypatch):
    """With a tty and no --headless flag, a fast mode does NOT auto-proceed."""
    from refactory_dsh import interactive, steering

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    workdir = _patch_interactive_run_infra(monkeypatch, tmp_path)
    interactive.run("default_pack/design_fast", workdir=workdir, headless=False,
                    knobs=["check=true"])
    ledger = steering.Ledger(workdir)
    assert "gate_strategy" not in ledger.verdicts(), \
        "tty fast mode should NOT auto-proceed"


# ── Issue A: create_fast and edit_fast graphs include prepare_check ──


@pytest.mark.parametrize("cls", [CreateFastMode, EditFastMode])
def test_create_fast_graph_has_prepare_check_between_gate_emit_and_focused_check(cls):
    """create_fast and edit_fast wire prepare_check between gate_emit and focused_check,
    with a reloop edge back to emit for self-check fix-ups."""
    graph = cls().graph()
    assert "prepare_check" in graph.nodes
    node = graph.nodes["prepare_check"]
    assert node.kind == "gate"
    assert "self_check_fixups" in node.knobs
    proceed = [e for e in graph.out_edges("gate_emit") if e.condition == "proceed"]
    assert proceed and proceed[0].target == "prepare_check"
    pc_proceed = [e for e in graph.out_edges("prepare_check") if e.condition == "proceed"]
    assert pc_proceed and pc_proceed[0].target == "focused_check"
    pc_reloop = [e for e in graph.out_edges("prepare_check") if e.condition == "reloop"]
    assert pc_reloop and pc_reloop[0].target == "emit"


def test_design_fast_graph_has_no_prepare_check():
    """design_fast is an artifact mode, not a package mode: it needs no package self-check."""
    graph = DesignFastMode().graph()
    assert "prepare_check" not in graph.nodes


@pytest.mark.parametrize("cls", [CreateFastMode, EditFastMode])
def test_create_fast_declares_self_check_knobs(cls):
    """create_fast and edit_fast declare self_check_fixups and self_check_timeout_s;
    they must not be popped."""
    knobs = cls.declare()
    assert "self_check_fixups" in knobs
    assert "self_check_timeout_s" in knobs


def test_design_fast_still_pops_self_check_knobs():
    knobs = DesignFastMode.declare()
    assert "self_check_fixups" not in knobs
    assert "self_check_timeout_s" not in knobs


# ── Issue B: _package_focused_check records check_failures_history ──


def test_package_focused_check_records_check_failures_history(tmp_path, monkeypatch):
    """_package_focused_check must record check_failures_history so the convergence
    logic in _repair_fast can grant extra rounds."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    name = "fast_counter"
    mode = CreateFastMode()
    state = mode.state_dict()
    state["knobs"]["single_shot"]["value"] = True
    mode.load_state_dict(state)
    model = FakeModel([RESEARCH, DESIGN, render(good_files(name)), QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": name, "brief": "a reusable counter"})
    assert run.exit_ok, run.error
    history = run.facts.get("check_failures_history")
    assert history is not None, "check_failures_history must be set by _package_focused_check"


# ── Issue C: stage_says returns compact fence-violation message ──


def test_stage_says_fence_violation_is_one_line(tmp_path):
    """stage_says returns a compact message for reached_outside receipts instead of
    the full 2KB ReachedOutside str."""
    from types import SimpleNamespace

    findings = [
        "bash cd /other/path was refused (outside the run folder)",
        "write /tmp/file.py writes in a shared temporary folder outside the run",
        "bash ls /another/path reaches /another/path, inside another run's folder /runs/other",
    ]
    ctx = SimpleNamespace(
        read_json=lambda name, default: (
            {"status": "reached_outside", "findings": findings, "ok": False}
            if name == "smoke.json" else default),
        workdir=tmp_path,
    )
    from refactory_dsh.package_check import stage_says
    result = stage_says(ctx, "smoke")
    assert "reached outside" in result
    assert len(result) < 300
    assert "(and 1 more)" in result
