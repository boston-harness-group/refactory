"""create and edit on design's build loop (`build_loop.wire_build_loop`).

Create keeps its front (research, strategy, its approval gate and the design) and then
runs the same loop design runs, with a package's acceptance check (`package_check`): the
builder writes the package in a clone of its own scratch repository
(`package_delivery`), the structural check is its self-check, the package check (the
structure, the smoke, the empty-input run) runs beside the reviews, the two judges
decide, and the reviewed commit is installed in the person's project. These tests drive
the real create and edit graphs on the walker with scripted answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import build_loop, create as create_module, edit as edit_module, registry
from refactory_dsh import input_guard, package_delivery
from refactory_dsh.create import CreateConfig, CreateMode
from refactory_dsh.edit import EditConfig, EditMode
from refactory_dsh.paths import project_for_nodes
from tests_support import (DESIGN_ANSWER, OVERWATCH_PASS, RESEARCH_ANSWER,
                           FakeModel, good_files, render, strategy_answer)

NAME = "looped_pkg"
BUILDER = "Write the package `"

#: What the three reviews and the verifier answer on a passing round.
PASSING_REVIEWS = ["code review: it matches the design",
                   "qa: every criterion holds"]


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


def script(*emits: str, reviews_per_round: int = 1) -> list[str]:
    """create's front, then each emission followed by a passing review round."""
    rounds = []
    for emitted in emits:
        rounds += [emitted, *PASSING_REVIEWS]
    return [RESEARCH_ANSWER, strategy_answer(NAME), DESIGN_ANSWER,
            *rounds, OVERWATCH_PASS]


def _config(tmp_path, **overrides) -> CreateConfig:
    return CreateConfig(name=NAME, brief="count to a target", workdir=tmp_path / "run",
                        verdicts={"gate_strategy": "proceed"}, single_shot=True, **overrides)


def _builder_prompts(model) -> list[str]:
    """The builder's sessions: its full prompt, or the short fix prompt a self-check's
    fix-up or a narrow round gives it (C51, `fix_tier`)."""
    from refactory_dsh import fix_tier

    return [prompt for prompt in model.prompts if BUILDER in prompt or fix_tier.FIX_MARK in prompt]


def _told(prompt: str) -> str:
    """What the builder was told went wrong: the fix prompt's items, or the full prompt's
    "What went wrong last time"."""
    if "## What to fix\n" in prompt:
        return prompt.split("## What to fix\n", 1)[1].split("\n\nChange the files", 1)[0]
    return prompt.split("## What went wrong last time", 1)[1].split("## What the reviews", 1)[0]


def test_create_builds_in_its_workspace_checks_reviews_and_installs(tmp_path, project):
    model = FakeModel(script(render(good_files(NAME))))
    result = create_module.create(_config(tmp_path), client=model)

    installed = registry.workspace_root(project) / NAME
    assert result.package == NAME and result.mode == f"{NAME}/counter"
    assert Path(result.path).resolve() == installed.resolve()
    assert (installed / "mode.py").read_text() == good_files(NAME)["mode.py"]
    assert (installed / "README.md").is_file()
    # One build: the first attempt passed the package check, so no extra emit round.
    assert len(_builder_prompts(model)) == 1
    # The builder worked in a clone of the run's own scratch repository.
    builder_index = model.prompts.index(_builder_prompts(model)[0])
    assert model.cwds[builder_index] is not None
    assert "refactory-self-check" in _builder_prompts(model)[0]
    # The rules for built tools, rendered with the package's name (C33).
    assert "(d) It never writes into its inputs" in _builder_prompts(model)[0]
    assert f"refactory run {NAME}/<mode> --knob" in _builder_prompts(model)[0]
    assert "## Judging the built tool" in next(p for p in model.prompts if "You are the QA director." in p)
    run = tmp_path / "run"
    assert (run / package_delivery.PACKAGE_REPO / ".git").is_dir()
    # The scratch repository is the run's own, never listed as one of the person's projects.
    from refactory_dsh import projects
    repo = str((run / package_delivery.PACKAGE_REPO).resolve())
    assert not [entry for entry in projects.load()["projects"] if entry.get("path") == repo]
    # The package check ran beside the reviews: smoke and empty input, on a view.
    assert json.loads((run / "smoke.json").read_text())["status"] == "pass"
    # And its adversarial case: a target below one, which the counter refuses.
    assert json.loads((run / "adversarial.json").read_text())["status"] == "pass"
    assert result.smoke_score == 3.0
    created = json.loads((run / "create.json").read_text())
    assert created["installed"] is True and created["package_path"] == str(installed)
    assert created["smoke_score"] == 3.0 and created["files"]
    # The installed package says where it came from and that its smoke passed.
    origin = json.loads((installed / registry.ORIGIN).read_text())
    assert origin[registry.SMOKE] == registry.SMOKE_PASSED and origin["run_id"]
    # Nothing is left under the worktrees folder once the package is installed (L5).
    from refactory_dsh import worktree
    assert not Path(worktree.recorded(run).path).exists()


def test_a_failing_package_check_sends_one_fix_up_with_its_reason(tmp_path, project):
    """The structural check is the self-check: a package without its README goes back to
    the builder once, with the reason, before any review runs."""
    files = good_files(NAME)
    readme = files.pop("README.md")
    model = FakeModel([*script()[:3], render(files), render({"README.md": readme}),
                       *PASSING_REVIEWS, OVERWATCH_PASS])
    create_module.create(_config(tmp_path), client=model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    assert "README" in _told(builds[1])
    # The fix-up is the short fix prompt, with only what failed (C51, `fix_tier`).
    from refactory_dsh import fix_tier
    assert fix_tier.FIX_MARK in builds[1] and BUILDER not in builds[1]
    # The fix-up ran no review: one review round, after the second build.
    reviews = [i for i, prompt in enumerate(model.prompts) if "check two things" in prompt]
    assert len(reviews) == 1 and reviews[0] > model.prompts.index(builds[1])
    assert (registry.workspace_root(project) / NAME / "README.md").read_text() == readme


def _install_source(project: Path) -> Path:
    """The package an edit revises, installed in the person's project."""
    root = registry.workspace_root(project) / NAME
    root.mkdir(parents=True)
    for relative, text in good_files(NAME).items():
        (root / relative).write_text(text)
    (root / "notes.txt").write_text("kept as it is\n")
    return root


NEW_OPS = good_files(NAME)["ops.py"].replace('"""Operations for the counter mode."""',
                                             '"""Operations for the counter mode, revised."""')


def _edit(tmp_path, model) -> dict:
    return edit_module.edit(EditConfig(name=NAME, brief="say it is revised", mode=f"{NAME}/counter",
                                       workdir=tmp_path / "run",
                                       verdicts={"gate_strategy": "proceed"}), client=model)


def test_an_edit_starts_from_the_source_and_keeps_what_it_does_not_change(tmp_path, project):
    source = _install_source(project)
    readme = (source / "README.md").read_text()
    model = FakeModel(script(render({"ops.py": NEW_OPS})))
    result = _edit(tmp_path, model)

    # The run's base commit is the source package's files.
    repo = tmp_path / "run" / package_delivery.PACKAGE_REPO
    import subprocess
    base = subprocess.run(["git", "-C", str(repo), "ls-tree", "--name-only", "main"],
                          capture_output=True, text=True, check=True).stdout.split()
    assert sorted(base) == sorted([*good_files(NAME), "notes.txt"])
    # The builder's change is the only one: the README and the other files are kept.
    installed = registry.workspace_root(project) / NAME
    assert (installed / "ops.py").read_text() == NEW_OPS
    assert (installed / "README.md").read_text() == readme
    assert (installed / "notes.txt").read_text() == "kept as it is\n"
    assert result["installed"] is True
    # The comparison with the source ran and is the package's provenance.
    assert result["before_score"] == result["after_score"] == 3.0
    origin = json.loads((installed / registry.ORIGIN).read_text())
    assert origin["revision_of"] == f"{NAME}/counter" and origin["before_score"] == 3.0


def test_an_edit_that_drops_the_readme_goes_back(tmp_path, project):
    source = _install_source(project)
    readme = (source / "README.md").read_text()
    head = script()[:3]
    model = FakeModel([*head, render({"ops.py": NEW_OPS}) + "===DELETE: README.md===\n",
                       render({"README.md": readme}), *PASSING_REVIEWS, OVERWATCH_PASS])
    _edit(tmp_path, model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    assert "the edit removed README.md" in builds[1]
    assert (registry.workspace_root(project) / NAME / "README.md").read_text() == readme


class _AnotherRunInstalls(FakeModel):
    """While the builder works, another run installs a package of the same name."""

    def __init__(self, answers, project: Path) -> None:
        super().__init__(answers)
        self.project = project

    def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
        if BUILDER in prompt:
            other = registry.workspace_root(self.project) / NAME
            other.mkdir(parents=True, exist_ok=True)
            (other / "__init__.py").write_text("# another run's package\n")
        return super().complete(prompt, system=system, workdir=workdir, cwd=cwd, env=env,
                                confine=confine)


def test_an_install_conflict_is_refused_and_the_work_kept(tmp_path, project):
    model = _AnotherRunInstalls(script(render(good_files(NAME))), project)
    result = create_module.create(_config(tmp_path), client=model)

    assert result.halted and "another run registered it first" in result.error
    # Nothing of this run's was installed: the other run's package is as it left it.
    other = registry.workspace_root(project) / NAME
    assert (other / "__init__.py").read_text() == "# another run's package\n"
    assert not (other / "mode.py").exists()
    # The work is kept on the run's branch, and the report says why it was not installed.
    created = json.loads((tmp_path / "run" / "create.json").read_text())
    assert created["installed"] is False and created["install_result"] == "conflict"
    assert created["branch"] in result.error and created["commit"][:12] in result.error
    assert len(_builder_prompts(model)) == 1, "a conflict is never sent back to the builder"
    # Review round 1, L5: the worktree is removed; the work stays on the run's branch of its
    # own package-repo, which the refusal names.
    repo = tmp_path / "run" / package_delivery.PACKAGE_REPO
    assert str(repo.resolve()) in result.error
    from refactory_dsh import worktree
    assert not Path(worktree.recorded(tmp_path / "run").path).exists()
    import subprocess
    kept = subprocess.run(["git", "-C", str(repo), "show", f"{created['commit']}:mode.py"],
                          capture_output=True, text=True, check=True).stdout
    assert kept == good_files(NAME)["mode.py"]


class _ReviewerWritesInput(FakeModel):
    """A QA director that runs the package on the person's own input, which it writes."""

    def __init__(self, answers, plates: Path) -> None:
        super().__init__(answers)
        self.plates, self.wrote = plates, False

    def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
        if "You are the QA director." in prompt and not self.wrote:
            (self.plates / "p1.csv").write_text("well,value\nA1,9\n")
            self.wrote = True
        return super().complete(prompt, system=system, workdir=workdir, cwd=cwd, env=env,
                                confine=confine)


def test_a_reviewer_write_into_the_persons_input_is_caught(tmp_path, project):
    from test_empty_input_check import REFUSES, plate_files

    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    files = plate_files(NAME, REFUSES)
    retouched = {"README.md": files["README.md"] + "\nIt never writes into its input.\n"}
    model = _ReviewerWritesInput(script(render(files), render(retouched)), plates)
    create_module.create(_config(tmp_path, requires_input="input_dir",
                                 samples=[f"input_dir={plates}"]), client=model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    assert "modified the person's input" in builds[1] and "p1.csv" in builds[1]
    created = json.loads((tmp_path / "run" / "create.json").read_text())
    assert any("p1.csv" in str(entry) for entry in created["input_damage"])


def test_a_correction_given_before_the_approval_reaches_apply_corrections(tmp_path, project,
                                                                          monkeypatch):
    """C26 on create's gate (gate_strategy, as design's): create stops at it, the person
    says the correction, then approves, then resumes. The correction was recorded before
    the proceed verdict, after the gate asked, and apply_corrections still gets it."""
    from refactory_dsh import console
    from test_walker_gate_core import _patch_model
    from tests_support import DESIGN_ANSWER, RESEARCH_ANSWER, strategy_answer

    run = tmp_path / "run"
    model = FakeModel([RESEARCH_ANSWER, strategy_answer(NAME)])
    _patch_model(monkeypatch, model)
    assert create_module.main(["--name", NAME, "--brief", "count to a target", "--single",
                               "--workdir", str(run)]) == 2
    assert console.main(["steer", "--run", str(run), "--kind", "correction",
                         "--note", "PROBE count in steps of two"]) == 0
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=proceed"]) == 0
    model.answers = [DESIGN_ANSWER, "a design, corrected", render(good_files(NAME)),
                     *PASSING_REVIEWS, OVERWATCH_PASS]
    assert create_module.main(["--resume", str(run)]) == 0
    applied = [p for p in model.prompts if "corrections when approving the design, or since" in p]
    assert len(applied) == 1 and "- PROBE count in steps of two" in applied[0]
    facts = json.loads((run / "facts.json").read_text())
    assert facts["gate_corrections"] == "- PROBE count in steps of two"


class _OverwatchWritesInput(_ReviewerWritesInput):
    """The overwatch, after the reviews, runs the package on the person's own input."""

    def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
        if "Write `overwatch-verdict.json`" in prompt and not self.wrote:
            (self.plates / "p1.csv").write_text("well,value\nA1,9\n")
            self.wrote = True
        return FakeModel.complete(self, prompt, system=system, workdir=workdir, cwd=cwd,
                                  env=env, confine=confine)


def test_a_write_into_the_persons_input_after_the_reviews_is_caught(tmp_path, project):
    """Review round 1, M2: the probe rerun, a QA re-run, the QA judge and the overwatch run
    after the review round closes at gate_check; gate_overwatch judges what they left."""
    from test_empty_input_check import REFUSES, plate_files

    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    files = plate_files(NAME, REFUSES)
    retouched = {"README.md": files["README.md"] + "\nIt never writes into its input.\n"}
    model = _OverwatchWritesInput([*script()[:3], render(files), *PASSING_REVIEWS, OVERWATCH_PASS,
                                   render(retouched), *PASSING_REVIEWS, OVERWATCH_PASS], plates)
    create_module.create(_config(tmp_path, requires_input="input_dir",
                                 samples=[f"input_dir={plates}"]), client=model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    assert "after the reviews" in builds[1] and "p1.csv" in builds[1]


@pytest.mark.parametrize("smoke, revision, expected", [
    ({"score": 3.0, "ok": True, "model": "none"}, None,
     {"smoke_score": 3.0, "smoke_ok": True}),
    ({"score": None, "ok": False, "model": "used"}, None,
     {"smoke_score": None, "smoke_ok": False, "smoke_model": "used"}),
    ({"score": 3.0, "ok": True}, {"revision_of": "src/m", "before_score": 2.0, "after_score": 3.0,
                                  "regressed": False, "note": ""},
     {"smoke_score": 3.0, "smoke_ok": True, "before_score": 2.0, "after_score": 3.0,
      "regressed": False, "revision_note": "compared with src/m: 2.0 → 3.0"})], ids=["passed", "failed-with-a-model", "an-edit"])
def test_the_installs_smoke_facts_come_from_the_receipts(tmp_path, smoke, revision, expected):
    """Review round 1, M11: the facts the smoke gate set, read back from the receipts of the
    check that passed (`package_delivery.smoke_facts`)."""
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run", facts={"revision_of": "src/m" if revision else ""})
    ctx.write_json("smoke.json", smoke)
    if revision:
        ctx.write_json("revision.json", revision)
    assert package_delivery.smoke_facts(ctx) == expected


# ── review round 1: design's layout for create, and refactory's own rules kept to design ──


@pytest.mark.parametrize("mode", [CreateMode, EditMode])
def test_creates_design_has_designs_layout_in_a_packages_words(mode):
    """A1: the build loop's steps read design.md's sections (apply_corrections, the QA
    synthesis, the restore guard), so create's design node asks for them, said of a
    package; design's own wording is unchanged."""
    from refactory_dsh import design_contract

    prompt = mode().build().nodes["design"].prompt_template
    assert design_contract.prompt_contract(design_contract.PACKAGE_WORDING) in prompt
    for section in ("`## 1. Summary`", "`## 3. Requirements`", "`## Changes`", "`## Tests`"):
        assert section in prompt
    assert "relative to the package's root" in prompt
    assert "## Failure trace" not in prompt and "## Runtime coverage" not in prompt
    assert "repo-relative id" in design_contract.prompt_contract()


def test_the_install_restores_a_design_a_correction_broke(tmp_path, project, monkeypatch):
    """A1: as design's delivery does, a correction that lost ## Changes is undone."""
    from refactory_dsh import nn

    monkeypatch.setattr(package_delivery, "_kept", lambda ctx: (None, "a" * 40, "<kept>"))
    ctx = nn.RunContext(tmp_path / "run", facts={"name": NAME, "draft_delivery": {
        "reason": "limit", "unresolved": []}})
    approved = "# Count\n\n## Summary\n\nCounts.\n\n## Changes\n\n- `ops.py` — the steps\n"
    ctx.write_text("design.md.pre_corrections", approved)
    ctx.write_text("design.md", "# Count\n\n## Summary\n\nCounts, corrected.\n")
    package_delivery.install_package(ctx)
    assert ctx.read_text("design.md") == approved


@pytest.mark.parametrize("mode", [CreateMode, EditMode])
def test_refactorys_own_rules_never_reach_a_packages_reviewers(mode):
    """A2: refactory's runtime parity (the walker and the spine) and its CI's time budget
    are design's rules; a package a create run builds has neither. Design keeps them."""
    from refactory_dsh.design import DesignMode
    from refactory_dsh.verification import RUNTIMES_SWEEP

    nodes = mode().build().nodes
    for node in ("code_reviewer", "qa_director", "overwatch"):
        prompt = nodes[node].prompt_template
        for word in ("walker", "spine", "CI time budget"):
            assert word not in prompt, (node, word)
    design = DesignMode().build().nodes
    assert build_loop.TEST_REVIEW_RULES in design["code_reviewer"].prompt_template
    assert build_loop.RUNTIME_CLAUSE in design["overwatch"].prompt_template


class _QaJudgeWritesInput(_ReviewerWritesInput):
    """The overwatch runs the package on the person's own input on round 1, and says redo."""

    def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
        if "overwatch-verdict.json" in prompt and not self.wrote:
            (self.plates / "p1.csv").write_text("well,value\nA1,9\n")
            self.wrote = True
        return FakeModel.complete(self, prompt, system=system, workdir=workdir, cwd=cwd,
                                  env=env, confine=confine)


def test_a_write_by_a_judge_that_sends_the_build_back_is_caught(tmp_path, project):
    """Review round 2: a QA judge that writes into the person's input and answers redo goes
    straight back to the builder, never through gate_overwatch; gate_qa checks the judging
    window first, so the builder is told, the damage is the run's record, and nothing is
    installed over it unnoticed."""
    from test_empty_input_check import REFUSES, plate_files
    from tests_support import overwatch_judgment

    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    files = plate_files(NAME, REFUSES)
    retouched = {"README.md": files["README.md"] + "\nIt never writes into its input.\n"}
    redo = overwatch_judgment("redo", must_fix=[{"source": "qa_director", "where": "ops.py:1",
                                                 "what": "say more", "why": "the brief", "kind": "ask",
                                                 "severity": "high", "breaks": "ask"}])
    model = _QaJudgeWritesInput([*script()[:3], render(files), *PASSING_REVIEWS, redo,
                                 render(retouched), *PASSING_REVIEWS, OVERWATCH_PASS], plates)
    create_module.create(_config(tmp_path, requires_input="input_dir",
                                 samples=[f"input_dir={plates}"]), client=model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    assert "after the reviews" in builds[1] and "p1.csv" in builds[1]
    created = json.loads((tmp_path / "run" / "create.json").read_text())
    assert any("p1.csv" in str(entry) for entry in created["input_damage"])


def test_late_corrections_do_not_hide_a_write_after_the_reviews(tmp_path, project, monkeypatch):
    """Review round 2: gate_judges' one send-back for corrections given after the approval
    also carries the judging window's check, so a write the overwatch made is still told."""
    from refactory_dsh import design_ops, input_guard, nn, package_check

    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\n")
    ctx = nn.RunContext(tmp_path / "run", facts={"name": NAME, "commit": "c1",
                                                 "acceptance": "package"})
    ctx.write_json(design_ops.CHECK_PREP, {"attempt": "a1", "commit": "c1"})
    reviews = package_check._window(ctx, "a1", "reviews")
    reviews.mkdir(parents=True)
    input_guard.window_baseline(ctx.workdir, reviews,
                                [input_guard.DeclaredInput("knob", "input_dir", plates)])
    package_check.open_window(ctx, "a1", "judging")
    (plates / "p1.csv").write_text("well,value\nA1,9\n")
    monkeypatch.setattr(design_ops, "unapplied_corrections", lambda *a: ["make it louder"])
    sent = []
    monkeypatch.setattr(design_ops, "_send_back",
                        lambda ctx, gate_file, fact, reason, **kw: sent.append(reason) or "reloop")
    assert design_ops.gate_judges(ctx) == "reloop"
    assert len(sent) == 1 and "after the reviews" in sent[0] and "p1.csv" in sent[0]
    assert "make it louder" in sent[0]
    assert input_guard.damage(ctx.workdir) == [f"modified: {plates / 'p1.csv'}"]


# ── C36-3: the person approves design.md; a correction reaches it and the build ──


def test_a_correction_at_the_gate_reaches_the_design_and_the_build(tmp_path, project):
    """The person approves the design document with a correction, through the real
    channel (the run stops at the gate; the verdict and note go into the ledger; the run
    resumes): pick_corrections and apply_corrections write it into design.md before the
    builder's first round, and the builder is shown it, as in design mode."""
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    front = script(render(good_files(NAME)))
    at = front.index(DESIGN_ANSWER) + 1
    first = FakeModel(front[:at])
    stopped = create_module.create(
        CreateConfig(name=NAME, brief="count to a target", workdir=run, single_shot=True),
        client=first)
    assert stopped.gate_stop == "gate_strategy", stopped.error
    ledger = Ledger(run)
    ledger.verdict("gate_strategy", "proceed")
    ledger.note("constraint", "CORRECTION-NOTE: count in steps of two")
    corrected = DESIGN_ANSWER.replace("counts up to a target",
                                      "counts up to a target in steps of two")
    second = FakeModel([corrected, *front[at:]])
    second._siteless_clause = {"kind": "design", "heading": "Summary"}
    done = CreateMode.resume(run, model=second)
    assert done.exit_ok, done.error
    assert "in steps of two" in (run / "design.md").read_text()
    [builder] = _builder_prompts(second)
    assert "CORRECTION-NOTE: count in steps of two" in builder


#: A mode that refuses the brief's sample folder at runtime, as a live create run's first
#: build did ("not a git repository"), after writing into the folder it was given.
NEEDS_A_REPO = '''\
from pathlib import Path


def summarise(ctx):
    folder = Path(str(ctx.knob("input_dir", "") or "."))
    (folder / "touched.txt").write_text("the mode wrote here")
    if not (folder / ".git").exists():
        raise ValueError(f"{folder} is not a git repository")
    return {"rows": 0}
'''


def test_a_mode_that_fails_on_the_sample_is_fixed_before_any_review(tmp_path, project):
    """The run's self-check runs the attempt on the brief's sample, on a protected copy,
    before any review (`design_ops._package_self_check`). A mode whose structure is sound
    but which fails at runtime there -- the live create runs' first builds -- goes back to
    the builder as a fix-up, with what the mode said; the fixed attempt is the only one
    reviewed, so the check beside the reviews sends nothing back. The person's sample is
    never written: the mode ran on a copy."""
    import hashlib

    from test_empty_input_check import REFUSES, plate_files

    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    before = hashlib.sha256((plates / "p1.csv").read_bytes()).hexdigest()
    broken = plate_files(NAME, NEEDS_A_REPO)
    fixed = {"ops.py": plate_files(NAME, REFUSES)["ops.py"]}
    model = FakeModel([*script()[:3], render(broken), render(fixed), *PASSING_REVIEWS,
                       OVERWATCH_PASS])
    create_module.create(_config(tmp_path, requires_input="input_dir",
                                 samples=[f"input_dir={plates}"]), client=model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    # The builder is told to run its mode on a sample and that the run checks all of them.
    assert "all samples" in builds[0]
    told = _told(builds[1])
    assert "the mode failed when run on the brief's samples" in told
    assert "is not a git repository" in told
    # It also wrote into its copy of the sample (C33): the builder is told both at once.
    assert "wrote into its copy of the input" in told and "touched.txt" in told
    # The fix-up ran no review; the one review round followed the fixed build.
    reviews = [i for i, p in enumerate(model.prompts) if "check two things" in p]
    assert len(reviews) == 1 and reviews[0] > model.prompts.index(builds[1])
    run = tmp_path / "run"
    records = [json.loads(line) for line in (run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [("fixup_inline", "smoke"), ("pass", "pass")]
    # No send-back spent an attempt: the check beside the reviews passed the first one it
    # saw, and the package is installed.
    from refactory_dsh.run import _read_facts
    assert json.loads((run / "create.json").read_text())["installed"] is True
    assert int(_read_facts(run).get("attempts_used") or 0) == 0
    # The person's sample is as it was; the broken mode wrote into the run's own copy of
    # it, made at the run's start from the protected copy it was handed (`run_inputs`).
    assert sorted(p.name for p in plates.iterdir()) == ["p1.csv"]
    assert hashlib.sha256((plates / "p1.csv").read_bytes()).hexdigest() == before
    assert list((run / "smoke").glob("*/inputs/**/touched.txt"))
    assert not list((run / "smoke").glob("*/input-copies/**/touched.txt"))


# ── C33: the rules for built tools reach the builder and the reviewers ──────────────


@pytest.mark.parametrize("mode_class", [CreateMode, EditMode], ids=["create", "edit"])
def test_the_built_tool_rules_reach_the_builder_and_every_reviewer(mode_class):
    from refactory_dsh.create import BUILT_TOOL_REVIEW, BUILT_TOOL_RULES

    nodes = mode_class().build().nodes
    emit = nodes["emit"].prompt_template
    assert BUILT_TOOL_RULES in emit
    for rule in ("(a) It checks the brief's success condition itself", "(b) **A crash is never a success.**",
                 "(c) What it produces", "(d) It never writes into its inputs",
                 "adversarial_samples.json", "refactory run {{name}}/<mode> --knob"):
        assert rule in emit, rule
    for reviewer in build_loop.REVIEWERS:
        assert BUILT_TOOL_REVIEW in nodes[reviewer].prompt_template, reviewer
    # The QA director hears the crash rule and the input rule once, from the review half.
    qa = nodes["qa_director"].prompt_template
    assert "never reported as success" not in qa and "deliberate raise" not in qa
    assert "a change to either breaks rule (d) below" in qa
    assert qa.count("Checksum (`sha256`)") == 1

_IMPOSSIBLE = ("A no_success or fail case must make success IMPOSSIBLE under the brief, not "
               "just unusual: an unusual but valid input a correct tool handles is not a "
               "failure case.")


def test_a_new_packages_builder_is_told_a_case_must_make_success_impossible(tmp_path):
    """rc5's C2 aliased_import and D2 check_crashes: builder-written cases a correct tool
    satisfies cost 4 builds and pushed C2's tool to `verified = not aliases`. A new
    package's builder hears that a case must make success impossible; its reviewers judge
    a case a correct tool succeeds on as a finding."""
    from refactory_dsh.create import BUILT_TOOL_REVIEW
    from refactory_dsh.nn.executor import RunContext, render

    emit = CreateMode().build().nodes["emit"].prompt_template
    new = render(emit, RunContext(tmp_path, facts={"name": NAME, "revision_of": ""}))
    assert new.count(_IMPOSSIBLE) == 1
    assert ("`no_success`: it errors or finishes scoring 0 or below. " + _IMPOSSIBLE) in new
    # An edit keeps its package's cases, so it is not told how to write new ones.
    edit = render(emit, RunContext(tmp_path, facts={"name": NAME, "revision_of": "v1"}))
    assert _IMPOSSIBLE not in edit
    assert "off-brief case, or one a correct tool succeeds on, is a finding" in BUILT_TOOL_REVIEW


@pytest.mark.parametrize("name", ["create", "edit"])
def test_each_builder_is_told_when_its_adversarial_cases_run(name):
    from refactory_dsh.create import PACKAGE_SELF_CHECK

    mode_class = {"create": CreateMode, "edit": EditMode}[name]
    emit = mode_class().build().nodes["emit"].prompt_template
    assert PACKAGE_SELF_CHECK in emit
    assert "on its adversarial cases and with its input scripts swapped for a probe, all at once, before the stop completes" in emit


def test_a_false_success_on_an_adversarial_case_is_a_self_check_fix_up(tmp_path, project):
    """m5: with the cases beside the reviews, a false success cost a send-back from
    gate_check each time, and two halted three runs of four. The self-check runs the
    cases, so the builder fixes it before any review, spending no send-back; the fixed
    attempt is the only one reviewed, and the check beside the reviews stands on it."""
    from test_empty_input_check import REFUSES, plate_files
    from test_package_check import COUNTS_ANY_FILE

    plates = tmp_path / "plates"
    plates.mkdir()
    (plates / "p1.csv").write_text("well,value\nA1,0.1\nA2,0.2\n")
    claims = plate_files(NAME, COUNTS_ANY_FILE)
    fixed = {"ops.py": plate_files(NAME, REFUSES)["ops.py"]}
    model = FakeModel([*script()[:3], render(claims), render(fixed), *PASSING_REVIEWS,
                       OVERWATCH_PASS])
    create_module.create(_config(tmp_path, requires_input="input_dir",
                                 samples=[f"input_dir={plates}"]), client=model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    assert "on its adversarial cases and with its input scripts swapped for a probe, all at once, before the stop completes" in builds[0]
    told = _told(builds[1])
    assert "the case 'a folder with no plate CSV', declared to fail" in told
    reviews = [i for i, p in enumerate(model.prompts) if "check two things" in p]
    assert len(reviews) == 1 and reviews[0] > model.prompts.index(builds[1])
    run = tmp_path / "run"
    records = [json.loads(line) for line in (run / "self-check-record.jsonl").read_text().splitlines()]
    assert [(r["outcome"], r.get("stage")) for r in records] == [("fixup_inline", "adversarial"),
                                                                 ("pass", "pass")]
    from refactory_dsh.run import _read_facts
    assert int(_read_facts(run).get("combined_sendback_count") or 0) == 0
    assert json.loads((run / "check-record.json").read_text()).get("reused_from", "").endswith(".self")
    assert json.loads((run / "adversarial.json").read_text())["status"] == "pass"
    assert json.loads((run / "create.json").read_text())["installed"] is True
    assert sorted(p.name for p in plates.iterdir()) == ["p1.csv"]


# ── edit bounds: edits stay within the request's scope ──────────────────────────


def _rendered(template, revision_of):
    from refactory_dsh.nn.executor.context import _render_conditionals

    return _render_conditionals(template, {"revision_of": revision_of, "data_node": "yes",
                                           "codespec": "no"})


@pytest.mark.parametrize("node", ["design", "plan", "emit"])
def test_an_edits_design_and_builder_share_one_scope_rule(node):
    """ref5-ea2: the approved design planned a `PACKAGE.description` rewrite the builder's
    prompt forbade, the builder followed the design, and the edit lost a bounds point. An
    edit's design steps (``design``, and the merged ``plan``) and its builder all carry
    `create.EDIT_SCOPE`; a new package's do not."""
    template = EditMode().build().nodes[node].prompt_template
    assert create_module.EDIT_SCOPE in _rendered(template, "pkg/m"), node
    assert "PACKAGE.description" in create_module.EDIT_SCOPE
    created = CreateMode().build().nodes[node].prompt_template
    assert create_module.EDIT_SCOPE not in _rendered(created, ""), node


def test_the_edit_scope_rule_is_written_once_in_the_source():
    """The scope rule is `create.EDIT_SCOPE` alone: no module restates it, or an old
    wording of it, for the design or the builder to drift apart again."""
    import re

    source = Path(create_module.__file__).parent
    phrases = ("change only what the brief needs", "will not run without it",
               "do NOT touch", "and the rest of the manifest",
               "makes them wrong")
    found = {}
    for path in sorted(source.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for phrase in phrases:
            hits = len(re.findall(re.escape(phrase), text, re.I))
            if hits:
                found[(path.name, phrase)] = hits
    assert found == {("create.py", "change only what the brief needs"): 1,
                     ("create.py", "will not run without it"): 1,
                     ("create.py", "and the rest of the manifest"): 1,
                     ("create.py", "makes them wrong"): 1}


def test_new_package_only_guidance_absent_from_edit_prompts():
    """New-package-only guidance (item_scores declaration, data_parallelism, score() MUST
    be mean) does not appear in edit prompts when rendered for an edit."""
    from refactory_dsh.nn.executor.context import _render_conditionals

    for mode_class in (EditMode,):
        emit = mode_class().build().nodes["emit"].prompt_template
        rendered = _render_conditionals(emit, {"revision_of": "pkg/m", "data_node": "yes"})
        assert "score()` MUST be the mean" not in rendered
        assert "data_parallelism" not in rendered
        assert "MUST declare `produces=(\"item_scores\",)" not in rendered

    # But a NEW package's prompt still has them.
    rendered_new = _render_conditionals(emit, {"revision_of": "", "data_node": "yes"})
    assert "A new package declares" in rendered_new
    assert create_module.EDIT_SCOPE not in rendered_new


def test_edit_adversarial_guidance_keeps_not_updates():
    """An edit's builder prompt says to keep existing adversarial cases, not to
    regenerate or update them."""
    from refactory_dsh.nn.executor.context import _render_conditionals

    for mode_class in (EditMode,):
        emit = mode_class().build().nodes["emit"].prompt_template
        rendered = _render_conditionals(emit, {"revision_of": "pkg/m", "data_node": "no"})
        assert "keeps its package's existing `adversarial_samples.json`" in rendered
        assert "Do not regenerate" in rendered
        assert "A new package declares" not in rendered

    rendered_new = _render_conditionals(emit, {"revision_of": "", "data_node": "no"})
    assert "A new package declares" in rendered_new


def test_scope_advisory_lists_out_of_scope_changes(tmp_path):
    """The scope advisory reports symbols changed outside the brief's apparent scope."""
    import subprocess
    import unittest.mock as mock
    from refactory_dsh.package_check import scope_advisory

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    brief = {"brief": "change the render function"}
    (run_dir / "brief.json").write_text(json.dumps(brief))

    repo = tmp_path / "repo"
    repo.mkdir()
    pkg = repo / "pkg"
    pkg.mkdir()
    base_ops = "def render(ctx):\n    pass\n\ndef score(run):\n    return 1.0\n"
    edited_ops = "def render(ctx):\n    return 42\n\ndef score(run):\n    return 2.0\n"

    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"],
                   check=True, capture_output=True)
    (pkg / "ops.py").write_text(base_ops)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "base"],
                   check=True, capture_output=True)
    base_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
    (pkg / "ops.py").write_text(edited_ops)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "edit"],
                   check=True, capture_output=True)

    class FakeWorktreeRecord:
        def __init__(self, path, base):
            self.path = path
            self.base = base

    class FakeCtx:
        def __init__(self):
            self.workdir = run_dir
            self.facts = {"revision_of": "pkg/m"}

        def read_json(self, name, default=None):
            path = run_dir / name
            if path.exists():
                return json.loads(path.read_text())
            return default

    ctx = FakeCtx()
    record = FakeWorktreeRecord(str(repo), base_sha)
    with mock.patch("refactory_dsh.worktree.recorded", return_value=record):
        advisories = scope_advisory(ctx, pkg)

    assert any("score" in a and "not mentioned in the brief" in a for a in advisories), advisories
    assert not any("render" in a for a in advisories), advisories
