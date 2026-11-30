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
from tests_support import (DESIGN_ANSWER, OVERWATCH_PASS, PERSPECTIVES_ANSWER, RESEARCH_ANSWER,
                           VERIFICATION_ANSWER, FakeModel, good_files, render, strategy_answer)

NAME = "looped_pkg"
BUILDER = "Write the package `"

#: What the three reviews and the verifier answer on a passing round.
PASSING_REVIEWS = ["health: the package runs", "code review: it matches the design",
                   "qa: every criterion holds", VERIFICATION_ANSWER]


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
    return [RESEARCH_ANSWER, PERSPECTIVES_ANSWER, strategy_answer(NAME), DESIGN_ANSWER,
            *rounds, OVERWATCH_PASS]


def _config(tmp_path, **overrides) -> CreateConfig:
    return CreateConfig(name=NAME, brief="count to a target", workdir=tmp_path / "run",
                        verdicts={"gate_strategy": "proceed"}, single_shot=True, **overrides)


def _builder_prompts(model) -> list[str]:
    return [prompt for prompt in model.prompts if BUILDER in prompt]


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
    assert "refactory-package-check" in _builder_prompts(model)[0]
    # The rules for built tools, rendered with the package's name (C33).
    assert "(d) It never writes into its inputs" in _builder_prompts(model)[0]
    assert f"refactory ceo {NAME}/<mode> --knob" in _builder_prompts(model)[0]
    assert "## Honest built tools" in next(p for p in model.prompts if "You are the QA director." in p)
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


def test_a_failing_package_check_sends_one_fix_up_with_its_reason(tmp_path, project):
    """The structural check is the self-check: a package without its README goes back to
    the builder once, with the reason, before any review runs."""
    files = good_files(NAME)
    readme = files.pop("README.md")
    model = FakeModel([*script()[:4], render(files), render({"README.md": readme}),
                       *PASSING_REVIEWS, OVERWATCH_PASS])
    create_module.create(_config(tmp_path), client=model)

    builds = _builder_prompts(model)
    assert len(builds) == 2
    assert "README" in builds[1].split("## What went wrong last time", 1)[1].split("##", 1)[0]
    # The fix-up ran no review: one review round, after the second build.
    reviews = [i for i, prompt in enumerate(model.prompts) if "You are the health checker." in prompt]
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
    head = script()[:4]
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


# ── C33: the rules for built tools reach the builder and the reviewers ──────────────


@pytest.mark.parametrize("mode_class", [CreateMode, EditMode], ids=["create", "edit"])
def test_the_built_tool_rules_reach_the_builder_and_every_reviewer(mode_class):
    from refactory_dsh.create import BUILT_TOOL_REVIEW, BUILT_TOOL_RULES

    nodes = mode_class().build().nodes
    emit = nodes["emit"].prompt_template
    assert BUILT_TOOL_RULES in emit
    for rule in ("(a) It checks the brief's success condition itself", "(b) It tells a crash",
                 "(c) What it produces", "(d) It never writes into its inputs",
                 "adversarial_samples.json", "refactory ceo {{name}}/<mode> --knob"):
        assert rule in emit, rule
    for reviewer in build_loop.REVIEWERS:
        assert BUILT_TOOL_REVIEW in nodes[reviewer].prompt_template, reviewer


@pytest.mark.parametrize("name", ["create_fast", "edit_fast"])
def test_the_built_tool_rules_reach_the_fast_builder_and_its_qa(name):
    from refactory_dsh import fast
    from refactory_dsh.create import BUILT_TOOL_REVIEW, BUILT_TOOL_RULES

    mode_class = {"create_fast": fast.CreateFastMode, "edit_fast": fast.EditFastMode}[name]
    nodes = mode_class().build().nodes
    assert BUILT_TOOL_RULES in nodes["emit"].prompt_template
    assert BUILT_TOOL_REVIEW in nodes["focused_qa"].prompt_template
