"""`refactory ceo <package>/<mode>` run from inside a project finds the packages installed
there, walking up from the working directory as git does (`paths.find_project`);
``REFACTORY_PROJECT`` wins when set, and with no project the checkout is used.

Every created package's README documents `refactory ceo <package>/<mode> --knob ...`
(`create.README_OUTLINE`), and before this a person who ran it from the project folder got
``PackageError: cannot import package`` unless they also set ``REFACTORY_PROJECT``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from refactory_dsh import cli, create, create_ops, interactive, paths, registry

PACKAGE = "proj_counting"


def _project(tmp_path: Path) -> Path:
    """A project with one package installed in it: counting_pack under another name."""
    project = tmp_path / "project"
    package = project / ".factory" / "packages" / PACKAGE
    shutil.copytree(registry.packages_root() / "counting_pack", package,
                    ignore=shutil.ignore_patterns("__pycache__"))
    for path in package.glob("*.py"):
        path.write_text(path.read_text().replace("counting_pack", PACKAGE))
    (project / "src" / "deep").mkdir(parents=True)
    return project


def test_the_project_is_found_from_any_folder_inside_it(tmp_path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    monkeypatch.chdir(project / "src" / "deep")
    assert paths.find_project() == project.resolve()
    assert paths.project_root() == project.resolve()
    assert registry.resolve(paths.project_root(), f"{PACKAGE}/fixed_step")[0].name == PACKAGE


def test_refactory_project_wins_over_the_folder(tmp_path, monkeypatch):
    project = _project(tmp_path)
    other = tmp_path / "other"
    (other / ".factory" / "packages").mkdir(parents=True)
    monkeypatch.chdir(project / "src")
    monkeypatch.setenv("REFACTORY_PROJECT", str(other))
    assert paths.project_root() == other


def test_with_no_project_the_checkout_is_used(tmp_path, monkeypatch):
    bare = tmp_path / "nowhere" / "inside"
    bare.mkdir(parents=True)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    monkeypatch.chdir(bare)
    if paths.find_project() is not None:  # pragma: no cover - a machine with ~/.factory/packages
        pytest.skip(f"a folder above the temporary directory is a project: {paths.find_project()}")
    assert paths.project_root() == paths.REPO_ROOT
    # A `.factory` without packages is not a project.
    (tmp_path / "nowhere" / ".factory").mkdir()
    assert paths.find_project() is None


def _offline_run(monkeypatch) -> dict:
    """`interactive.run` with DSH itself stood in for: what the graph command would get."""
    seen: dict = {}

    class Done:
        returncode = 0

    def graph_command(argv, **kwargs):
        seen.update(argv=argv, env=kwargs.get("env") or {})
        return Done()

    monkeypatch.setattr(interactive, "require_build", lambda **_kwargs: None)
    monkeypatch.setattr("refactory_dsh.dsh_profile.require", lambda **_kwargs: None)
    monkeypatch.setattr("refactory_dsh.workers.run_graph_command", graph_command)
    monkeypatch.setattr(interactive, "run_owned", graph_command)
    return seen


def test_the_readme_command_runs_from_a_folder_inside_the_project(tmp_path, monkeypatch, capsys):
    """The command a package's README documents, typed in a subfolder of the project:
    the mode is resolved there, the run's `REFACTORY_PROJECT` is the project and its run
    folder is the project's, where the ending says its results land."""
    project = _project(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(project / "src" / "deep")
    seen = _offline_run(monkeypatch)
    code = cli.main(["ceo", f"{PACKAGE}/fixed_step", "--knob", "target=4", "--headless"])
    assert code == 0, capsys.readouterr().err
    assert seen["env"]["REFACTORY_PROJECT"] == str(project.resolve())
    knobs = json.loads(seen["argv"][seen["argv"].index("--knobs") + 1])
    assert knobs["target"] == 4
    run = project.resolve() / ".factory" / "interactive" / f"{PACKAGE}-fixed_step"
    assert seen["argv"][seen["argv"].index("--workdir") + 1] == str(run)
    assert json.loads((run / ".refactory" / "run-config.json").read_text())["project"] == \
        str(project.resolve())


def test_refactory_project_still_names_the_project_for_a_run(tmp_path, monkeypatch, capsys):
    project = _project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(elsewhere)
    seen = _offline_run(monkeypatch)
    code = cli.main(["ceo", f"{PACKAGE}/fixed_step", "--headless",
                     "--workdir", str(tmp_path / "run")])
    assert code == 0, capsys.readouterr().err
    assert seen["env"]["REFACTORY_PROJECT"] == str(project)


def test_the_readme_outline_states_how_to_run_it_and_where_results_land():
    """The builder's README outline (`create.README_OUTLINE`, in create's and edit's
    builder prompts and their fast variants'): run from the project folder, the run folder
    its results land in, and a run command the CLI parses."""
    from refactory_dsh.fast import CreateFastMode

    outline = create.README_OUTLINE
    assert "From the project folder, or any folder inside it" in outline
    assert "`.factory/interactive/{{name}}-<mode>/`" in outline
    for prompt in (create.CREATE_EMIT_PROMPT,
                   CreateFastMode().graph().nodes["emit"].prompt_template):
        assert outline in prompt
    assert "where a run's results land" in create.BUILT_TOOL_REVIEW


def test_a_readme_written_to_the_outline_passes_the_package_check(tmp_path):
    """The outline, filled in, is a README the package check admits, and its command is
    one the CLI runs: the README's sections and its run command (`create_ops`)."""
    import re

    filled = re.search(r"```markdown\n(.*?)```", create.README_OUTLINE, flags=re.DOTALL)[1]
    filled = (filled.replace("{{name}}", PACKAGE).replace("<mode>", "fixed_step")
              .replace("<name>=<value>", "target=4")
              .replace("<what the mode does, in a paragraph>", "Counts to a target.")
              .replace("<each knob it needs, and what it means>", "`target`: where to stop.")
              .replace("<the files it writes there, and what each holds>", "`state.json`, the count.")
              .replace("<what it does not do>", "It only counts."))
    root = tmp_path / PACKAGE
    root.mkdir()
    (root / "README.md").write_text(filled)
    assert create_ops.readme_problems(root) == []
    modes = {f"{PACKAGE}/fixed_step": ["target", "step"]}
    assert create_ops.readme_command_problems(root, PACKAGE, modes, required=True) == []
