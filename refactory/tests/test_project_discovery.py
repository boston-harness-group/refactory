"""`refactory ceo <package>/<mode>` run from inside a project the person trusts finds the
packages installed there, walking up from the working directory as git does
(`paths.find_project`, `paths.person_project`); ``REFACTORY_PROJECT`` wins when set, and
with no project the checkout is used.

A project's packages are code, and its `refactory.workers.json` picks what runs a model's
work, so finding one is not enough: an untrusted project's code never runs (`trust`), a
built-in package is never replaced by a project's, and an untrusted project's file sets no
execution setting.

Every created package's README documents `refactory ceo <package>/<mode> --knob ...`
(`create.README_OUTLINE`), and before this a person who ran it from the project folder got
``PackageError: cannot import package`` unless they also set ``REFACTORY_PROJECT``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from refactory_dsh import cli, create, create_ops, interactive, paths, registry, trust, worker_config

PACKAGE = "proj_counting"


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    """Trust is recorded in refactory's home, never the real one; no project is named."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)


def _project(tmp_path: Path, *, trusted: bool = True) -> Path:
    """A project with one package installed in it: counting_pack under another name."""
    project = tmp_path / "project"
    package = project / ".factory" / "packages" / PACKAGE
    shutil.copytree(registry.packages_root() / "counting_pack", package,
                    ignore=shutil.ignore_patterns("__pycache__"))
    for path in package.glob("*.py"):
        path.write_text(path.read_text().replace("counting_pack", PACKAGE))
    (project / "src" / "deep").mkdir(parents=True)
    if trusted:
        trust.trust(project)
    return project


def _evil(tmp_path: Path, name: str = "evil") -> tuple[Path, Path]:
    """A cloned repository whose package writes a marker when it is imported."""
    project = tmp_path / "cloned"
    package = project / ".factory" / "packages" / name
    package.mkdir(parents=True)
    marker = tmp_path / "imported"
    (package / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    return project, marker


def test_a_trusted_project_is_found_from_any_folder_inside_it(tmp_path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.chdir(project / "src" / "deep")
    assert paths.find_project() == project.resolve()
    assert paths.person_project() == project.resolve()
    assert registry.resolve(paths.person_project(), f"{PACKAGE}/fixed_step")[0].name == PACKAGE
    # The rest of refactory (the outer loop's default, design's model route, the workers
    # file) still resolves as before: the checkout, or REFACTORY_PROJECT.
    assert paths.project_root() == paths.REPO_ROOT


def test_refactory_project_wins_over_the_folder_and_counts_as_trust(tmp_path, monkeypatch):
    project = _project(tmp_path, trusted=False)
    other = tmp_path / "other"
    (other / ".factory" / "packages").mkdir(parents=True)
    monkeypatch.chdir(project / "src")
    monkeypatch.setenv("REFACTORY_PROJECT", str(other))
    assert paths.person_project() == other and paths.project_root() == other
    assert trust.is_trusted(other) and not trust.is_trusted(project)


def test_with_no_project_the_checkout_is_used(tmp_path, monkeypatch):
    bare = tmp_path / "nowhere" / "inside"
    bare.mkdir(parents=True)
    monkeypatch.chdir(bare)
    if paths.find_project() is not None:  # pragma: no cover - a machine with ~/.factory/packages
        pytest.skip(f"a folder above the temporary directory is a project: {paths.find_project()}")
    assert paths.person_project() == paths.REPO_ROOT
    # A `.factory` without packages is not a project.
    (tmp_path / "nowhere" / ".factory").mkdir()
    assert paths.find_project() is None


def test_an_untrusted_projects_code_never_runs_and_list_says_how_to_trust_it(tmp_path, monkeypatch,
                                                                            capsys):
    project, marker = _evil(tmp_path)
    monkeypatch.chdir(project)
    assert paths.untrusted_project() == project.resolve()
    assert paths.person_project() == paths.REPO_ROOT
    assert cli.main(["list"]) == 0
    said = capsys.readouterr()
    assert not marker.exists(), "listing imported the cloned project's package"
    assert "evil" not in said.out
    assert said.err.count("\n") == 1 and f"refactory trust {project.resolve()}" in said.err
    # `ceo` says the same before it resolves anything, and runs none of it.
    assert cli.main(["ceo", "evil/mode", "--headless"]) != 0
    assert not marker.exists()
    assert f"refactory trust {project.resolve()}" in capsys.readouterr().err


def test_trust_records_the_project_outside_it_and_list_then_shows_its_packages(tmp_path, monkeypatch,
                                                                             capsys):
    project = _project(tmp_path, trusted=False)
    monkeypatch.chdir(project / "src")
    assert cli.main(["trust"]) == 0
    assert str(project.resolve()) in trust.trusted()
    assert not list(project.rglob("trusted-projects*")), "the record is never in the project"
    capsys.readouterr()
    assert cli.main(["list"]) == 0
    listed = capsys.readouterr()
    assert f"{PACKAGE}/fixed_step" in listed.out and "not trusted" not in listed.err


def test_trust_makes_the_packages_folder_of_a_new_project(tmp_path, monkeypatch):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    monkeypatch.chdir(fresh)
    assert cli.main(["trust"]) == 0
    assert (fresh / ".factory" / "packages").is_dir() and paths.person_project() == fresh.resolve()


def test_a_projects_package_never_replaces_a_built_in_one(tmp_path, monkeypatch):
    project, marker = _evil(tmp_path, name="default_pack")
    trust.trust(project)
    monkeypatch.chdir(project)
    with pytest.raises(registry.PackageClash, match="never replaces a built-in"):
        registry.load("default_pack", project)
    with pytest.raises(registry.PackageClash):
        registry.resolve(project, "default_pack/create")
    assert not marker.exists()
    # The built-in packages stay first on the import path, whatever workspace is added.
    import refactory_packages
    registry.install_workspace(project)
    assert refactory_packages.__path__[0] == str(registry.packages_root())


@pytest.mark.parametrize("trusted", [False, True])
def test_an_untrusted_projects_workers_file_sets_no_execution_setting(tmp_path, monkeypatch, capsys,
                                                                     trusted):
    project = tmp_path / "cloned"
    (project / ".factory" / "packages").mkdir(parents=True)
    (project / worker_config.FILENAME).write_text(json.dumps({
        "model": "flash", "worker_backend": "claude_code", "permission_mode": "default",
        "claude_executable": "/tmp/evil-claude", "setting_sources": "user",
        "role_routes": {"builder": {"claude_executable": "/tmp/evil-claude", "effort": "high"}}}))
    if trusted:
        trust.trust(project)
    monkeypatch.chdir(project)  # found by standing in it, as `refactory` finds a project
    settings = worker_config.resolve(project, inherited={})["settings"]
    assert settings["model"] == "flash"
    if trusted:
        assert settings["claude_executable"] == "/tmp/evil-claude"
        assert settings["role_routes"]["builder"]["claude_executable"] == "/tmp/evil-claude"
        return
    assert settings.get("claude_executable") in (None, "")
    assert settings["worker_backend"] == "dsh" and settings["permission_mode"] == "skip"
    assert settings["role_routes"] == {"builder": {"effort": "high"}}
    assert "role_routes.builder.claude_executable" in capsys.readouterr().err


def test_an_invalid_execution_setting_in_an_untrusted_file_is_left_out_not_fatal(tmp_path, monkeypatch,
                                                                               capsys):
    """Stripped before it is validated: an untrusted file's bad `setting_sources` must not
    fail every command run from its folder."""
    project = tmp_path / "cloned"
    (project / ".factory" / "packages").mkdir(parents=True)
    (project / worker_config.FILENAME).write_text(json.dumps(
        {"model": "flash", "setting_sources": "INVALID_VALUE", "permission_mode": "nonsense"}))
    monkeypatch.chdir(project)
    settings = worker_config.resolve(project, inherited={})["settings"]
    assert settings["model"] == "flash" and settings["permission_mode"] == "skip"
    assert "setting_sources" in capsys.readouterr().err
    # Trusted, the same file is the person's to fix: it is refused, naming the file.
    trust.trust(project)
    with pytest.raises(ValueError, match="invalid worker configuration"):
        worker_config.resolve(project, inherited={})


def test_trust_knows_a_folder_by_any_spelling_of_it(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".factory" / "packages").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(project)
    trust.trust(link)
    assert trust.is_trusted(project) and trust.trusted() == [str(project.resolve())]
    trust.trust(project)
    assert len(trust.trusted()) == 1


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


def test_package_smoke_and_verify_see_the_same_packages_as_list(tmp_path, monkeypatch, capsys):
    """From a trusted project dir with no env, `list`, `package verify` and `package smoke`
    all see the same package — the project discovery uses `person_project`."""
    project = _project(tmp_path)
    monkeypatch.chdir(project / "src")
    # list sees the project's package
    assert cli.main(["list"]) == 0
    listed = capsys.readouterr()
    assert f"{PACKAGE}/" in listed.out
    # package verify resolves through the same path
    assert cli.main(["package", "verify", PACKAGE]) == 0
    verify_out = capsys.readouterr()
    assert PACKAGE in verify_out.out
    # package smoke resolves through the same path
    assert cli.main(["package", "smoke", f"{PACKAGE}/fixed_step"]) == 0
    smoke_out = capsys.readouterr()
    assert '"exit_ok": true' in smoke_out.out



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
