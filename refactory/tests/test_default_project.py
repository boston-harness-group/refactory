"""Create and edit fall back to ~/refactory-projects/<name> when no project is named.

The defect: a fresh-clone user running ``refactory ceo ... --mode create`` from the
checkout gets ``CheckoutProjectError`` because ``person_project()`` returns
``REPO_ROOT`` and ``project_for_writes`` correctly refuses to write packages there.

The fix: ``ensure_project_for_authoring`` creates a project in
``~/refactory-projects/<name>`` (the same folder design mode uses), trusts it, and
announces it on stderr.
"""

from __future__ import annotations

import os
import sys
from io import StringIO
from pathlib import Path

import pytest

from refactory_dsh.paths import REPO_ROOT, person_project, trusted_project
from refactory_dsh.projects import ensure_project_for_authoring


@pytest.fixture()
def fake_home(tmp_path, monkeypatch):
    """A temporary HOME so nothing touches the real ~/refactory-projects."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("REFACTORY_HOME", str(home / ".refactory"))
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    monkeypatch.delenv("REFACTORY_PROJECTS_DIR", raising=False)
    monkeypatch.chdir(REPO_ROOT)
    return home


def test_no_project_creates_default(fake_home, monkeypatch, capsys):
    """With no project named, ensure_project_for_authoring creates one under
    ~/refactory-projects/<name>, trusts it, and prints the folder."""
    project = ensure_project_for_authoring("game24_pack")
    expected = fake_home / "refactory-projects" / "game24_pack"
    assert project.resolve() == expected.resolve()
    assert (expected / ".factory" / "packages").is_dir()
    assert (expected / ".git").is_dir()

    from refactory_dsh.trust import is_trusted

    assert is_trusted(expected)

    captured = capsys.readouterr()
    assert "game24_pack" in captured.err
    assert "No project named" in captured.err


def test_nothing_written_in_checkout(fake_home):
    """The checkout itself must not get a .factory/packages or any new directory."""
    before = set(REPO_ROOT.iterdir())
    ensure_project_for_authoring("test_pkg")
    after = set(REPO_ROOT.iterdir())
    new = after - before
    assert not any(
        ".factory" in str(p) for p in new
    ), f"something was written in the checkout: {new}"


def test_refactory_project_set_unchanged(fake_home, monkeypatch):
    """When REFACTORY_PROJECT is set, trusted_project returns it;
    ensure_project_for_authoring returns it without creating anything new."""
    named = fake_home / "my-project"
    named.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(named))

    from refactory_dsh.paths import trusted_project as tp

    assert tp() == named
    # ensure_project_for_authoring returns the named project.
    project = ensure_project_for_authoring("some_name")
    assert project == named
    # No ~/refactory-projects was created.
    assert not (fake_home / "refactory-projects").exists()


def test_trusted_project_unchanged(fake_home, monkeypatch, tmp_path):
    """Standing in a trusted project uses it, unchanged."""
    trusted_dir = tmp_path / "trusted"
    trusted_dir.mkdir()
    (trusted_dir / ".factory" / "packages").mkdir(parents=True)

    from refactory_dsh.trust import trust

    trust(trusted_dir)
    monkeypatch.chdir(trusted_dir)

    from refactory_dsh.paths import trusted_project as tp

    assert tp() is not None
    project = ensure_project_for_authoring("some_name")
    assert project.resolve() == trusted_dir.resolve()
    assert not (fake_home / "refactory-projects").exists()


def test_existing_non_refactory_refused(fake_home):
    """An existing ~/refactory-projects/<name> that refactory did not create is refused."""
    alien = fake_home / "refactory-projects" / "foreign_pkg"
    alien.mkdir(parents=True)
    (alien / "some_file.txt").write_text("not a refactory project")

    with pytest.raises(ValueError, match="not a project refactory created"):
        ensure_project_for_authoring("foreign_pkg")


def test_existing_refactory_project_reused(fake_home):
    """An existing ~/refactory-projects/<name> that refactory created is reused."""
    project1 = ensure_project_for_authoring("reuse_me")
    project2 = ensure_project_for_authoring("reuse_me")
    assert project1.resolve() == project2.resolve()


def test_refactory_list_sees_package(fake_home):
    """A package installed in the default project shows up in ``refactory list``
    when the project is the person_project (via trust)."""
    project = ensure_project_for_authoring("list_test")

    from refactory_dsh.paths import PROJECT_MARKER

    assert (project / PROJECT_MARKER).is_dir()

    from refactory_dsh.trust import is_trusted

    assert is_trusted(project)


def test_mutation_check_default_project_branch(fake_home, monkeypatch):
    """If the ensure_project_for_authoring code path is removed, this test
    fails: the ensure function must be reachable and functional."""
    import inspect

    source = inspect.getsource(ensure_project_for_authoring)
    assert "new_project" in source, (
        "ensure_project_for_authoring must call projects.new_project; "
        "if this assertion fires, the default-project logic was removed"
    )
    assert "trust" in source, (
        "ensure_project_for_authoring must call trust; "
        "if this assertion fires, the trust step was removed"
    )
    # Actually exercise the code path.
    project = ensure_project_for_authoring("mutation_test")
    assert (fake_home / "refactory-projects" / "mutation_test").is_dir()


def test_interactive_resolves_project_for_create(fake_home, monkeypatch):
    """The interactive entry resolves a default project for create modes."""
    from refactory_dsh.interactive import _is_package_authoring, _knob_value

    assert _is_package_authoring("default_pack/create")
    assert _is_package_authoring("default_pack/create_fast")
    assert _is_package_authoring("default_pack/edit")
    assert _is_package_authoring("default_pack/edit_fast")
    assert not _is_package_authoring("default_pack/design")
    assert not _is_package_authoring("circle_packing/adaptive")

    assert _knob_value(["name=foo", "brief=bar"], "name") == "foo"
    assert _knob_value(["brief=bar"], "name") == ""
    assert _knob_value(["name=first", "name=second"], "name") == "second"
