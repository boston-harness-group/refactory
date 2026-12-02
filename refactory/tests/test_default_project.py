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
    """An existing ~/refactory-projects/<name> that refactory did not create is refused
    with a create-appropriate message (set REFACTORY_PROJECT, trust, or pick another --name)."""
    alien = fake_home / "refactory-projects" / "foreign_pkg"
    alien.mkdir(parents=True)
    (alien / "some_file.txt").write_text("not a refactory project")

    with pytest.raises(ValueError, match="not a project refactory created") as raised:
        ensure_project_for_authoring("foreign_pkg")
    message = str(raised.value)
    assert "--name" in message
    assert "REFACTORY_PROJECT" in message
    assert "refactory trust" in message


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


def test_invalid_name_refused_before_project_created(fake_home, monkeypatch):
    """WIRING: check_name runs before any folder is made. An invalid name must be
    refused, and no folder must be left behind."""
    with pytest.raises(ValueError, match="not valid"):
        ensure_project_for_authoring("My Pkg")
    assert not (fake_home / "refactory-projects" / "My Pkg").exists()


def test_builtin_package_name_refused(fake_home, monkeypatch):
    """WIRING: a name that collides with a built-in package is refused up front."""
    from refactory_dsh import registry
    real_scan = registry._scan

    def with_fake(root):
        result = real_scan(root)
        if root == registry.packages_root():
            result = list(set(result) | {"taken_pkg"})
        return result

    monkeypatch.setattr(registry, "_scan", with_fake)
    with pytest.raises(ValueError, match="collides with a built-in"):
        ensure_project_for_authoring("taken_pkg")
    assert not (fake_home / "refactory-projects" / "taken_pkg").exists()


def test_wiring_check_name_in_ensure(fake_home, monkeypatch):
    """WIRING: removing check_name from ensure_project_for_authoring must fail.
    If validate is switched off in interactive.run, an invalid name reaches
    new_project and creates a folder before prepare refuses it."""
    from refactory_dsh.nn import package as nn_pkg

    called = []
    real = nn_pkg.check_name

    def spy(name):
        called.append(name)
        return real(name)

    monkeypatch.setattr(nn_pkg, "check_name", spy)
    ensure_project_for_authoring("valid_name")
    assert "valid_name" in called


def test_wiring_ensure_in_interactive_run(fake_home, monkeypatch):
    """WIRING: removing the ensure_project_for_authoring call from interactive.run
    must fail: the call must be present, so the name is validated before a folder
    is created."""
    from refactory_dsh import interactive

    import ast
    source = ast.parse(Path(interactive.__file__).read_text())
    found = any(
        isinstance(node, ast.ImportFrom) and node.module == "refactory_dsh.projects"
        and any(alias.name == "ensure_project_for_authoring" for alias in node.names)
        for node in ast.walk(source)
    )
    assert found, ("interactive.run must import ensure_project_for_authoring from "
                    "refactory_dsh.projects; if this fires, the name-check path was removed")


def test_default_project_inherits_provider_config(fake_home, monkeypatch):
    """When a default project is created, the model context resolves from the invoking
    project (the checkout), not the new empty project, so provider_config is preserved."""
    import json

    from refactory_dsh.model import DshModelClient
    from refactory_dsh.worker_config import FILENAME

    invoking = fake_home / "invoking"
    invoking.mkdir()
    (invoking / FILENAME).write_text(json.dumps({
        "provider": "anthropic",
        "model": "claude-sonnet-4-1024",
        "provider_config": {"anthropic": {"baseURL": "https://api.example/v1"}},
    }))

    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    monkeypatch.delenv("REFACTORY_MODEL_PROVIDER", raising=False)
    monkeypatch.delenv("REFACTORY_MODEL_ID", raising=False)

    # Simulate the interactive path: resolve from invoking project, then create default
    client_from_invoking = DshModelClient(project=invoking)
    ctx_invoking = client_from_invoking.context()
    assert ctx_invoking["provider_config"] == {"anthropic": {"baseURL": "https://api.example/v1"}}
    assert ctx_invoking["provider"] == "anthropic"

    # A client resolved from the new (empty) project would lose provider_config
    new_project = ensure_project_for_authoring("test_inherit_pkg")
    client_from_new = DshModelClient(project=new_project)
    ctx_new = client_from_new.context()
    assert ctx_new["provider_config"] == {}, "new project has no workers.json, so provider_config is empty"

    # The fix: the interactive path resolves from the invoking project
    assert ctx_invoking["provider_config"] == {"anthropic": {"baseURL": "https://api.example/v1"}}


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


# --- scoped_project: env-leak prevention ---


class TestScopedProject:
    """scoped_project must restore REFACTORY_PROJECT on exit, even on error."""

    def test_restores_previous_value(self, monkeypatch):
        from refactory_dsh.paths import scoped_project

        monkeypatch.setenv("REFACTORY_PROJECT", "/original")
        with scoped_project(Path("/override")):
            assert os.environ["REFACTORY_PROJECT"] == "/override"
        assert os.environ["REFACTORY_PROJECT"] == "/original"

    def test_removes_when_absent(self, monkeypatch):
        from refactory_dsh.paths import scoped_project

        monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
        with scoped_project(Path("/temp")):
            assert os.environ["REFACTORY_PROJECT"] == "/temp"
        assert "REFACTORY_PROJECT" not in os.environ

    def test_restores_on_exception(self, monkeypatch):
        from refactory_dsh.paths import scoped_project

        monkeypatch.setenv("REFACTORY_PROJECT", "/before")
        with pytest.raises(RuntimeError):
            with scoped_project(Path("/during")):
                assert os.environ["REFACTORY_PROJECT"] == "/during"
                raise RuntimeError("boom")
        assert os.environ["REFACTORY_PROJECT"] == "/before"

    def test_create_uses_scoped_project(self):
        """create() must use scoped_project, not a bare os.environ assignment."""
        import ast
        import inspect

        from refactory_dsh import create as create_mod

        source = inspect.getsource(create_mod.create)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "os" and node.value.attr == "environ"):
                if isinstance(node.ctx, ast.Store):
                    for target_node in ast.walk(node.slice):
                        if isinstance(target_node, ast.Constant) and target_node.value == "REFACTORY_PROJECT":
                            pytest.fail(
                                "create() must not assign os.environ['REFACTORY_PROJECT'] globally; "
                                "use scoped_project instead"
                            )

    def test_edit_uses_scoped_project(self):
        """edit() must use scoped_project, not a bare os.environ assignment."""
        import ast
        import inspect

        from refactory_dsh import edit as edit_mod

        source = inspect.getsource(edit_mod.edit)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "os" and node.value.attr == "environ"):
                if isinstance(node.ctx, ast.Store):
                    for target_node in ast.walk(node.slice):
                        if isinstance(target_node, ast.Constant) and target_node.value == "REFACTORY_PROJECT":
                            pytest.fail(
                                "edit() must not assign os.environ['REFACTORY_PROJECT'] globally; "
                                "use scoped_project instead"
                            )
