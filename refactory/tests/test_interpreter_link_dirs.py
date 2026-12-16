"""interpreter_dirs includes symlink directories along the executable's link chain.

A uv-managed Python install has a version-link folder (``cpython-3.12-linux-x86_64-gnu``)
symlinked to the real folder (``cpython-3.12.16-linux-x86_64-gnu``). The venv's
``bin/python`` links through the version-link folder. If that folder is not bound,
the venv link dangles inside the sandbox.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from refactory_dsh.seal import interpreter_dirs, refused_binding

REQUIRED = (os.environ.get("REFACTORY_REQUIRE_CODE_SANDBOX") == "1"
            or os.environ.get("GITHUB_ACTIONS") == "true")


def _fake_install(tmp_path: Path) -> tuple[str, Path]:
    """Build a fake uv-style install: a real folder, a version-link symlink to it, and
    a venv whose bin/python links through the version-link folder.

    Returns ``(venv_python, link_folder)``."""
    install = tmp_path / "install"
    real = install / "cpython-3.12.16-linux-x86_64-gnu"
    real_bin = real / "bin"
    real_bin.mkdir(parents=True)

    real_exe = real_bin / "python3.12"
    real_exe.symlink_to(os.path.realpath(sys.executable))

    link = install / "cpython-3.12-linux-x86_64-gnu"
    link.symlink_to(real)

    venv = tmp_path / "home" / "py312"
    venv_bin = venv / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(link / "bin" / "python3.12")
    (venv_bin / "python3").symlink_to("python")

    pyvenv = venv / "pyvenv.cfg"
    pyvenv.write_text(f"home = {real_bin}\n")

    return str(venv_bin / "python"), link


def test_interpreter_dirs_includes_link_folder(tmp_path):
    """interpreter_dirs includes the version-link folder even when the interpreter
    reports only the resolved (real) folder in sys.base_prefix."""
    python, link_folder = _fake_install(tmp_path)
    interpreter_dirs.cache_clear()
    try:
        dirs = interpreter_dirs(python)
    finally:
        interpreter_dirs.cache_clear()

    assert str(link_folder) in dirs, (
        f"link folder {link_folder} not found in interpreter_dirs: {dirs}")
    assert str(link_folder.resolve()) in dirs, (
        f"resolved folder {link_folder.resolve()} not found in interpreter_dirs: {dirs}")


def test_symlink_dirs_on_chain_finds_link_ancestor(tmp_path):
    """_symlink_dirs_on_chain returns the symlink directory when a link target's
    ancestor is a symlink."""
    from refactory_dsh.seal import _symlink_dirs_on_chain

    python, link_folder = _fake_install(tmp_path)
    dirs = _symlink_dirs_on_chain(python)
    assert str(link_folder) in dirs


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sandbox needs Linux namespaces")
def test_sandbox_runs_through_link_folder(tmp_path):
    """The sandbox can exec through the version-link folder."""
    python, link_folder = _fake_install(tmp_path)
    interpreter_dirs.cache_clear()
    try:
        from refactory_packages.spreadsheetbench import sandbox
        sandbox._probe.cache_clear()
        ok, why = sandbox.available(python)
        if not ok:
            if REQUIRED:
                pytest.fail(f"the sandbox must run here: {why}")
            pytest.skip(f"sandbox unavailable: {why}")
        assert ok, f"sandbox not available: {why}"
    finally:
        interpreter_dirs.cache_clear()
        sandbox._probe.cache_clear()


def test_refused_binding_still_refuses_secret_through_link(tmp_path):
    """A secret reachable through a bound symlink folder is still refused."""
    real = tmp_path / "real"
    real.mkdir()
    secret = real / "secret.key"
    secret.write_text("SENSITIVE")

    link = tmp_path / "link"
    link.symlink_to(real)

    why = refused_binding([str(link)], held=[str(link / "secret.key")])
    assert why is not None, "refused_binding must catch a secret inside a symlinked folder"
    assert "secret.key" in why
