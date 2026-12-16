"""interpreter_dirs includes symlink directories along the executable's link chain.

A uv-managed Python install has a version-link folder (``cpython-3.12-linux-x86_64-gnu``)
symlinked to the real folder (``cpython-3.12.16-linux-x86_64-gnu``). The venv's
``bin/python`` links through the version-link folder. If that folder is not bound,
the venv link dangles inside the sandbox.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from refactory_dsh.seal import interpreter_dirs

REQUIRED = (os.environ.get("REFACTORY_REQUIRE_CODE_SANDBOX") == "1"
            or os.environ.get("CI"))


def _fake_install(tmp_path: Path) -> tuple[str, Path]:
    """Build a fake uv-style install: a real folder, a version-link symlink to it, and
    a venv whose bin/python links through the version-link folder.

    Returns ``(venv_python, link_folder)``."""
    install = tmp_path / "install"
    real = install / "cpython-3.12.16-linux-x86_64-gnu"
    real_bin = real / "bin"
    real_bin.mkdir(parents=True)

    real_exe = real_bin / "python3.12"
    shutil.copy2(os.path.realpath(sys.executable), real_exe)

    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    plat = getattr(sys, "platlibdir", "lib")
    base = os.path.realpath(getattr(sys, "base_prefix", sys.prefix))
    real_lib = real / plat
    real_lib.mkdir(exist_ok=True)
    (real_lib / f"python{ver}").symlink_to(os.path.join(base, plat, f"python{ver}"))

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


def test_interpreter_dirs_includes_symlinked_ancestor(tmp_path):
    """interpreter_dirs binds the right name when the venv link passes through a
    symlinked ancestor with no version link (e.g. a home-dir symlink)."""
    real_root = tmp_path / "real_root"
    real = real_root / "pyinst" / "cpython-3.12.16-linux-x86_64-gnu"
    real_bin = real / "bin"
    real_bin.mkdir(parents=True)

    real_exe = real_bin / "python3.12"
    shutil.copy2(os.path.realpath(sys.executable), real_exe)

    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    plat = getattr(sys, "platlibdir", "lib")
    base = os.path.realpath(getattr(sys, "base_prefix", sys.prefix))
    real_lib = real / plat
    real_lib.mkdir(exist_ok=True)
    (real_lib / f"python{ver}").symlink_to(os.path.join(base, plat, f"python{ver}"))

    lnk = tmp_path / "lnk"
    lnk.symlink_to(real_root)

    venv = tmp_path / "myvenv"
    venv_bin = venv / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(
        lnk / "pyinst" / "cpython-3.12.16-linux-x86_64-gnu" / "bin" / "python3.12")

    interpreter_dirs.cache_clear()
    try:
        dirs = interpreter_dirs(str(venv_bin / "python"))
    finally:
        interpreter_dirs.cache_clear()

    linked_name = str(lnk / "pyinst" / "cpython-3.12.16-linux-x86_64-gnu")
    assert linked_name in dirs, (
        f"the name the venv link uses, {linked_name}, is not bound: {dirs}")
    resolved = {os.path.realpath(d) for d in dirs}
    assert str(lnk) not in dirs and str(real_root.resolve()) not in resolved, (
        f"broad ancestor {real_root.resolve()} should NOT be bound: {dirs}")


def test_interpreter_dirs_excludes_broad_ancestor(tmp_path):
    """A symlinked ancestor ABOVE the install is NOT returned (no over-bind)."""
    real_root = tmp_path / "real_root"
    install = real_root / "install"
    real = install / "cpython-3.12.16-linux-x86_64-gnu"
    real_bin = real / "bin"
    real_bin.mkdir(parents=True)

    real_exe = real_bin / "python3.12"
    shutil.copy2(os.path.realpath(sys.executable), real_exe)

    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    plat = getattr(sys, "platlibdir", "lib")
    base = os.path.realpath(getattr(sys, "base_prefix", sys.prefix))
    real_lib = real / plat
    real_lib.mkdir(exist_ok=True)
    (real_lib / f"python{ver}").symlink_to(os.path.join(base, plat, f"python{ver}"))

    link = install / "cpython-3.12-linux-x86_64-gnu"
    link.symlink_to(real)

    fake_home = tmp_path / "fake_home"
    fake_home.symlink_to(real_root)

    venv = tmp_path / "myvenv"
    venv_bin = venv / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(
        fake_home / "install" / "cpython-3.12-linux-x86_64-gnu" / "bin" / "python3.12")

    interpreter_dirs.cache_clear()
    try:
        dirs = interpreter_dirs(str(venv_bin / "python"))
    finally:
        interpreter_dirs.cache_clear()

    resolved = {os.path.realpath(d) for d in dirs}
    assert str(link.resolve()) in resolved
    assert str(fake_home.resolve()) not in resolved, (
        f"broad ancestor {fake_home.resolve()} must not be bound: {dirs}")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sandbox needs Linux namespaces")
def test_sandbox_runs_through_link_folder(tmp_path):
    """The sandbox can exec through the version-link folder."""
    base_prefix = os.path.realpath(getattr(sys, "base_prefix", sys.prefix))
    real_python = os.path.realpath(sys.executable)

    install = tmp_path / "install"
    install.mkdir()
    real = install / "cpython-3.12.16-linux-x86_64-gnu"
    real.symlink_to(base_prefix)

    link = install / "cpython-3.12-linux-x86_64-gnu"
    link.symlink_to(real)

    venv = tmp_path / "home" / "py312"
    venv_bin = venv / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(link / "bin" / os.path.basename(real_python))
    (venv_bin / "python3").symlink_to("python")

    pyvenv = venv / "pyvenv.cfg"
    pyvenv.write_text(f"home = {os.path.dirname(real_python)}\n")

    python = str(venv_bin / "python")
    interpreter_dirs.cache_clear()
    try:
        from refactory_packages.spreadsheetbench import sandbox
        sandbox._probe.cache_clear()
        ok, why = sandbox.available(python)
        if not ok:
            if REQUIRED:
                pytest.fail(f"the sandbox must run here: {why}")
            pytest.skip(f"sandbox unavailable: {why}")
    finally:
        interpreter_dirs.cache_clear()
        sandbox._probe.cache_clear()
