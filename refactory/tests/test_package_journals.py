"""A package's own resumable journal (`nn.Package.journals`) in core: the declaration's
validation, and acknowledge's set-aside when nothing is declared.

A package may declare, in its code, an output folder one of its ops keeps as its journal:
a relative folder outside the run's records (``.refactory``), named by the op that writes
it. With nothing declared, `recovery.set_aside` moves every changed output aside, exactly
as before journals existed.
"""
from __future__ import annotations

import hashlib

import pytest

from refactory_dsh import recovery
from refactory_dsh.nn import Package
from refactory_dsh.nn.package import PackageError


def test_set_aside_with_nothing_kept_is_what_it_was(tmp_path):
    """The default: every changed output goes, as before the journals existed."""
    root = tmp_path / "run"
    (root / "a").mkdir(parents=True)
    (root / "a" / "f").write_text("now")
    (root / "b.txt").write_text("now")
    expected = {"a/": recovery.fingerprint(root / "a"), "b.txt": hashlib.sha256(b"then").hexdigest()}
    (root / "a" / "f").write_text("changed")
    _, files = recovery.set_aside(root, fingerprints=expected, markers=[], status="executing",
                                  owner_pid=None)
    assert sorted(entry["original_path"] for entry in files) == ["a/", "b.txt"]


@pytest.mark.parametrize("folder", ["/abs/", "no_slash", "../up/", ".refactory/x/", "a/../b/", "/"])
def test_a_package_s_journal_is_a_relative_folder_outside_the_run_s_records(folder):
    with pytest.raises(PackageError, match="a journal is"):
        Package(name="pkg", journals=(("pkg.ops:op", folder),))
    with pytest.raises(PackageError, match="a journal is"):
        Package(name="pkg", journals=(("no_colon", "ok/"),))
    assert Package(name="pkg", journals=(("pkg.ops:op", "ok/"),)).journals
