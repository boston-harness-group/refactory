"""An op's own resumable journal (`nn.Package.journals`) through acknowledge and resume.

A package declares, in its code, an output folder one of its ops keeps as its journal and
validates itself when it is dispatched again (``team_design``'s ``team_build/``).
`recovery.kept_journals` reads that declaration from the mode's code, never from the run's
files; acknowledge (`recovery.set_aside`, on both runtimes) leaves the folder in place and
a resume does not hold it to the checkpoint's fingerprint. Every other output -- of the
same run, or of any mode that declares no journal -- is set aside and checked exactly as
before.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import graph_control, recovery
from refactory_dsh.nn import Package
from refactory_dsh.nn.package import PackageError

TEAM = "team_design/design"
DESIGN = "default_pack/design"


def _dead_pid() -> int:
    pid = os.getpid() + 99999
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return pid
    except PermissionError:
        pass
    return 2**20 + 1


def _stopped_in_the_team(root: Path, mode: str) -> dict[str, Any]:
    """A spine run stopped while ``team_build`` ran: the checkpoint (``executing``) took
    the op's folder and a gate's output before them, and both changed since."""
    refactory = root / ".refactory"
    refactory.mkdir(parents=True)
    fingerprints = {"team_build/": None, "team/approved.json": None, "emit.txt": None}
    (root / "team_build").mkdir()
    (root / "team_build" / "state.json").write_text('{"version": 1}')
    (root / "team").mkdir()
    (root / "team" / "approved.json").write_text("{}")
    checkpoint = {"status": "executing", "run_id": str(root), "graph": {"name": mode.replace("/", "-")},
                  "owner_pid": _dead_pid(), "state": {"cursor": ["team_build"]},
                  "file_fingerprints": fingerprints}
    (refactory / "spine-checkpoint.json").write_text(json.dumps(checkpoint))
    (refactory / "spine-status.json").write_text(json.dumps({"status": "executing"}))
    (refactory / "run-config.json").write_text(json.dumps({"mode": mode, "project": str(root)}))
    (refactory / "invocation.json").write_text(json.dumps({"id": "inv"}))
    return checkpoint


def test_team_design_declares_its_op_s_folder_as_its_journal_and_no_other_mode_does(tmp_path):
    """Read from the mode's code: the folder ``team_build`` writes, for ``team_design``;
    nothing for design, for a mode that cannot be found, or for a run config with no mode."""
    assert recovery.kept_journals({"mode": TEAM, "project": str(tmp_path)}) == {"team_build/"}
    assert recovery.kept_journals({"mode": DESIGN, "project": str(tmp_path)}) == frozenset()
    assert recovery.kept_journals({"mode": "no_such_pack/mode", "project": str(tmp_path)}) == frozenset()
    assert recovery.kept_journals({}) == frozenset()


@pytest.mark.parametrize("mode", [TEAM, DESIGN])
def test_acknowledge_leaves_only_a_declared_journal_in_place(tmp_path, mode):
    """``graph-control acknowledge`` on a run stopped in ``team_build``: the op's folder
    stays where it is, for team_design only; the gate's changed output is set aside either
    way, and for design (no journal) both are, exactly as before."""
    root = tmp_path / "run"
    _stopped_in_the_team(root, mode)
    result = graph_control.request(root, "acknowledge")
    moved = sorted(entry["original_path"] for entry in result["files"])
    [aside] = list((root / ".refactory" / "set-aside").iterdir())
    manifest = json.loads((aside / "manifest.json").read_text())
    if mode == TEAM:
        assert moved == ["team/approved.json"]
        assert (root / "team_build" / "state.json").read_text() == '{"version": 1}'
        assert manifest["kept_journals"] == ["team_build/"]
    else:
        assert moved == ["team/approved.json", "team_build/"]
        assert not (root / "team_build").exists()
        assert (aside / "outputs" / "team_build" / "state.json").is_file()
        assert "kept_journals" not in manifest


@pytest.mark.parametrize("mode", [TEAM, DESIGN])
def test_a_resume_does_not_hold_a_declared_journal_to_the_checkpoint_but_holds_the_rest(
        tmp_path, mode):
    """After the acknowledgement, a resume (`recovery.prepare`'s settled check) takes the
    journal as the op left it, and still refuses any other declared output that changed."""
    root = tmp_path / "run"
    saved = _stopped_in_the_team(root, mode)
    del saved["file_fingerprints"]["team/approved.json"]
    (root / "team" / "approved.json").unlink()
    command = "refactory graph-control acknowledge"
    kept = recovery.kept_journals({"mode": mode, "project": str(root)})
    if mode == TEAM:
        recovery._require_settled(root, saved, acknowledge_command=command, kept=kept)
    else:
        with pytest.raises(ValueError, match="input/output 'team_build/' changed"):
            recovery._require_settled(root, saved, acknowledge_command=command, kept=kept)
        del saved["file_fingerprints"]["team_build/"]
    (root / "emit.txt").write_text("a half-written emission")
    with pytest.raises(ValueError, match="input/output 'emit.txt' changed"):
        recovery._require_settled(root, saved, acknowledge_command=command, kept=kept)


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
