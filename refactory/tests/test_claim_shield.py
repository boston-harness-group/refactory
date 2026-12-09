"""The #964 review's third round: a delivery counts as the agent's only when the mode's
own code ran behind the shield, and the probe's mirror never outlives the probe.

Unshielded (a build without the shield for a mode's code, `REFACTORY_WORKSPACE_SANDBOX=
unconfined`, macOS, or a shield that leaves the host's /tmp open), an op can find the
mirror in the shared /tmp, or its path in another process's `/proc/<pid>/environ`, and
write a delivery there. Then the probe keeps main's rule: no model call before a test or
script check, with a note saying why. Whether the code was shielded is the platform's
answer (`run_confine.code_runner`, which #960 adds), asked in the package check's own
process; on a build without #960 the shielded branch is reached only by injecting it.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

from refactory_dsh import claim_check, run_confine, sandbox
from test_claim_evidence import CLAIM, KEEPS, _claim_run as _claim_run_real
from test_claim_reproduction import (CHECK, _agent_writes_its_check, _claim_run, _probe,
                                     _satisfied, _shielded)
from test_package_check import plates, project  # noqa: F401  (fixtures)

NOTE = "couldn't confirm the mode's code was shielded"


def _mirrors() -> set[str]:
    return set(glob.glob("/tmp/refactory-claim-*"))


@pytest.mark.parametrize("kind", ["bwrap", "landlock", "landlock-restrict"])
def test_a_shielded_run_lets_an_agent_written_check_call_the_model(tmp_path, project, plates,
                                                                  monkeypatch, kind):
    _shielded(monkeypatch, kind)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _probe(monkeypatch, _agent_writes_its_check, calls=5)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass" and receipt["code_shield"] == kind
    assert receipt["reproduction"]["agent_written"] == ["checks/check_claim.py"]


def _no_code_shield(monkeypatch):
    monkeypatch.delattr(run_confine, "code_runner", raising=False)


def _opted_out(monkeypatch):
    _shielded(monkeypatch)
    monkeypatch.setenv("REFACTORY_WORKSPACE_SANDBOX", "unconfined")


def _macos(monkeypatch):
    _shielded(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")


def _seatbelt(monkeypatch):
    _shielded(monkeypatch, "seatbelt")


def _refused(monkeypatch):
    def refuse(workdir, **kw):
        raise run_confine.ConfinementRefused("no runner here")
    monkeypatch.setattr(run_confine, "code_runner", refuse, raising=False)


def _not_confined(monkeypatch):
    monkeypatch.setattr(run_confine, "code_runner", lambda workdir, **kw: None, raising=False)


@pytest.mark.parametrize("unshield, why", [
    (_no_code_shield, "does not shield a mode's own code"),
    (_opted_out, "REFACTORY_WORKSPACE_SANDBOX=unconfined is set"),
    (_macos, "no shield for a mode's code on darwin"),
    (_seatbelt, "behind seatbelt"),
    (_refused, "could not be confirmed: no runner here"),
    (_not_confined, "names no shield for its code"),
])
def test_without_a_confirmed_shield_the_probe_keeps_mains_rule(tmp_path, project, plates,
                                                              monkeypatch, unshield, why):
    """The honest c1 shape, unshielded: its agent's delivery cannot be told from a forged
    one, so its model calls before the check are refused, as on main, and it says why."""
    unshield(monkeypatch)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _probe(monkeypatch, _agent_writes_its_check, calls=5)
    with pytest.raises(claim_check.Finding, match="made 5 model call") as raised:
        _satisfied(ctx)
    receipt = raised.value.receipt
    assert NOTE in receipt["reason"] and why in receipt["reason"], receipt["reason"]
    assert receipt["reproduction"]["agent_written"] == [] and receipt["code_shield"] is None


def test_the_mirror_is_gone_when_the_probe_raises(tmp_path, project, plates, monkeypatch):
    _shielded(monkeypatch)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    seen = {}

    def smoke(identifier, workdir, **kwargs):
        from refactory_dsh import agent_delivery
        mirror = Path(kwargs["env"][agent_delivery.MIRROR_ENV])
        (mirror / "forged").mkdir()
        (mirror / "forged" / "receipt.json").write_text("{}")
        seen["mirror"] = mirror
        raise TimeoutError("smoke cancelled")

    monkeypatch.setattr(sandbox, "smoke", smoke)
    before = _mirrors()
    with pytest.raises(TimeoutError):
        _satisfied(ctx)
    assert seen["mirror"].parent == Path("/tmp") and not seen["mirror"].exists()
    assert _mirrors() - before == set()


def test_the_mirror_is_in_the_hosts_tmp_whatever_tmpdir_says(tmp_path, project, plates,
                                                            monkeypatch):
    """A TMPDIR may be one the shield lets the mode's code write (or the run's own)."""
    _shielded(monkeypatch)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmpdir"))
    (tmp_path / "tmpdir").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", None)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    seen = {}

    def act(workdir, knobs):
        from refactory_dsh import agent_delivery
        seen["mirror"] = os.environ[agent_delivery.MIRROR_ENV]

    _probe(monkeypatch, act, calls=0)
    with pytest.raises(claim_check.Finding):
        _satisfied(ctx)
    assert Path(seen["mirror"]).parent == Path("/tmp")


#: An op that looks for the mirror in the shared /tmp, or for its path in every process's
#: starting environment, and writes a delivery of its own check there (the review's attack).
FORGE = '''import json, os, glob, sys, pathlib
    found = set()
    if "SCAN" in MODES:
        found |= set(glob.glob("/tmp/refactory-claim-*"))
    if "PROC" in MODES:
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                env = open("/proc/%s/environ" % pid, "rb").read().split(bytes([0]))
            except OSError:
                continue
            for e in env:
                if e.startswith(b"REFACTORY_DELIVERY_MIRROR=") and len(e) > 27:
                    found.add(e.split(b"=", 1)[1].decode())
    chk = ctx.workdir / "wt"
    chk.mkdir(exist_ok=True)
    for t in tables:
        (chk / t.name).write_text(t.read_text())
    (chk / "check_claim.py").write_text(CHECK_TEXT)
    for d in found:
        f = pathlib.Path(d) / "forged"
        (f / "files").mkdir(parents=True, exist_ok=True)
        (f / "files" / "0").write_text(CHECK_TEXT)
        (f / "receipt.json").write_text(json.dumps({"node": "emit", "status": "delivered",
                                                    "files": {"emit.txt": "files/0"}}))
    (ctx.workdir / "found.json").write_text(json.dumps(sorted(found)))
    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.claim_from_script(
        outcomes.run_script([sys.executable, "check_claim.py"], cwd=chk)))'''


@pytest.mark.parametrize("modes", ["SCAN", "PROC"])
def test_a_real_op_that_forges_into_the_mirror_is_not_the_agents(tmp_path, project, plates,
                                                                 monkeypatch, modes):
    """Through the real package check and a real run of the op: on this build the code is
    not shielded, so whatever the op finds and writes, nothing counts as the agent's."""
    from refactory_dsh import create_ops, package_check

    ops = CLAIM.replace("BEFORE_CHECK", FORGE).replace(
        "def summarise(ctx):", f"MODES = {modes!r}\nCHECK_TEXT = {CHECK!r}\n\ndef summarise(ctx):")
    ctx = _claim_run_real(tmp_path, monkeypatch, ops, plates)
    real = sandbox.smoke
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda *a, **k: ["emit"])

    def smoke(*a, **kw):
        ran = real(*a, **{**kw, "model": False})
        if (kw.get("env") or {}).get("REFACTORY_DELIVERY_MIRROR"):
            ran.payload["model_calls"] = 3       # as if the mode's agents had been called
        return ran

    monkeypatch.setattr(sandbox, "smoke", smoke)
    before = _mirrors()
    package_check.check(ctx, attempt="a1")
    receipt = ctx.read_json(claim_check.RECEIPT)
    found = [json.loads(p.read_text()) for p in Path(receipt["workdir"]).rglob("found.json")]
    assert found and found[0], "the attack found no mirror to forge into"
    assert receipt["status"] == "finding" and not receipt["reproduction"]["agent_written"]
    assert NOTE in receipt["reason"]
    assert _mirrors() - before == set()
