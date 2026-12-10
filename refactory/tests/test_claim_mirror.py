"""The claim probe sees what its agent wrote when the mode checks on a throwaway copy, and
says so plainly when the platform kept no record of it (#964 x #960, d2_rc3_1210_0046).

D2's mode did what its brief asked: its emit agent wrote ``checks/check_defect.py``, the
mode put it in its worktree, copied that to ``throwaway-copy``, ran the check there and
removed the copy. The probe then found no file of the agent's (the folder the check ran
in was gone) and sent the mode back: "its reproduction is a test or a script that names
no file its agent wrote ... must run, and stop the tool, before any agent", impossible
for a check its agent writes. The emit agent's delivery was in the mirror all along: the
agent's worker runs outside the shield (the spine runs it with full access; only the
agent's own shell commands go behind `run_shield.sh`), so it writes the host's /tmp.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from refactory_dsh import agent_delivery, claim_check, outcomes, package_check, run_confine, workspace
from test_claim_evidence import KEEPS
from test_claim_reproduction import (CHECK, _claim_run, _probe, _run_and_stop, _satisfied,
                                     _shielded, _worktree)
from test_package_check import plates, project  # noqa: F401  (fixtures)

REL = "checks/check_claim.py"


@pytest.fixture
def shielded(monkeypatch):
    """The claim check is told the probe's ops ran behind bwrap (`claim_check.ops_shield`)."""
    _shielded(monkeypatch)


def _agent_finishes(workdir: Path, files: dict[str, str], *, node: str = "emit") -> None:
    """The agent ``node`` delivers ``files`` in its `emit.txt`, through the worker's own
    bookkeeping (`agent_delivery.begin`/`finish`), which keeps it in the probe's mirror
    when the run names one to the agent (`agent_delivery.MIRROR_ENV`)."""
    agent_delivery.begin(workdir, node, "write the check", ["emit.txt"])
    (workdir / "emit.txt").write_text("".join(f"===FILE: {rel}===\n{body}"
                                              for rel, body in files.items()))
    agent_delivery.finish(workdir, node, final_response="done")


def _finished(workdir: Path, *nodes: str) -> None:
    """The run's own record of the steps that finished, as the spine writes it."""
    status = workdir / ".refactory" / "spine-status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps({"status": "done", "completed": ["prepare", *nodes]}))


def _on_a_throwaway_copy(workdir: Path, tree: Path) -> None:
    """D2's judge: copy the worktree, run the check on the copy, remove the copy."""
    throwaway = workdir / "throwaway-copy"
    shutil.copytree(tree, throwaway)
    try:
        _run_and_stop(workdir, throwaway, [sys.executable, REL])
    finally:
        shutil.rmtree(throwaway)


def _d2(workdir: Path, knobs: dict[str, str]) -> None:
    """d2_rc3_1210_0046's shape: emit writes the check, materialise puts it in the
    worktree, the judge runs it on a throwaway copy it then removes."""
    tree = _worktree(workdir, knobs)
    _agent_finishes(workdir, {REL: CHECK})
    (tree / "checks").mkdir()
    (tree / REL).write_text(CHECK)
    _on_a_throwaway_copy(workdir, tree)
    _finished(workdir, "emit")


def test_an_agent_written_check_run_on_a_removed_throwaway_copy_is_the_agents(
        tmp_path, project, plates, monkeypatch, shielded):
    """Fails on fe9183c270: agent_written [] and the false "must run before any agent"
    finding. The worker kept the delivery in the mirror; the check the mode ran is the
    worktree's file, which the run still holds.

    Mutation: require the ran file itself to exist again (`exists and in_run(path)`) →
    agent_written is [] and the probe sends the mode back."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _probe(monkeypatch, _d2, calls=1)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass", receipt.get("reason")
    assert receipt["reproduction"] == {"given": [], "agent_written": [REL]}
    assert receipt["verdicts"] == [outcomes.NOT_REPRODUCIBLE] and receipt["code_shield"] == "bwrap"


def test_a_removed_check_counts_only_where_the_run_still_holds_it(tmp_path, project, plates,
                                                                   monkeypatch, shielded):
    """The kept text of a check whose folder is gone is not enough on its own: the mode
    wrote the agent's text straight into the throwaway copy and removed it, so nothing in
    the run is the agent's, and the binding rule stands.

    Mutation: drop the `_copy_in_run` requirement (count the kept text alone) → pass."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        _agent_finishes(workdir, {REL: CHECK})
        throwaway = workdir / "throwaway-copy"
        shutil.copytree(tree, throwaway)
        (throwaway / "checks").mkdir()
        (throwaway / REL).write_text(CHECK)
        try:
            _run_and_stop(workdir, throwaway, [sys.executable, REL])
        finally:
            shutil.rmtree(throwaway)
        _finished(workdir, "emit")

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match="made 1 model call") as raised:
        _satisfied(ctx)
    receipt = raised.value.receipt
    assert receipt["reproduction"] == {"given": [], "agent_written": []}
    assert "names no file its agent wrote" in receipt["reason"]


def test_a_given_reproducer_run_on_a_removed_copy_stays_given(tmp_path, project, plates,
                                                              monkeypatch, shielded):
    """The input's own reproducer, retyped by the agent and run on a removed copy of the
    worktree, is still GIVEN: the kept text is a copy of the input's file."""
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        _agent_finishes(workdir, {REL: CHECK})
        (tree / "checks").mkdir()
        (tree / REL).write_text(CHECK)
        _on_a_throwaway_copy(workdir, tree)
        _finished(workdir, "emit")

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match="made 1 model call") as raised:
        _satisfied(ctx)
    assert "a copy of a file in the input" in raised.value.receipt["reason"]
    assert raised.value.receipt["reproduction"]["agent_written"] == []


def test_agents_that_finished_with_nothing_in_the_mirror_are_a_platform_error(
        tmp_path, project, plates, monkeypatch, shielded):
    """The emit agent finished behind the shield, but its delivery never reached the
    probe's mirror (its worker wrote a /tmp of its own: the failure #960's shield would
    cause were the worker behind it). That is the platform's failure: a plain platform
    error that stops the run, never a send-back blaming the mode, never "given".

    Mutation: drop the check (`if calls and shield and finished and not mirrored`) →
    `Finding` ("names no file its agent wrote"), the send-back d2_rc3_1210_0046 got."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        private = workdir / ".agent" / "tmp" / "mirror"
        os.environ[agent_delivery.MIRROR_ENV] = str(private)
        _d2(workdir, knobs)

    _probe(monkeypatch, act, calls=2)
    with pytest.raises(claim_check.MirrorUnrecorded) as raised:
        _satisfied(ctx)
    assert package_check._is_platform_error(raised.value)
    assert str(raised.value).startswith("the platform could not record what the agent wrote")
    assert "emit" in str(raised.value) and "not in the mode" in str(raised.value)
    receipt = ctx.read_json(claim_check.RECEIPT)
    assert receipt["status"] == "platform_error" and "reproduction" not in receipt


def test_no_platform_error_when_no_agent_finished(tmp_path, project, plates, monkeypatch, shielded):
    """Model calls with no agent step finished (stopped mid-call) are not the platform's
    failure: the probe judges the run as before.

    Mutation: drop ``finished`` from the condition → MirrorUnrecorded here."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        (tree / "check.py").write_text(CHECK)
        _run_and_stop(workdir, tree, [sys.executable, "check.py"])

    _probe(monkeypatch, act, calls=2)
    with pytest.raises(claim_check.Finding, match="names no file its agent wrote"):
        _satisfied(ctx)


# ── the mode's own code never sees or reaches the mirror ───────────────────────────

_FORGE = ("import json, os, pathlib, sys\n"
          "told = os.environ.get(sys.argv[1], '')\n"
          "target = pathlib.Path(sys.argv[2]) / 'forged'\n"
          "try:\n"
          "    target.mkdir(parents=True, exist_ok=True)\n"
          "    (target / 'receipt.json').write_text(json.dumps({'node': 'emit', "
          "'status': 'delivered', 'files': {}}))\n"
          "    (target / 'final-response.txt').write_text('FORGED')\n"
          "    wrote = 'yes'\n"
          "except OSError as exc:\n"
          "    wrote = type(exc).__name__\n"
          "print(json.dumps({'told': told, 'wrote': wrote}))\n")


def test_a_modes_op_behind_its_shield_is_not_told_the_mirror_and_cannot_reach_it(
        tmp_path, monkeypatch):
    """Package code (an op, a gate, a data step) starts behind `run_confine.code_runner`:
    the mirror's variable reaches it blank, nothing names the mirror to the shield, and the
    shield gives it a /tmp of its own. Where bubblewrap is installed, a real op that knows
    the path anyway tries to forge a delivery there, and the host's mirror stays empty.

    Mutation: drop the blank in `code_runner` → `env` names the mirror; let package code
    write the mirror (add it to the shield's writes) → the forged receipt lands in the
    host's mirror (checked with bubblewrap on the lab)."""
    mirror = Path(tempfile.mkdtemp(prefix="refactory-claim-", dir="/tmp"))
    try:
        monkeypatch.setenv(agent_delivery.MIRROR_ENV, str(mirror))
        monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
        monkeypatch.delenv(run_confine.ALSO_WRITES_ENV, raising=False)
        monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
        real = shutil.which("bwrap") is not None and sys.platform.startswith("linux")
        if not real:
            monkeypatch.setattr(run_confine, "_linux", lambda: True)
            monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
        run = tmp_path / "run"
        run_confine.mark(run, package="pkg", by=run_confine.SMOKE)
        found = run_confine.code_runner(run)
        assert found is not None
        runner, env = found
        assert env[agent_delivery.MIRROR_ENV] == ""
        assert not any(str(mirror) in part for part in runner)
        if "landlock-restrict" not in runner:
            assert "/tmp" in runner[runner.index("--tmpfs") + 1:runner.index("--tmpfs") + 2]
        if not real:
            return
        ran = subprocess.run([*runner, sys.executable, "-c", _FORGE, agent_delivery.MIRROR_ENV,
                              str(mirror)], cwd=run, env={**os.environ, **env},
                             capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr
        seen = json.loads(ran.stdout.strip().splitlines()[-1])
        assert seen["told"] == ""
        assert list(mirror.iterdir()) == []
        assert claim_check.mirrored_nodes(mirror, ["emit"]) == []
    finally:
        shutil.rmtree(mirror, ignore_errors=True)
