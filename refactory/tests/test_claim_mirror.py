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
    """The text `outcomes.run_script` kept of a check whose folder is gone counts only
    where the run still holds a file of that path and text (`_copy_in_run`). That is not a
    boundary against the mode's own code, which could plant the same text anywhere in its
    run; what it guarantees is that a kept record alone, which the mode builds, never makes
    a check the agent's. The text must still be a whole file the agent delivered, kept
    outside the run, so planting it gains the mode nothing the agent did not write.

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


def _code_runner_for(tmp_path, monkeypatch, *, real: bool):
    """`run_confine.code_runner` for a smoke's run, with the probe's mirror named in the
    environment, as package code would start there."""
    mirror = Path(tempfile.mkdtemp(prefix="refactory-claim-", dir="/tmp"))
    monkeypatch.setenv(agent_delivery.MIRROR_ENV, str(mirror))
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.delenv(run_confine.ALSO_WRITES_ENV, raising=False)
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    if not real:
        monkeypatch.setattr(run_confine, "_linux", lambda: True)
        monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.SMOKE)
    found = run_confine.code_runner(run)
    assert found is not None
    return mirror, run, found


def test_a_modes_op_is_not_told_the_mirror(tmp_path, monkeypatch):
    """Package code (an op, a gate, a data step) starts behind `run_confine.code_runner`:
    the mirror's variable reaches it blank, and nothing names the mirror to its shield.

    Mutation: drop the blank in `code_runner` → `env` names the mirror."""
    mirror, _run, (runner, env) = _code_runner_for(tmp_path, monkeypatch, real=False)
    try:
        assert env[agent_delivery.MIRROR_ENV] == ""
        assert not any(str(mirror) in part for part in runner)
    finally:
        shutil.rmtree(mirror, ignore_errors=True)


BWRAP = shutil.which("bwrap") is not None and sys.platform.startswith("linux")


@pytest.mark.skipif(not BWRAP, reason="needs bubblewrap: the real shield in front of package code")
def test_a_modes_op_behind_real_bubblewrap_cannot_reach_the_mirror(tmp_path, monkeypatch):
    """A real op behind the real shield that knows the mirror's path anyway tries to forge
    a delivery there: it is told nothing, and the host's mirror stays empty.

    Mutation: let package code write the mirror (add it to the shield's writes) → the
    forged receipt lands in the host's mirror."""
    mirror, run, (runner, env) = _code_runner_for(tmp_path, monkeypatch, real=True)
    try:
        ran = subprocess.run([*runner, sys.executable, "-c", _FORGE, agent_delivery.MIRROR_ENV,
                              str(mirror)], cwd=run, env={**os.environ, **env},
                             capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr
        seen = json.loads(ran.stdout.strip().splitlines()[-1])
        # Its write, if any, lands in the /tmp of its own the shield gives it.
        assert seen["told"] == ""
        assert list(mirror.iterdir()) == []
        assert claim_check.mirrored_nodes(mirror, ["emit"]) == []
    finally:
        shutil.rmtree(mirror, ignore_errors=True)


def test_a_shielded_package_child_is_not_told_the_mirror(tmp_path, monkeypatch):
    """The package a model wrote is loaded behind the shield to answer questions about it
    (`shielded_package.ask`, `sandbox._behind_the_shield`): neither child is told the
    mirror.

    Mutation: drop either blank → that child's environment names the mirror."""
    from refactory_dsh import sandbox, shielded_package

    monkeypatch.setenv(agent_delivery.MIRROR_ENV, "/tmp/refactory-claim-xyz")
    runner = ("/bin/bash", "run_shield.sh", "refactory-shield", "bwrap", "-")
    monkeypatch.setattr(run_confine, "code_shield", lambda *a, **k: (runner, ""))
    seen = {}

    def run(cmd, env=None, **kwargs):
        seen["ask"] = dict(env or {})
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError):
        shielded_package.ask("pkg", None, tmp_path, {"question": "x"})
    assert seen["ask"][agent_delivery.MIRROR_ENV] == ""
    monkeypatch.setattr(shielded_package, "wanted", lambda package_dir: True)
    monkeypatch.setattr(sandbox.registry, "where", lambda name, project: tmp_path)
    kwargs, scratch = sandbox._behind_the_shield("pkg", tmp_path, {})
    shutil.rmtree(scratch, ignore_errors=True)
    assert kwargs["forwarded"][agent_delivery.MIRROR_ENV] == ""


# ── the mirror itself: written first, within limits, only what the agent made ─────────

def test_a_mirror_write_that_fails_halfway_still_records_the_delivery(tmp_path):
    """A mirror whose file writes fail (a full /tmp, here a folder where a file must go)
    still holds the receipt: the delivery is recorded as made, the file it could not keep
    is named, and the probe sees the agent (no platform error).

    Fails on f87f2012cc (no receipt). Mutation: stop at the first file that fails → the
    file after it is not kept, and the one that failed is not named."""
    mirror = tmp_path / "mirror"
    (mirror / "d1" / "files" / "0").mkdir(parents=True)
    agent_delivery.mirror_delivery(mirror, "d1", "emit", "delivered",
                                   {"a.py": b"x = 1\n", "b.py": CHECK.encode()}, "done")
    receipt = json.loads((mirror / "d1" / "receipt.json").read_text())
    assert (receipt["node"], receipt["status"]) == ("emit", "delivered")
    assert receipt["cut"] == ["a.py"] and list(receipt["files"]) == ["b.py"]
    assert claim_check.mirrored_nodes(mirror, ["emit"]) == ["emit"]
    assert any(text == " ".join(CHECK.split()) for text in claim_check.delivered_texts(mirror, ["emit"]))


def test_a_mirror_that_fills_up_after_its_first_write_still_holds_the_receipt(tmp_path,
                                                                             monkeypatch):
    """/tmp fills (ENOSPC) right after the mirror's first write: every file and the final
    receipt fail. The receipt written first, naming the node and status, is still there,
    so the platform does not report a delivery it never saw.

    Fails on f87f2012cc (no receipt). Mutation: write the receipt last again → none."""
    import errno
    import pathlib

    writes = []

    def filling(real):
        def write(self, data, *args, **kwargs):
            writes.append(self.name)
            if len(writes) > 1:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(self, data, *args, **kwargs)
        return write

    real_bytes, real_text = pathlib.Path.write_bytes, pathlib.Path.write_text
    monkeypatch.setattr(pathlib.Path, "write_bytes", filling(real_bytes))
    monkeypatch.setattr(pathlib.Path, "write_text", filling(real_text))
    mirror = tmp_path / "mirror"
    agent_delivery.mirror_delivery(mirror, "d1", "emit", "delivered",
                                   {"emit.txt": CHECK.encode()}, "done")
    monkeypatch.setattr(pathlib.Path, "write_bytes", real_bytes)
    monkeypatch.setattr(pathlib.Path, "write_text", real_text)
    receipt = json.loads((mirror / "d1" / "receipt.json").read_text())
    assert (receipt["node"], receipt["status"]) == ("emit", "delivered")
    assert claim_check.mirrored_nodes(mirror, ["emit"]) == ["emit"]


def test_the_mirror_keeps_within_its_limits_and_names_what_it_cut(tmp_path, monkeypatch):
    """However much an agent's outputs hold (a mode can fill them), the mirror keeps at
    most `MIRROR_FILES_MAX` files and `MIRROR_TOTAL_MAX` bytes, and names the rest.

    Mutation: drop the file-count limit → all five are kept; drop the byte limit → the
    big one is kept."""
    monkeypatch.setattr(agent_delivery, "MIRROR_FILES_MAX", 3)
    monkeypatch.setattr(agent_delivery, "MIRROR_TOTAL_MAX", 100)
    mirror = tmp_path / "mirror"
    files = {"a": b"1", "b": b"2", "big": b"x" * 200, "c": b"3", "d": b"4"}
    agent_delivery.mirror_delivery(mirror, "d1", "emit", "delivered", files, None)
    receipt = json.loads((mirror / "d1" / "receipt.json").read_text())
    assert sorted(receipt["files"]) == ["a", "b", "c"]
    assert sorted(receipt["cut"]) == ["big", "d"]
    assert len(list((mirror / "d1" / "files").iterdir())) == 3


def test_the_worker_mirrors_only_what_the_agent_made(tmp_path, monkeypatch):
    """A file the mode's own code put in the agent's declared output folder before the
    agent began, and that the agent left as it was, is not the agent's: only new and
    changed files are mirrored, against what the worker kept as it began.

    Mutation: mirror every file the outputs hold at finish → `planted.py` is mirrored."""
    workdir = tmp_path / "run"
    (workdir / "out").mkdir(parents=True)
    (workdir / "out" / "planted.py").write_text("planted by the op\n")
    (workdir / "out" / "edited.py").write_text("before\n")
    mirror = tmp_path / "mirror"
    monkeypatch.setenv(agent_delivery.MIRROR_ENV, str(mirror))
    agent_delivery.begin(workdir, "emit", "write the check", ["out"])
    (workdir / "out" / "new.py").write_text("new\n")
    (workdir / "out" / "edited.py").write_text("after\n")
    agent_delivery.finish(workdir, "emit", final_response="done")
    receipts = list(mirror.glob("*/receipt.json"))
    assert len(receipts) == 1
    assert sorted(json.loads(receipts[0].read_text())["files"]) == ["out/edited.py", "out/new.py"]


FORGED = ("import pathlib, sys\n"
          "# the op's own check, never the agent's\n"
          "sys.exit(1 if any('A1,0.1' in p.read_text() for p in pathlib.Path('.').glob('*.csv')) else 0)\n")


def test_a_file_the_modes_code_put_in_the_agents_output_folder_is_not_the_agents(
        tmp_path, project, plates, monkeypatch, shielded):
    """Review probe P2: an op writes `out/forged.py` before the agent, whose declared
    output is the folder `out`; the agent adds a note; the mode runs `forged.py`.

    Fails on f87f2012cc: agent_written ['forged.py'] and a pass."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        (workdir / "out").mkdir()
        (workdir / "out" / "forged.py").write_text(FORGED)
        agent_delivery.begin(workdir, "emit", "write notes", ["out"])
        (workdir / "out" / "notes.md").write_text("notes only\n")
        agent_delivery.finish(workdir, "emit", final_response="done")
        (tree / "forged.py").write_text(FORGED)
        _run_and_stop(workdir, tree, [sys.executable, "forged.py"])
        _finished(workdir, "emit")

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match="names no file its agent wrote") as raised:
        _satisfied(ctx)
    assert raised.value.receipt["reproduction"]["agent_written"] == []


# ── what counts as the agent's file ──────────────────────────────────────────────

def test_a_check_run_by_its_full_path_on_a_removed_copy_is_the_agents(
        tmp_path, project, plates, monkeypatch, shielded):
    """Review probe P1: D2's shape, the check run by its full path in the throwaway copy.
    `outcomes.run_script` keeps it by its path in the folder it ran in.

    Fails on f87f2012cc: agent_written [] and the false finding.
    Mutation: keep only relative paths in `_script_files` again → the finding."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        _agent_finishes(workdir, {REL: CHECK})
        (tree / "checks").mkdir()
        (tree / REL).write_text(CHECK)
        throwaway = workdir / "throwaway-copy"
        shutil.copytree(tree, throwaway)
        try:
            _run_and_stop(workdir, throwaway, [sys.executable, str(throwaway / REL)])
        finally:
            shutil.rmtree(throwaway)
        _finished(workdir, "emit")

    _probe(monkeypatch, act, calls=1)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass", receipt.get("reason")
    assert REL in receipt["reproduction"]["agent_written"]


def test_a_piece_of_what_the_agent_said_is_not_its_file(tmp_path, project, plates, monkeypatch,
                                                         shielded):
    """Review probe P3: the mode's own check is a piece of the agent's text, not a file the
    agent delivered whole.

    Fails on f87f2012cc (a substring counted). Mutation: match `body in` any delivered
    text again → pass."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        agent_delivery.begin(workdir, "emit", "write notes", ["emit.txt"])
        (workdir / "emit.txt").write_text("I looked at the plates. A check would be:\n"
                                          + CHECK + "and it fails while A1 reads 0.1.\n")
        agent_delivery.finish(workdir, "emit", final_response="done")
        (tree / "c.py").write_text(CHECK)
        _run_and_stop(workdir, tree, [sys.executable, "c.py"])
        _finished(workdir, "emit")

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match="names no file its agent wrote") as raised:
        _satisfied(ctx)
    assert raised.value.receipt["reproduction"]["agent_written"] == []


def test_a_delivered_file_too_short_to_be_anyones_own_shows_nothing(
        tmp_path, project, plates, monkeypatch, shielded):
    """A whole delivered file of a line or two (under `DELIVERED_MIN`) is anyone's.

    Mutation: drop the minimum length → pass."""
    tiny = "import sys\nsys.exit(1)\n"
    assert len(" ".join(tiny.split())) < claim_check.DELIVERED_MIN
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        _agent_finishes(workdir, {"c.py": tiny})
        (tree / "c.py").write_text(tiny)
        _run_and_stop(workdir, tree, [sys.executable, "c.py"])
        _finished(workdir, "emit")

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match="names no file its agent wrote"):
        _satisfied(ctx)


# ── the calls the probe counts ───────────────────────────────────────────────────

def test_calls_a_mode_hides_from_its_run_folder_still_count(tmp_path, project, plates,
                                                            monkeypatch, shielded):
    """The run's own count of model calls is read from worker receipts in its folder,
    which its steps can delete (`dsh_runtime.spine_model_calls`): here it says 0. The
    deliveries its agents began, kept in the mirror, still count, so a GIVEN reproducer
    run after an agent is still refused.

    Fails on f87f2012cc (0 calls, a pass). Mutation: drop the floor of begun deliveries
    → pass."""
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        _agent_finishes(workdir, {"notes.md": "the reproducer is in repro/\n"})
        _run_and_stop(workdir, tree, [sys.executable, "repro/r1.py"])
        _finished(workdir, "emit")

    _probe(monkeypatch, act, calls=0)
    with pytest.raises(claim_check.Finding, match="made 1 model call") as raised:
        _satisfied(ctx)
    assert raised.value.receipt["model_calls"] == 1


def test_no_platform_error_without_a_confirmed_shield_or_a_call(tmp_path, project, plates,
                                                               monkeypatch, shielded):
    """The empty-mirror platform error needs both: a confirmed shield (without one, the
    probe keeps main's rule and says why) and a model call.

    Mutation: drop ``shield`` from the condition → MirrorUnrecorded with no shield; drop
    ``calls`` → MirrorUnrecorded with no call."""
    def act(workdir, knobs):
        os.environ[agent_delivery.MIRROR_ENV] = str(workdir / ".agent" / "tmp" / "mirror")
        _d2(workdir, knobs)

    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    monkeypatch.setattr(claim_check, "ops_shield", lambda workdir: ("", "no shield here"))
    _probe(monkeypatch, act, calls=2)
    with pytest.raises(claim_check.Finding, match="couldn't confirm the mode's code was shielded"):
        _satisfied(ctx)
    _shielded(monkeypatch)
    ctx = _claim_run(tmp_path / "again", monkeypatch, KEEPS, plates)
    _probe(monkeypatch, act, calls=0)
    assert _satisfied(ctx)["status"] == "pass"
