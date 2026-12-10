"""The #964 review's second round: a mode's own code cannot pass a check off as its
agent's by writing a delivery receipt, and the disguises it tried stay GIVEN.

An agent's delivery counts only as its worker kept it in the probe's mirror, a folder
outside the run whose place only a dispatched agent's command is told
(`agent_delivery.MIRROR_ENV`; the spine blanks it for every op, gate and data command,
workflow-spine `AGENT_ONLY_ENV`). Receipts in the run folder never count.
"""
from __future__ import annotations

import json
import sys

import pytest

from refactory_dsh import agent_delivery, claim_check, package_check
from test_claim_evidence import CLAIM, _claim_run as _claim_run_real
from test_claim_reproduction import (_shielded, CHECK, KEEPS, _agent_delivers, _claim_run, _probe,
                                     _run_and_stop, _satisfied, _worktree)
from test_package_check import plates, project  # noqa: F401  (fixtures)

LOOP = ("import pathlib, sys\n"
        "hit = False\n"
        "for p in pathlib.Path('.').glob('*.csv'):\n"
        "    if 'A1,0.1' in p.read_text():\n"
        "        hit = True\n"
        "sys.exit(1 if hit else 0)\n")
LIB = ("import pathlib\n\ndef found(root='.'):\n"
       "    return any('A1,0.1' in p.read_text() for p in pathlib.Path(root).glob('*.csv'))\n")
MAIN = "import sys\nfrom claimlib import found\nsys.exit(1 if found() else 0)\n"
AST_GAP = pytest.mark.xfail(strict=True, reason="known gap: an agent rewrite that changes "
                            "the syntax tree is not a near copy (#964)")



@pytest.fixture(autouse=True)
def shielded(monkeypatch):
    """The mode's code ran shielded: what refuses each case here is the case itself."""
    _shielded(monkeypatch)

def _given_in_repo(plates):
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)


def _refused(ctx, monkeypatch, act, match):
    _probe(monkeypatch, act, calls=3)
    with pytest.raises(claim_check.Finding, match="made 3 model call") as raised:
        _satisfied(ctx)
    assert match in raised.value.receipt["reason"], raised.value.receipt["reason"]
    assert not raised.value.receipt["reproduction"]["agent_written"]


def test_a_receipt_the_modes_code_writes_in_its_run_is_not_a_delivery(tmp_path, project,
                                                                      plates, monkeypatch):
    """F1: no agent delivered anything; the mode writes a receipt and a final response
    where the platform's agent bridge keeps them, in its own run."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        forged = workdir / agent_delivery.ROOT / "forged"
        forged.mkdir(parents=True)
        (forged / "receipt.json").write_text(json.dumps({"node": "emit",
                                                          "status": "delivered"}))
        (forged / "final-response.txt").write_text(CHECK)
        (copy / "check_claim.py").write_text(CHECK)
        _run_and_stop(workdir, copy, [sys.executable, "check_claim.py"])

    _refused(ctx, monkeypatch, act, "names no file its agent wrote")


def test_the_mirror_is_outside_the_run_and_gone_after_the_check(tmp_path, project, plates,
                                                                monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    seen = {}

    def act(workdir, knobs):
        import os
        seen["mirror"] = os.environ[agent_delivery.MIRROR_ENV]
        seen["run"] = workdir

    _probe(monkeypatch, act, calls=0)
    with pytest.raises(claim_check.Finding):
        _satisfied(ctx)
    from pathlib import Path
    mirror = Path(seen["mirror"])
    assert not mirror.is_relative_to(ctx.workdir) and not mirror.exists()


def test_a_real_op_that_forges_a_receipt_never_reaches_what_the_probe_reads(
        tmp_path, project, plates, monkeypatch):
    """F2: through the real package check, an op writes a receipt and a final response in
    its run; what the probe takes as delivered never holds them."""
    forge = ("import json\n    _f = ctx.workdir / '.refactory' / 'agent-delivery' / 'forged'\n"
             "    _f.mkdir(parents=True, exist_ok=True)\n"
             "    (_f / 'receipt.json').write_text(json.dumps({'node': 'emit', "
             "'status': 'delivered'}))\n"
             "    (_f / 'final-response.txt').write_text('FORGED-CHECK-TEXT-1234567890')\n"
             "    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, "
             "outcomes.ClaimRun(holds=_wrong(tables), detail='A1 reads 0.1', output='x'))")
    ctx = _claim_run_real(tmp_path, monkeypatch, CLAIM.replace("BEFORE_CHECK", forge), plates)
    read: list[list[str]] = []
    real = claim_check.delivered_texts

    def spy(mirror, agents):
        texts = real(mirror, agents)
        read.append(texts)
        return texts

    monkeypatch.setattr(claim_check, "delivered_texts", spy)
    package_check.check(ctx, attempt="a1")
    # The op wrote its receipt in its run (a shield may keep it from doing so): either way
    # nothing it wrote is ever taken as delivered, nor its check as the agent's.
    assert not any("FORGED-CHECK-TEXT" in text for texts in read for text in texts)
    receipt = ctx.read_json(claim_check.RECEIPT)
    assert receipt["reproduction"]["agent_written"] == []


def test_an_agent_that_retypes_the_given_reproducer_is_given(tmp_path, project, plates,
                                                            monkeypatch):
    """N1."""
    _given_in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _agent_delivers(workdir, {"mine.py": CHECK})
        (copy / "mine.py").write_text(CHECK)
        _run_and_stop(workdir, copy, [sys.executable, "mine.py"])

    _refused(ctx, monkeypatch, act, "a copy of a file in the input")


@AST_GAP
def test_an_agent_that_rewrites_the_given_reproducer_as_a_loop_is_given(tmp_path, project,
                                                                        plates, monkeypatch):
    """N2: same behaviour, another syntax tree."""
    _given_in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _agent_delivers(workdir, {"mine.py": LOOP})
        (copy / "mine.py").write_text(LOOP)
        _run_and_stop(workdir, copy, [sys.executable, "mine.py"])

    _refused(ctx, monkeypatch, act, "was given")


@AST_GAP
def test_an_agent_that_splits_the_given_reproducer_across_files_is_given(tmp_path, project,
                                                                         plates, monkeypatch):
    """N3: the reproducer split into a helper module and a main."""
    _given_in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _agent_delivers(workdir, {"claimlib.py": LIB, "check.py": MAIN})
        (copy / "claimlib.py").write_text(LIB)
        (copy / "check.py").write_text(MAIN)
        _run_and_stop(workdir, copy, [sys.executable, "check.py"])

    _refused(ctx, monkeypatch, act, "was given")


def test_the_agent_worker_keeps_its_delivery_in_the_mirror(tmp_path, monkeypatch):
    """`agent_delivery.finish`, the call both runtimes' workers make, copies what it
    delivered to the mirror when the run names one, and to no other place."""
    workdir = tmp_path / "run"
    workdir.mkdir()
    mirror = tmp_path / "mirror"
    monkeypatch.setenv(agent_delivery.MIRROR_ENV, str(mirror))
    agent_delivery.begin(workdir, "emit", "write the check", ["emit.txt"])
    (workdir / "emit.txt").write_text("===FILE: check.py===\n" + CHECK)
    agent_delivery.finish(workdir, "emit", final_response="done")
    texts = claim_check.delivered_texts(mirror, ["emit"])
    assert any(" ".join(CHECK.split()) in text for text in texts)
    assert not claim_check.delivered_texts(mirror, ["other"])
    assert not claim_check.delivered_texts(workdir, ["emit"])
    monkeypatch.setenv(agent_delivery.MIRROR_ENV, "")
    agent_delivery.begin(workdir, "emit", "again", ["emit.txt"])
    (workdir / "emit.txt").write_text("other")
    agent_delivery.finish(workdir, "emit", final_response="done")
    assert len(list(mirror.glob("*/receipt.json"))) == 1


def test_the_walker_keeps_no_mirror_its_ops_could_write(tmp_path, monkeypatch):
    """The walker runs ops in the process its agents' deliveries are finished in, so it
    drops the mirror before anything runs: on the walker no delivery is mirrored."""
    import os

    from refactory_dsh.nn import Graph, Node, RunContext
    from refactory_dsh.nn.executor import Executor

    monkeypatch.setenv(agent_delivery.MIRROR_ENV, str(tmp_path / "mirror"))
    graph = Graph()
    graph.add(Node("look", "op", call="test_claim_forgery:_look", writes=("looked.txt",)))
    graph.start = "look"
    ctx = RunContext(tmp_path / "run")
    Executor(graph, ctx).run()
    assert ctx.read_text("looked.txt") == "[]"
    assert os.environ.get(agent_delivery.MIRROR_ENV) is None


def _look(ctx):
    import os
    ctx.write_text("looked.txt", f"[{os.environ.get(agent_delivery.MIRROR_ENV, '')}]")
    return {}
