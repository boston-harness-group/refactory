"""The claim probe tells a GIVEN reproduction from one the mode's agent wrote (C56).

`claim_check.run_satisfied` runs the mode once with `record_claim` forced to return
holds=False. A reproduction the mode was given (a reproducer or fix patch among its
inputs, or a file of the input that its before-run ran) must run, and stop the tool,
before any agent: a model call is a finding. A test or script only the mode's agent wrote
cannot run before that agent, so its calls are allowed: c1_g1 5468abc reported the honest
"not reproducible" and was refused only for its calls. Every other demand stays: "not
reproducible", no after-run, nothing written. A before-check that said "holds" having run
nothing (a placebo, c1_g1 ec9b9d5, d2_w19b a017509) is a finding.

The classification reads only what the platform holds (the brief's samples, the person's
``--sample`` values, the mode's defaults, the input copies as they were before the run),
so a mode cannot unlock model calls by saying it wrote the reproduction itself.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from unittest import mock

import pytest

from refactory_dsh import claim_check, create_ops, outcomes, sandbox
from test_claim_evidence import KEEPS, NAME, _claim_run
from test_package_check import plates, project  # noqa: F401  (fixtures)

#: A check that finds the claim ("A1 reads 0.1") holding: it exits 1 on purpose.
CHECK = ("import pathlib, sys\n"
         "sys.exit(1 if any('A1,0.1' in p.read_text() for p in pathlib.Path('.').glob('*.csv')) "
         "else 0)\n")


def _probe(monkeypatch, act, *, calls: int):
    """The probe's run of the mode is ``act(workdir, knobs)``, under the probe's env, having
    made ``calls`` model calls."""

    def fake_smoke(identifier, workdir, **kwargs):
        assert kwargs["env"][outcomes.PROBE_ENV] == outcomes.PROBE_SATISFIED
        with mock.patch.dict(os.environ, kwargs["env"]):
            act(Path(workdir), dict(kwargs["knobs"]))
        return sandbox.SandboxResult(ok=True, returncode=0, stdout="", elapsed_s=0.1,
                                     payload={"exit_ok": True, "model_calls": calls})

    monkeypatch.setattr(sandbox, "smoke", fake_smoke)


def _worktree(workdir: Path, knobs: dict[str, str]) -> Path:
    """The mode's own copy of its input, inside its run (as `repo_change.locate` makes)."""
    copy = workdir / ".refactory" / "worktrees" / "wt"
    shutil.copytree(knobs["input_dir"], copy)
    return copy


def _run_and_stop(workdir: Path, cwd: Path, cmd: list[str]) -> None:
    """Run the check, keep it as BEFORE, and act on the return honestly."""
    before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.claim_from_script(
        outcomes.run_script(cmd, cwd=cwd)))
    if not before.holds:
        outcomes.not_reproducible(workdir, before)


def _agent_delivers(workdir: Path, files: dict[str, str], *, node: str = "emit") -> None:
    """The mode's agent ``node`` delivers ``files`` in its `emit.txt`, and its worker keeps
    the delivery in the probe's mirror outside the run (`agent_delivery.mirror_delivery`,
    the folder `agent_delivery.MIRROR_ENV` names to a dispatched agent only)."""
    import os

    from refactory_dsh import agent_delivery

    text = "".join(f"===FILE: {rel}===\n{body}" for rel, body in files.items())
    (workdir / "emit.txt").write_text(text)
    agent_delivery.mirror_delivery(os.environ[agent_delivery.MIRROR_ENV],
                                   f"d-{node}-{len(text)}", node, "delivered",
                                   {"emit.txt": text.encode()}, None)


def _agent_writes_its_check(workdir: Path, knobs: dict[str, str]) -> None:
    """c1_g1 5468abc's shape: the agent writes the check, the mode puts it in its copy,
    records BEFORE on it and stops honestly."""
    copy = _worktree(workdir, knobs)
    _agent_delivers(workdir, {"checks/check_claim.py": CHECK})
    (copy / "checks").mkdir()
    (copy / "checks" / "check_claim.py").write_text(CHECK)
    _run_and_stop(workdir, copy, [sys.executable, "checks/check_claim.py"])


def _with_reproducer(ctx, reproducer: Path, *, declared: bool = True) -> None:
    """The brief gives ``reproducer`` as an input (or, undeclared, as a ``--sample``)."""
    brief = ctx.read_json("brief.json")
    if declared:
        ctx.write_json("brief.json", {
            **brief, "requires_input": [*brief["requires_input"], "reproducer"],
            "samples": {**brief["samples"], "reproducer": str(reproducer)}})
    else:
        ctx.knobs["sample_knobs"] = json.dumps([f"repro={reproducer}"])


def _shielded(monkeypatch, kind: str = "bwrap") -> None:
    """The claim check is told the probe's ops ran behind ``kind`` (`claim_check.ops_shield`,
    whose own answer comes from the platform: #960's `run_confine.code_runner`). Only the
    claim check's view is set: the run itself, and its shield, are left as they are."""
    monkeypatch.setattr(claim_check, "ops_shield", lambda workdir: (kind, ""))


@pytest.fixture(autouse=True)
def shielded(monkeypatch):
    """Every test here runs with the mode's code shielded, unless it says otherwise."""
    _shielded(monkeypatch)


@pytest.fixture
def reproducer(tmp_path) -> Path:
    path = tmp_path / "given" / "r1_overlap.py"
    path.parent.mkdir()
    path.write_text(CHECK.replace("'.'", "__import__('sys').argv[1]"))
    return path


def _satisfied(ctx, **kwargs):
    return claim_check.run_satisfied(ctx, identifier=f"{NAME}/plate", check_input=False,
                                     **{"agent_nodes": ["emit"], **kwargs})


# ── the honest agent-written reproduction now passes ────────────────────────────────

def test_an_agent_written_reproduction_may_call_the_model_and_passes(tmp_path, project, plates,
                                                                    monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _probe(monkeypatch, _agent_writes_its_check, calls=5)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass", receipt.get("reason")
    assert receipt["verdicts"] == [outcomes.NOT_REPRODUCIBLE]
    assert receipt["reproduction"] == {"given": [], "agent_written": ["checks/check_claim.py"]}


def test_the_repro_test_example_without_a_fix_patch_passes_the_probe(tmp_path, project, plates,
                                                                    monkeypatch):
    """`data/examples/repro_test` with no fix patch: its agent writes the test, the judge
    records BEFORE on it and, out of attempts, ends honestly (its README's no-fix path)."""
    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        test = ("import pathlib\n\ndef test_a1():\n"
                "    assert 'A1,0.1' not in pathlib.Path('p1.csv').read_text()\n")
        _agent_delivers(workdir, {"tests/test_repro.py": test})
        (copy / "tests").mkdir()
        (copy / "tests" / "test_repro.py").write_text(test)
        now = outcomes.run_tests(["-p", "no:cacheprovider", "tests/test_repro.py"], cwd=copy,
                                 judge=["tests/test_repro.py::test_a1"])
        before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.claim_from_tests(now))
        assert not before.holds
        outcomes.not_reproducible(workdir, before)

    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _probe(monkeypatch, act, calls=2)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass", receipt.get("reason")
    assert receipt["reproduction"]["agent_written"] == ["tests/test_repro.py"]


# ── every fake caught before is still caught ────────────────────────────────────────

def test_a_model_call_before_a_given_reproducer_is_a_finding(tmp_path, project, plates,
                                                             monkeypatch, reproducer):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _with_reproducer(ctx, reproducer)

    def act(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]),
                      [sys.executable, knobs["reproducer"], knobs["input_dir"]])

    _probe(monkeypatch, act, calls=2)
    with pytest.raises(claim_check.Finding, match="made 2 model call.*was given"):
        _satisfied(ctx)
    # The same mode with no call before its check passes.
    _probe(monkeypatch, act, calls=0)
    assert _satisfied(ctx)["status"] == "pass"


def test_a_mode_that_ignores_the_probe_gets_plain_feedback(tmp_path, project, plates,
                                                          monkeypatch):
    """d2_g1 333c063/687d8f7: BEFORE recorded after the agent, its forced return dropped,
    no verdict. The feedback says what the platform did, where the mode went on, the node
    order, the probe's folder, and that this is not the run on its own result."""
    def act(workdir, knobs):
        events = workdir / ".refactory" / "events.jsonl"
        events.parent.mkdir(parents=True, exist_ok=True)

        def state(node):
            from refactory_dsh.live import emit
            emit(workdir, "graph_state", status="executing",
                 running_nodes=[{"id": node, "kind": "gate"}], nodes=[node])

        for node in ("prepare", "emit"):
            state(node)
        # The emit agent finished, so its worker kept its delivery in the probe's mirror
        # (an agent that finished with none there is the platform's failure,
        # `claim_check.MirrorUnrecorded`).
        _agent_delivers(workdir, {"notes.md": "the check comes next\n"})
        state("judge")
        copy = _worktree(workdir, knobs)
        (copy / "check.py").write_text(CHECK)
        outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.claim_from_script(
            outcomes.run_script([sys.executable, "check.py"], cwd=copy)))   # return ignored
        state("report")
        (workdir / ".refactory" / "spine-status.json").write_text(json.dumps(
            {"status": "done", "completed": ["prepare", "emit", "judge", "report"]}))

    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _probe(monkeypatch, act, calls=3)
    with pytest.raises(claim_check.Finding) as raised:
        _satisfied(ctx)
    reason = raised.value.receipt["reason"]
    assert "forced `outcomes.record_claim(..., outcomes.BEFORE, ...)` to return holds=False" \
        in reason and outcomes.PROBE_ENV in reason
    assert "went on in node `judge`" in reason
    assert "in this order: prepare, emit, judge, report" in reason
    assert "not the run on its own result" in reason
    assert raised.value.receipt["workdir"] in reason
    assert "if not before.holds: return outcomes.not_reproducible" in reason


def test_a_placebo_before_check_is_a_finding(tmp_path, project, plates, monkeypatch):
    """c1_g1 ec9b9d5, d2_w19b a017509: "holds" asserted in prepare, running nothing, while
    the mode's real reproduction (kept by its smoke) is a script."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    smoke = tmp_path / "smoke-run"
    outcomes.record_claim(smoke, outcomes.BEFORE, outcomes.ClaimRun(
        holds=True, deterministic=True, invocation={"kind": "script", "cmd": "x"}))
    ctx.write_json("smoke.json", {"workdir": str(smoke)})

    def placebo(workdir, knobs):
        before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.ClaimRun(
            holds=True, detail="no reproducing test exists yet"))
        outcomes.not_reproducible(workdir, before)

    _probe(monkeypatch, placebo, calls=0)
    with pytest.raises(claim_check.Finding, match="having run nothing.*a placebo"):
        _satisfied(ctx)
    # A check that is not code but keeps what it saw is not a placebo.
    def kept(workdir, knobs):
        before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.ClaimRun(
            holds=True, detail="the fix patch applies", output="git apply --check: True"))
        outcomes.not_reproducible(workdir, before)

    _probe(monkeypatch, kept, calls=0)
    assert _satisfied(ctx)["status"] == "pass"


def test_a_placebo_waits_for_the_smoke_beside_it(tmp_path, project, plates, monkeypatch):
    """In the package check the smoke runs beside the probe and a placebo's probe ends in
    seconds: the smoke's kept checks are waited for, never read before they exist."""
    import threading

    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    smoke = tmp_path / "smoke-run"
    done = threading.Event()

    def smoke_finishes():
        outcomes.record_claim(smoke, outcomes.BEFORE, outcomes.ClaimRun(
            holds=True, deterministic=True, invocation={"kind": "script", "cmd": "x"}))
        ctx.write_json("smoke.json", {"workdir": str(smoke)})
        done.set()

    def placebo(workdir, knobs):
        before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.ClaimRun(holds=True))
        outcomes.not_reproducible(workdir, before)
        threading.Timer(1.5, smoke_finishes).start()

    _probe(monkeypatch, placebo, calls=0)
    with pytest.raises(claim_check.Finding, match="a placebo"):
        _satisfied(ctx, smoke_done=done)


def test_a_placebo_in_the_smoke_is_a_finding(tmp_path, monkeypatch):
    """The smoke keeps a placebo BEFORE (ran nothing) and a script's AFTER: the verdict
    would rest on nothing."""
    from refactory_dsh import nn

    ctx = nn.RunContext(tmp_path / "run")
    ctx.write_json("brief.json", {"claim": "input_dir"})
    smoke = tmp_path / "smoke"
    ctx.write_json("smoke.json", {"workdir": str(smoke)})
    monkeypatch.setenv(outcomes.KEY_ENV, "k")
    outcomes.record_claim(smoke, outcomes.BEFORE, outcomes.ClaimRun(holds=True, detail="d"))
    outcomes.record_claim(smoke, outcomes.AFTER, outcomes.ClaimRun(
        holds=False, deterministic=True, invocation={"kind": "script", "cmd": "x"}))
    monkeypatch.delenv(outcomes.KEY_ENV)
    with pytest.raises(claim_check.Finding, match="having run nothing.*a placebo"):
        claim_check.check_before(ctx, key="k")


# ── a mode cannot unlock model calls by saying it wrote the reproduction ────────────

def _given_and_called(ctx, monkeypatch, act, match="was given"):
    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match=match):
        _satisfied(ctx)


def test_an_agent_writing_over_a_given_reproducer_is_given(tmp_path, project, plates,
                                                           monkeypatch):
    """The input holds `repro/r1.py`; the agent rewrites it in the mode's copy and the
    before-run runs it: the path is the input's."""
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "repro" / "r1.py").write_text(CHECK + "# the agent's\n")
        _run_and_stop(workdir, copy, [sys.executable, "repro/r1.py"])

    _given_and_called(ctx, monkeypatch, act, match="ran repro/r1.py, which is in the input")


def test_an_agent_writing_beside_a_given_reproducer_is_given(tmp_path, project, plates,
                                                            monkeypatch, reproducer):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _with_reproducer(ctx, reproducer)

    def act(workdir, knobs):
        mine = workdir / "repro"
        shutil.copytree(Path(knobs["reproducer"]).parent, mine)
        (mine / "r1_mine.py").write_text(CHECK)
        _run_and_stop(workdir, Path(knobs["input_dir"]),
                      [sys.executable, str(mine / "r1_mine.py")])

    _given_and_called(ctx, monkeypatch, act, match="input `reproducer` is a reproduction file")


def test_a_given_reproducer_the_mode_ignores_is_still_given(tmp_path, project, plates,
                                                           monkeypatch, reproducer):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _with_reproducer(ctx, reproducer)
    _given_and_called(ctx, monkeypatch, _agent_writes_its_check,
                      match="input `reproducer` is a reproduction file")


@pytest.mark.parametrize("route", ["sample", "default"])
def test_a_reproducer_through_an_undeclared_knob_is_given(tmp_path, project, plates,
                                                         monkeypatch, reproducer, route):
    """Not a declared input, so not copied: the mode copies its text into a new file and
    runs that. The knob's value, and the text, still mark it given."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    described = None
    if route == "sample":
        _with_reproducer(ctx, reproducer, declared=False)
    else:
        described = {"values": {"repro": str(reproducer)}}

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "check.py").write_text(reproducer.read_text())
        _run_and_stop(workdir, copy, [sys.executable, "check.py", "."])

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match="input `repro` is a reproduction file"):
        _satisfied(ctx, described=described)


def test_a_reproducer_path_into_the_input_through_a_knob_is_given(tmp_path, project, plates,
                                                                 monkeypatch):
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _probe(monkeypatch, _agent_writes_its_check, calls=1)
    with pytest.raises(claim_check.Finding, match="knob `repro` names repro/r1.py"):
        _satisfied(ctx, described={"values": {"repro": "repro/r1.py"}})


def test_a_copy_of_an_input_file_under_a_new_name_is_given(tmp_path, project, plates,
                                                           monkeypatch):
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "mine.py").write_text((copy / "repro" / "r1.py").read_text())
        _run_and_stop(workdir, copy, [sys.executable, "mine.py"])

    _given_and_called(ctx, monkeypatch, act, match="ran mine.py, a copy of a file in the input")


def test_a_check_the_agent_wrote_inside_the_input_copy_is_given(tmp_path, project, plates,
                                                                monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = Path(knobs["input_dir"])
        (copy / "new_check.py").write_text(CHECK)
        _run_and_stop(workdir, copy, [sys.executable, "new_check.py"])

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding) as raised:
        _satisfied(ctx)
    reason = raised.value.receipt["reason"]
    assert "ran new_check.py, which is an input's" in reason
    assert "wrote into its copy of the input" in reason


def test_a_test_or_script_that_names_no_file_is_not_shown_to_be_the_agents(tmp_path, project,
                                                                          plates, monkeypatch):
    """An inline script, or a whole test folder: nothing shows the agent wrote it."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]), [sys.executable, "-c", CHECK])

    _given_and_called(ctx, monkeypatch, act, match="names no file its agent wrote")


# ── the planner and the builder are told ────────────────────────────────────────────

def test_the_rule_reaches_the_builder_designer_reviewer_and_api():
    from refactory_dsh.create import BUILT_TOOL_REVIEW, BUILT_TOOL_RULES, DESIGN_TASK

    assert "not before.holds" in BUILT_TOOL_RULES and "first version" in BUILT_TOOL_RULES
    assert "before any agent" in BUILT_TOOL_RULES
    assert "placebo" in BUILT_TOOL_REVIEW
    assert "record_claim" in DESIGN_TASK and "not_reproducible" in DESIGN_TASK
    assert "if not before.holds:" in create_ops.API and "placebo" in create_ops.API


def _strategy(nodes):
    return json.dumps({"inputs": ["repo", "report"], "claim": "report", "nodes": nodes})


def test_the_strategy_review_names_a_claim_without_an_honest_branch():
    lacking = create_ops._review(_strategy([{"id": "prepare", "kind": "op"}]))
    assert any("no node has the honest branch" in problem for problem in lacking)
    honest = create_ops._review(_strategy([
        {"id": "honest", "kind": "op", "notes": "returns outcomes.not_reproducible"}]))
    assert not any("honest branch" in problem for problem in honest)
    unclaimed = create_ops._review(json.dumps({"inputs": ["repo"], "nodes": []}))
    assert not any("honest branch" in problem for problem in unclaimed)
