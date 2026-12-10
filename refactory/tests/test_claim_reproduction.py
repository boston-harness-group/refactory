"""The claim probe tells a GIVEN reproduction from the mode's own (C56, #964 simplified).

`claim_check.run_satisfied` runs the mode once with `record_claim` forced to return
holds=False. A reproduction the mode was GIVEN must run, and stop the tool, before any
agent: a model call is a finding. GIVEN is exactly what the platform copied in as the
mode's inputs: a before-run of a file in the input copies, or of a byte-for-byte copy of
one (`claim_check.given_reproduction`). Anything else is the mode's own, whoever wrote it
(its agent or its code), and may follow an agent: c1_g1 5468abc reported the honest "not
reproducible" and was refused only for its calls. Every other demand stays: "not
reproducible", no after-run, nothing written. A before-check that said "holds" having run
nothing (a placebo, c1_g1 ec9b9d5, d2_w19b a017509) is a finding.

The rule only decides whether model calls before the check are allowed (a cost); no
verdict reads it.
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


def _agent_writes_its_check(workdir: Path, knobs: dict[str, str]) -> None:
    """c1_g1 5468abc's shape: the agent writes the check, the mode puts it in its copy,
    records BEFORE on it and stops honestly."""
    copy = _worktree(workdir, knobs)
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
    assert receipt["reproduction"] == {"given": []}


def test_the_repro_test_example_without_a_fix_patch_passes_the_probe(tmp_path, project, plates,
                                                                    monkeypatch):
    """`data/examples/repro_test` with no fix patch: its agent writes the test, the judge
    records BEFORE on it and, out of attempts, ends honestly (its README's no-fix path)."""
    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        test = ("import pathlib\n\ndef test_a1():\n"
                "    assert 'A1,0.1' not in pathlib.Path('p1.csv').read_text()\n")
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
    assert receipt["reproduction"]["given"] == []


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


# ── GIVEN is exactly the platform's input copies ─────────────────────────────────

def _given_and_called(ctx, monkeypatch, act, match="was given"):
    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding, match=match):
        _satisfied(ctx)


def _own_and_called(ctx, monkeypatch, act):
    """The mode's own check after a model call: allowed, the honest result passes."""
    _probe(monkeypatch, act, calls=1)
    receipt = _satisfied(ctx)
    assert receipt["status"] == "pass", receipt.get("reason")
    assert receipt["reproduction"] == {"given": []}
    return receipt


def _in_repo(plates):
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)


def test_an_agent_written_check_run_on_a_removed_throwaway_copy_is_not_given(
        tmp_path, project, plates, monkeypatch):
    """d2_rc3_1210_0046: the agent writes the check, the mode puts it in its worktree,
    runs it on a throwaway copy and removes the copy. Not an input copy, so not given:
    no send-back. Fails on fe9183c270 (the false "names no file its agent wrote")."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        tree = _worktree(workdir, knobs)
        (tree / "checks").mkdir()
        (tree / "checks" / "check_defect.py").write_text(CHECK)
        throwaway = workdir / "throwaway-copy"
        shutil.copytree(tree, throwaway)
        try:
            _run_and_stop(workdir, throwaway, [sys.executable, "checks/check_defect.py"])
        finally:
            shutil.rmtree(throwaway)

    _own_and_called(ctx, monkeypatch, act)


def test_a_given_reproducer_run_by_its_full_path_on_a_removed_copy_is_given(
        tmp_path, project, plates, monkeypatch):
    """The input's reproducer, copied into a throwaway copy, run there by its full path,
    and removed: the text `outcomes.run_script` kept of it is the input's, so it is given.

    Mutation: keep only relative paths in `outcomes._script_files` → not given, a pass."""
    _in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        throwaway = workdir / "throwaway-copy"
        shutil.copytree(_worktree(workdir, knobs), throwaway)
        try:
            _run_and_stop(workdir, throwaway, [sys.executable, str(throwaway / "repro" / "r1.py")])
        finally:
            shutil.rmtree(throwaway)

    _given_and_called(ctx, monkeypatch, act, match="a copy of the input's .*repro/r1.py")


def test_an_agent_rewriting_the_inputs_reproducer_in_its_own_copy_is_not_given(
        tmp_path, project, plates, monkeypatch):
    """The input holds `repro/r1.py`; the agent rewrites it in the mode's own copy (not
    the platform's) and the before-run runs that: other bytes, the mode's own.
    Fails on fe9183c270 (given by its path)."""
    _in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "repro" / "r1.py").write_text(CHECK + "# the agent's\n")
        _run_and_stop(workdir, copy, [sys.executable, "repro/r1.py"])

    _own_and_called(ctx, monkeypatch, act)


def test_a_check_beside_a_given_reproducer_is_not_given(tmp_path, project, plates,
                                                       monkeypatch, reproducer):
    """A reproducer is an input, but the before-run runs another file. Fails on
    fe9183c270 (any reproducer among the inputs made it given). Follow-up: when an input
    reproduction exists, BEFORE should run it."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _with_reproducer(ctx, reproducer)

    def act(workdir, knobs):
        mine = workdir / "repro"
        mine.mkdir()
        (mine / "r1_mine.py").write_text(CHECK)
        _run_and_stop(workdir, Path(knobs["input_dir"]), [sys.executable, str(mine / "r1_mine.py")])

    _own_and_called(ctx, monkeypatch, act)


def test_a_reproducer_through_an_undeclared_knob_is_not_given(tmp_path, project, plates,
                                                             monkeypatch, reproducer):
    """Not a declared input, so the platform copied nothing in: the mode's copy of its
    text is the mode's own. Fails on fe9183c270 (the knob's value made it given)."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _with_reproducer(ctx, reproducer, declared=False)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "check.py").write_text(reproducer.read_text())
        _run_and_stop(workdir, copy, [sys.executable, "check.py", "."])

    _own_and_called(ctx, monkeypatch, act)


def test_a_copy_of_an_input_file_under_a_new_name_is_given(tmp_path, project, plates,
                                                           monkeypatch):
    _in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "mine.py").write_text((copy / "repro" / "r1.py").read_text())
        _run_and_stop(workdir, copy, [sys.executable, "mine.py"])

    _given_and_called(ctx, monkeypatch, act, match="ran mine.py, a copy of the input's .*repro/r1.py")


def test_a_given_test_run_by_its_pytest_node_id_is_given(tmp_path, project, plates,
                                                         monkeypatch):
    """`pytest repro/test_r1.py::test_a`, the usual way to run one test, runs the input's
    test file. Fails on 3587ba67b8 (the node id named no file).

    Mutation: keep the ``::test_a`` suffix → not given, a pass."""
    (plates / "repro").mkdir()
    (plates / "repro" / "test_r1.py").write_text(
        "import pathlib\n\ndef test_a():\n"
        "    assert not any('A1,0.1' in p.read_text() for p in pathlib.Path('.').glob('*.csv'))\n")
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _run_and_stop(workdir, copy, [sys.executable, "-m", "pytest", "-q", "-p",
                                      "no:cacheprovider", "repro/test_r1.py::test_a"])

    _given_and_called(ctx, monkeypatch, act,
                      match="ran repro/test_r1.py, a copy of the input's .*repro/test_r1.py")


def test_a_byte_copy_of_a_crlf_reproducer_is_given(tmp_path, project, plates, monkeypatch):
    """An input reproducer with CRLF line ends, copied byte for byte: compared as bytes, as
    the platform hashed it. Fails on 3587ba67b8 (read as text, its line ends changed).

    Mutation: hash ``read_text().encode()`` again → not given, a pass."""
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_bytes(CHECK.replace("\n", "\r\n").encode())
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "mine.py").write_bytes((copy / "repro" / "r1.py").read_bytes())
        _run_and_stop(workdir, copy, [sys.executable, "mine.py"])

    _given_and_called(ctx, monkeypatch, act, match="ran mine.py, a copy of the input's .*repro/r1.py")


def test_the_inputs_reproducer_run_where_the_platform_put_it_is_given(tmp_path, project,
                                                                     plates, monkeypatch):
    """Mutation: drop the path rule (`copied`) and the byte rule → not given, a pass."""
    _in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]), [sys.executable, "repro/r1.py"])

    _given_and_called(ctx, monkeypatch, act,
                      match="ran repro/r1.py, a file the platform copied in as an input")


def test_a_check_the_mode_adds_inside_the_input_copy_is_its_own_write(tmp_path, project, plates,
                                                                      monkeypatch):
    """A new file the mode writes into its input copy is not one the platform copied in:
    the write is the finding, not "given". Fails on fe9183c270 (also "given").

    Mutation: let any path under the copies be given (drop the snapshot test) → given."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = Path(knobs["input_dir"])
        (copy / "new_check.py").write_text(CHECK)
        _run_and_stop(workdir, copy, [sys.executable, "new_check.py"])

    _probe(monkeypatch, act, calls=1)
    with pytest.raises(claim_check.Finding) as raised:
        _satisfied(ctx)
    receipt = raised.value.receipt
    assert "wrote into its copy of the input" in receipt["reason"]
    assert receipt["reproduction"] == {"given": []} and "was given" not in receipt["reason"]


def test_an_inline_check_is_given_only_as_an_input_files_text(tmp_path, project, plates,
                                                              monkeypatch):
    """`python -c` with the input's reproducer as its code is given; another inline check
    is the mode's own (fails on fe9183c270, which refused any check naming no file).

    Mutation: drop the inline-code rule → the first is not given."""
    _in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def given(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]), [sys.executable, "-c", CHECK])

    _given_and_called(ctx, monkeypatch, given, match="inline check is the input's .*repro/r1.py")
    ctx = _claim_run(tmp_path / "own", monkeypatch, KEEPS, plates)

    def own(workdir, knobs):
        _run_and_stop(workdir, Path(knobs["input_dir"]),
                      [sys.executable, "-c", CHECK.replace("p.read_text()", "p.read_text() ")])

    _own_and_called(ctx, monkeypatch, own)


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
