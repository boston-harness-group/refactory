"""The QA director's live runs (X29, C62): QA chooses the inputs, the check runs them.

An agent's shell has no model and no DSH profile, so `refactory run` and `sandbox.smoke`
refuse there with one plain line (`workspace.in_tool_shell`). QA writes its cases in the
run directory (`qa_cases.FOLDER`); the package check beside the reviews runs them through
`create_ops.run_adversarial`, the call the success author's cases take, behind the shield,
and writes `qa_cases.RECEIPT` for QA to read and judge.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import (create_ops, dsh_profile, nn, package_check, qa_cases, run_confine,
                           sandbox, workspace)
from refactory_dsh.create import CreateMode
from refactory_dsh.design import DesignMode
from refactory_dsh.edit import EditMode
from test_empty_input_check import REFUSES, plate_files
from test_package_check import NAME, _run, plates, project  # noqa: F401 - fixtures

REFACTORY = Path(__file__).resolve().parents[1]


def _tool_home(base: Path, *, package_run: bool = True) -> Path:
    """An agent's shell home in ``base/workspace``: a package run's own folder (its
    ``facts.json`` says ``acceptance`` ``package``, where QA's shell is), or a builder's
    workspace clone (no facts)."""
    home = base / "workspace" / workspace.OWN / "dsh-home"
    home.mkdir(parents=True)
    if package_run:
        (base / "workspace" / "facts.json").write_text(json.dumps({"acceptance": "package"}))
    return home


# ── an agent's shell ──────────────────────────────────────────────────────────

def test_a_workspace_home_is_a_tool_shell_and_no_other_home_is(tmp_path):
    tool = _tool_home(tmp_path)
    assert tool == workspace.tool_dsh_home(tmp_path / "workspace")
    assert workspace.in_tool_shell({"DSH_HOME": str(tool)})
    assert not workspace.in_tool_shell({"DSH_HOME": str(tmp_path / ".dsh")})
    assert not workspace.in_tool_shell({})
    confined = tmp_path / "run" / run_confine.AGENT / "dsh-home"
    confined.mkdir(parents=True)
    assert not workspace.in_tool_shell({"DSH_HOME": str(confined)})
    # A nested command told only the model home is in the shell too.
    assert workspace.in_tool_shell({"DSH_HOME": str(tmp_path / ".dsh"),
                                    "REFACTORY_MODEL_DSH_HOME": str(tool)})


def _refusal_checks(done: subprocess.CompletedProcess[str], line: str) -> None:
    assert done.returncode != 0
    assert done.stderr.strip() == line, done.stderr
    assert "dsh plugin" not in done.stderr and "profiles" not in done.stderr
    assert "does not exist" not in done.stderr and "Traceback" not in done.stderr


@pytest.mark.parametrize("command", [
    ["-m", "refactory_dsh.cli", "run", f"{NAME}/count", "--knob", "input_dir=in"],
    ["-c", "from refactory_dsh import sandbox; sandbox.smoke('plate_pkg/count', 'w')"],
], ids=["refactory-run", "sandbox-smoke"])
@pytest.mark.parametrize("package_run", [True, False], ids=["package-qa", "other-shell"])
def test_a_mode_run_in_an_agents_shell_refuses_with_one_plain_line(tmp_path, command,
                                                                    package_run):
    """`refactory run` and a direct `sandbox.smoke`, as QA called them in c2_g1 and
    d1_w19a: one line, no profile path, no command that makes a profile; only a package
    run's QA is told about `qa-cases/`, any other shell (a builder's) is not."""
    env = {**os.environ, "DSH_HOME": str(_tool_home(tmp_path, package_run=package_run)),
           "PYTHONPATH": str(REFACTORY)}
    env.pop("REFACTORY_MODEL_DSH_HOME", None)
    done = subprocess.run([sys.executable, *command], cwd=tmp_path / "workspace", env=env,
                          capture_output=True, text=True, timeout=120)
    _refusal_checks(done, workspace.TOOL_SHELL_REFUSAL if package_run
                    else workspace.TOOL_SHELL_REFUSAL_ANY)
    assert ("qa-cases" in done.stderr) is package_run


def test_the_profile_requirement_names_no_profile_in_an_agents_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_HOME", str(_tool_home(tmp_path, package_run=False)))
    said = dsh_profile.requirement()
    assert said == workspace.TOOL_SHELL_REFUSAL_ANY
    with pytest.raises(dsh_profile.ProfileError) as raised:
        dsh_profile.require()
    assert "dsh plugin" not in str(raised.value) and "profiles" not in str(raised.value)


# ── QA's case folders ─────────────────────────────────────────────────────────

def _case(run: Path, name: str, knobs: dict | None = None, files: dict | None = None) -> Path:
    folder = run / qa_cases.FOLDER / name
    for rel, text in (files if files is not None else {"input/plates/p1.csv": "well,value\n"}).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    (folder / "case.json").write_text(json.dumps({
        "id": name, "knobs": knobs if knobs is not None else {"input_dir": "input/plates"},
        "expect": "one row per plate"}))
    return folder


def _loaded(run: Path, *, since: float = 0.0) -> list[dict]:
    return qa_cases.load(qa_cases.snapshot(run, run.parent / "platform-copy", since=since))


def test_cases_load_from_the_platforms_copy_with_their_inputs_made_absolute(tmp_path):
    run = tmp_path / "run"
    _case(run, "readme", {"input_dir": "input/plates", "limit": 3})
    [case] = _loaded(run)
    copy = (tmp_path / "platform-copy" / "readme").resolve()
    assert case["name"] == "readme" and case["expect"] == "one row per plate"
    assert case["knobs"] == {"input_dir": str(copy / "input" / "plates"), "limit": "3"}
    assert (copy / "input" / "plates" / "p1.csv").read_text() == "well,value\n"


def test_a_third_case_is_refused(tmp_path):
    for name in ("one", "two", "three"):
        _case(tmp_path / "run", name)
    with pytest.raises(qa_cases.CaseError, match="at most 2"):
        _loaded(tmp_path / "run")


@pytest.mark.parametrize("value", ["/etc", "../../plates", "input/../../x", "~/.dsh"])
def test_a_knob_outside_the_cases_input_is_refused(tmp_path, value):
    _case(tmp_path / "run", "out", {"input_dir": value})
    with pytest.raises(qa_cases.CaseError, match="input"):
        _loaded(tmp_path / "run")


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_a_link_in_a_case_is_refused_wherever_it_points(tmp_path, where):
    folder = _case(tmp_path / "run", "linked")
    target = folder / "input" / "plates" / "p1.csv" if where == "inside" else tmp_path / "key"
    target.write_text("secret\n" if where == "outside" else target.read_text())
    (folder / "input" / "plates" / "more.csv").symlink_to(target)
    with pytest.raises(qa_cases.CaseError, match="is a link"):
        _loaded(tmp_path / "run")


def test_a_hard_link_in_a_case_is_refused(tmp_path):
    folder = _case(tmp_path / "run", "hard")
    (tmp_path / "key").write_text("secret\n")
    os.link(tmp_path / "key", folder / "input" / "plates" / "key.csv")
    with pytest.raises(qa_cases.CaseError, match="hard link"):
        _loaded(tmp_path / "run")


def test_a_file_swapped_between_listing_and_copying_is_refused(tmp_path, monkeypatch):
    """The copy opens each file without following a link and checks it is the file it
    listed: one replaced in between (here by another plain file) is refused."""
    folder = _case(tmp_path / "run", "raced")
    real_open = os.open

    def swapping_open(path, flags, *args, **kwargs):
        if path == "p1.csv" and kwargs.get("dir_fd") is not None:
            planted = folder / "input" / "plates" / "p1.csv"
            planted.unlink()
            planted.write_text("swapped\n")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(qa_cases.os, "open", swapping_open)
    with pytest.raises(qa_cases.CaseError, match="changed while it was copied"):
        _loaded(tmp_path / "run")


def test_cases_over_the_size_cap_are_refused(tmp_path, monkeypatch):
    _case(tmp_path / "run", "big", files={"input/plates/p1.csv": "x" * 4096})
    monkeypatch.setattr(qa_cases, "SNAPSHOT_MAX_BYTES", 1024)
    with pytest.raises(qa_cases.CaseError, match="more than"):
        _loaded(tmp_path / "run")


def test_a_past_rounds_case_is_not_this_rounds(tmp_path):
    folder = _case(tmp_path / "run", "old")
    os.utime(folder / "case.json", (1000, 1000))
    assert _loaded(tmp_path / "run", since=2000) == []


# ── the check's job ───────────────────────────────────────────────────────────

class _Clock:
    """An injected clock: `sleep` moves it on, and nothing really waits."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _ctx(tmp_path: Path, **facts) -> nn.RunContext:
    return nn.RunContext(tmp_path / "run", facts=facts, knobs={"smoke_timeout_s": 120})


@pytest.fixture
def shielded(monkeypatch):
    """The shield is there, and no mode runs other than through `run_adversarial`."""
    monkeypatch.setattr(run_confine, "shield_unavailable", lambda route, root=None: "")
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})

    def no_other_runner(*args, **kwargs):
        raise AssertionError("a mode ran outside run_adversarial")

    monkeypatch.setattr(sandbox, "smoke", no_other_runner)
    monkeypatch.setattr(create_ops, "smoke", no_other_runner)


def _job(ctx, clock: _Clock, **kwargs):
    return qa_cases.run(ctx, project=None, guard=ctx.workdir / "g", identifier=f"{NAME}/count",
                        described=None, agent_nodes=[], clock=clock, sleep=clock.sleep,
                        **kwargs)


def test_qas_report_without_ready_ends_the_wait_at_once(tmp_path, shielded):
    ctx = _ctx(tmp_path)
    ctx.write_text(qa_cases.REPORT, "# QA\n")
    clock = _Clock()
    receipt = _job(ctx, clock)
    assert receipt["status"] == "none" and "without" in receipt["reason"]
    assert clock.slept == [] and ctx.read_json(qa_cases.RECEIPT) == receipt


def test_no_ready_within_the_cap_is_none(tmp_path, shielded):
    ctx = _ctx(tmp_path)
    clock = _Clock()
    receipt = _job(ctx, clock)
    assert receipt["status"] == "none"
    assert f"{qa_cases.QA_CASES_WAIT_S} s" in receipt["reason"]
    assert clock.now >= qa_cases.QA_CASES_WAIT_S and len(clock.slept) > 1


def test_a_fix_round_with_no_qa_item_waits_for_nothing(tmp_path, shielded):
    ctx = _ctx(tmp_path, fix_round=True, fix_for_qa_director="")
    clock = _Clock()
    assert _job(ctx, clock)["status"] == "none" and clock.slept == []


def _fake_runs(given: list, *, ok: bool = True, read: dict | None = None):
    """`create_ops.run_adversarial` as QA's job calls it: each case "runs" in a folder of
    its own, and the knob file it would read is read here (``read``)."""
    def run_adversarial(ctx_, **kwargs):
        given.append(kwargs)
        planned, outcomes, results = [], [], []
        for number, case in enumerate(kwargs["cases"]):
            workdir = Path(kwargs["output_root"]) / f"r{number}"
            (workdir / run_confine.RECORD).parent.mkdir(parents=True)
            (workdir / run_confine.RECORD).write_text("{}")
            if read is not None:
                folder = Path(case["knobs"]["input_dir"])
                read[case["name"]] = {f.name: f.read_text() for f in sorted(folder.iterdir())}
            result = (sandbox.SandboxResult(ok=True, payload={"exit_ok": True, "score": 1.0})
                      if ok else sandbox.SandboxResult(
                          ok=False, returncode=1, stderr="KeyError: 'plates'",
                          payload={"exit_ok": False, "error": "KeyError: 'plates'"}))
            planned.append({"case": case, "workdir": workdir})
            outcomes.append({"result": result, "written": []})
            results.append({"name": case["name"], "mode": f"{NAME}/count",
                            "workdir": str(workdir), "elapsed_s": 2.0})
        return {"planned": planned, "outcomes": outcomes, "results": results}
    return run_adversarial


def _ready(ctx) -> None:
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")


def test_ready_cases_run_through_run_adversarial_from_the_platforms_copy(tmp_path, shielded,
                                                                          monkeypatch):
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    _ready(ctx)
    given: list = []
    monkeypatch.setattr(create_ops, "run_adversarial", _fake_runs(given))
    receipt = _job(ctx, _Clock())
    [call] = given
    assert call["output_root"] == ctx.workdir / qa_cases.RUNS
    assert call["receipt_name"] == qa_cases.RECEIPT and call["check_input"] is False
    assert call["guard"] == ctx.workdir / "g" / "qa"
    assert [case["name"] for case in call["cases"]] == ["readme"]
    # The runs read the platform's copy, outside the run directory, kept out of the
    # person's input guard, and gone once they are done.
    copy = Path(call["own_inputs"])
    assert not copy.resolve().is_relative_to(ctx.workdir.resolve()) and not copy.exists()
    assert Path(call["cases"][0]["knobs"]["input_dir"]).is_relative_to(copy)
    assert receipt["status"] == "ran"
    [row] = receipt["cases"]
    assert row["status"] == "ran" and row["ok"] is True and row["confined"] is True
    assert row["folder"] == str(ctx.workdir / qa_cases.RUNS / "r0")


def test_a_case_swapped_for_a_link_after_ready_runs_as_it_was(tmp_path, shielded, monkeypatch):
    """The reviewer's probe (#970): once the receipt says ``running``, QA swaps its input
    for a link to a file outside (a key, say). The run reads the platform's copy, taken
    before, so the key never reaches the run's input."""
    ctx = _ctx(tmp_path)
    folder = _case(ctx.workdir, "readme")
    _ready(ctx)
    key = tmp_path / "protected-key"
    key.write_text("SECRET-VALUE\n")
    write = qa_cases._write

    def swap_when_running(ctx_, receipt):
        if receipt.get("status") == "running":
            planted = folder / "input" / "plates" / "p1.csv"
            planted.unlink()
            planted.symlink_to(key)
        return write(ctx_, receipt)

    monkeypatch.setattr(qa_cases, "_write", swap_when_running)
    read: dict = {}
    monkeypatch.setattr(create_ops, "run_adversarial", _fake_runs([], read=read))
    assert _job(ctx, _Clock())["status"] == "ran"
    assert (folder / "input" / "plates" / "p1.csv").is_symlink()  # the swap happened
    assert read == {"readme": {"p1.csv": "well,value\n"}}


def test_a_live_run_that_failed_is_recorded_and_goes_back_through_the_judge(
        tmp_path, shielded, monkeypatch):
    """A genuine failure of the built mode on QA's own input (ok false) is a finding QA
    reports and the judge sends back: never a stop, never a pass."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    _ready(ctx)
    monkeypatch.setattr(create_ops, "run_adversarial", _fake_runs([], ok=False))
    receipt = _job(ctx, _Clock())
    [row] = receipt["cases"]
    assert (receipt["status"], row["status"], row["ok"]) == ("ran", "ran", False)
    assert "KeyError" in row["error"]
    finding = f"BLOCKING: ops.py: the README command fails on QA's case readme: {row['error']}"
    judged = _judged(tmp_path / "judged", f"# QA\n{finding}\n", overwatch_judgment(
        "redo", must_fix=[{"what": f"QA's live run readme failed: {row['error']}",
                           "where": "ops.py", "severity": "high"}]))
    verdict = design_ops.gate_judges(judged)
    assert verdict == "reloop" and "QA's live run readme failed" in verdict.reason


@pytest.mark.parametrize("raised", ["copy", "reach"])
def test_a_live_run_writing_its_input_copy_or_reaching_out_goes_back(tmp_path, shielded,
                                                                    monkeypatch, raised):
    """As for every other run of the check: re-raised, not recorded as advice."""
    from refactory_dsh import input_guard, reach_scan

    error = (input_guard.InputCopyChanged(["added: knob-input_dir/x"]) if raised == "copy"
             else reach_scan.ReachedOutside(["/home/someone/.ssh"]))

    def run_adversarial(*args, **kwargs):
        raise error

    monkeypatch.setattr(create_ops, "run_adversarial", run_adversarial)
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    _ready(ctx)
    with pytest.raises(type(error)):
        _job(ctx, _Clock())


def test_without_the_shield_nothing_runs_and_the_receipt_says_refused(tmp_path, shielded,
                                                                       monkeypatch):
    monkeypatch.setattr(run_confine, "shield_unavailable",
                        lambda route, root=None: "no bubblewrap and no Landlock here")
    monkeypatch.setattr(create_ops, "run_adversarial",
                        lambda *a, **k: pytest.fail("a QA case ran without the shield"))
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")
    from refactory_dsh import target_guard

    warned: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)
    receipt = _job(ctx, _Clock())
    assert receipt["status"] == "refused" and receipt["cases"] == []
    assert "no bubblewrap and no Landlock here" in receipt["reason"]
    # Said to the person too, at once: C62 skipped is never silent.
    assert any("QA's live runs did not happen" in line for line in warned), warned


def test_a_refused_live_run_is_on_the_pull_request(tmp_path):
    """C62 skipped is never silent: the judge passed, the run goes on, and the gate lists
    QA's live run that did not happen, from the platform's receipt."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\nran what I could\n", overwatch_judgment("pass"))
    ctx.write_json(qa_cases.RECEIPT, {"status": "refused", "cases": [],
                                      "reason": "nothing ran: no shield here"})
    assert design_ops.gate_judges(ctx) == "proceed"
    gate = ctx.read_text("reviews/qa-gate.txt")
    assert "QA's live run did not happen (qa-live-runs.json: refused: nothing ran" in gate


# ── in the package check, on a real package ──────────────────────────────────

def _qa_wrote(ctx: nn.RunContext, plates_dir: Path) -> None:
    files = {f"input/plates/{path.name}": path.read_text() for path in plates_dir.iterdir()}
    _case(ctx.workdir, "readme", {"input_dir": "input/plates"}, files)
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")


def test_beside_the_reviews_qas_case_runs_the_built_mode_behind_the_shield(
        tmp_path, project, plates, monkeypatch):  # noqa: F811 - fixtures
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _qa_wrote(ctx, plates)
    # Whatever this machine's shield, the job is asked as the run asks it; the record of
    # the run's confinement is the sandbox's own.
    monkeypatch.setattr(run_confine, "shield_unavailable", lambda route, root=None: "")
    result = package_check.check(ctx, attempt="a1", beside_reviews=True)
    assert result.ok, result.stdout
    receipt = ctx.read_json(qa_cases.RECEIPT)
    assert receipt["status"] == "ran", receipt
    [row] = receipt["cases"]
    assert row["status"] == "ran" and row["ok"] is True, row
    folder = Path(row["folder"])
    assert folder.is_relative_to(ctx.workdir / qa_cases.RUNS)
    assert (folder / run_confine.RECORD).is_file() and row["confined"] is True
    guard = Path(result.payload["view"]).parent / "a1.guard"
    assert (guard / "qa").is_dir()


@pytest.mark.parametrize(("attempt", "beside"), [("a1" + package_check.SELF_CHECK, True),
                                                  ("a1", False)])
def test_no_qa_job_in_a_self_check_or_a_check_not_beside_the_reviews(
        tmp_path, project, plates, monkeypatch, attempt, beside):  # noqa: F811 - fixtures
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _qa_wrote(ctx, plates)
    monkeypatch.setattr(qa_cases, "run", lambda *a, **k: pytest.fail("QA's job ran"))
    result = package_check.check(ctx, attempt=attempt, beside_reviews=beside)
    assert result.ok, result.stdout
    assert not ctx.exists(qa_cases.RECEIPT)


# ── the prompts ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", [CreateMode, EditMode])
def test_a_packages_qa_writes_cases_and_never_runs_the_mode_itself(mode):
    graph = mode().build()
    qa = graph.nodes["qa_director"].prompt_template
    assert "qa-cases/<id>/case.json" in qa and "qa-cases/ready" in qa
    assert "Do not call `refactory run` or `sandbox.smoke`" in qa
    assert "run the built pipeline end to end at least once yourself" not in qa
    fix_round = qa.split("{% if fix_round %}")[1].split("{% endif %}{% else %}")[0]
    assert "qa-cases/ready" in fix_round
    review = graph.nodes["code_reviewer"].prompt_template
    assert "run it exactly as the README gives it" not in review
    assert "is not yours to run or re-check" in review and "sample_knobs" not in review
    assert "qa-live-runs.json" in graph.nodes["overwatch"].prompt_template
    assert "QA's live run did not happen" in graph.nodes["overwatch"].prompt_template
    assert "qa-live-runs.json" in graph.nodes["check"].writes


def test_designs_reviewers_keep_their_own_live_run():
    graph = DesignMode().build()
    assert "qa-cases" not in graph.nodes["qa_director"].prompt_template
    assert "run it exactly as the README gives it" in graph.nodes["code_reviewer"].prompt_template
    assert "qa-live-runs.json" not in graph.nodes["overwatch"].prompt_template


# ── an UNAVAILABLE from refactory's own runner never halts the run (d1_g1_1209_1710) ──

#: QA's report in d1_g1_1209_1710, which halted the run at gate_judges, as it was written.
D1_G1_UNAVAILABLE = (
    "UNAVAILABLE: DSH graph profile — the `refactory run` command and `sandbox.smoke()` both "
    "fail with `ProfileError: the DSH profile 'graph' does not exist`. The two beyond-smoke "
    "end-to-end runs required by the review protocol could not be performed. To unblock: "
    "create the graph profile with `dsh plugin --profile graph add <bundle>/graph` in the "
    "canary DSH home at `/tmp/create-rg/canary-dsh-home`.")
D1_G1_FINDING = ("BLOCKING: mode.py: the `target` knob declared on line 33 with `required=True` "
                 "is silently overridden by `**repo_change.knobs()` on line 48")
D1_G1_QA = ("# QA Director Review\n\n## Summary\n\nThe smoke run passes with score 1.0.\n\n"
            + D1_G1_UNAVAILABLE + "\n\n## Findings\n\n" + D1_G1_FINDING + "\n")


def _judged(tmp_path: Path, qa: str, judgment: str) -> nn.RunContext:
    from refactory_dsh import design_ops, judges

    ctx = nn.RunContext(tmp_path / "run", facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text("reviews/qa.md", qa)
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    return ctx


def test_d1_g1s_runner_unavailable_is_said_not_a_halt(tmp_path):
    """The exact d1_g1 shape, with a judge that passed: the run goes on, and the pull
    request says QA's live run did not happen."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, D1_G1_QA, overwatch_judgment("pass"))
    assert design_ops.gate_judges(ctx) == "proceed"
    gate = ctx.read_text("reviews/qa-gate.txt")
    assert "QA's live run did not happen" in gate and "ProfileError" in gate


def test_d1_g1s_mode_finding_still_goes_back_and_no_blocking_item_is_dropped(tmp_path):
    """QA's finding about the mode stays a send-back, and a judge's blocking item is never
    dropped, the runner's UNAVAILABLE in its must-fix list included."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    judgment = overwatch_judgment("redo", must_fix=[
        {"what": "the target knob is not required", "where": "mode.py", "severity": "high"},
        {"what": D1_G1_UNAVAILABLE, "severity": "high"}])
    ctx = _judged(tmp_path, D1_G1_QA, judgment)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop", verdict
    assert "the target knob is not required" in verdict.reason
    assert "ProfileError: the DSH profile" in verdict.reason


#: The reviewer's probes (#970): an UNAVAILABLE that mentions a live run but is not the
#: runner's own text is a real failure, never "our runner was unavailable".
DEPENDENCY_401 = ("UNAVAILABLE: the ChemSpider API key (CHEMSPIDER_KEY) - the mode needs it; "
                  "my case in qa-live-runs.json failed with 401 Unauthorized. Unblock: set "
                  "CHEMSPIDER_KEY.")


def test_a_review_dependency_line_mentioning_qa_live_runs_still_stops(tmp_path):
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\n" + DEPENDENCY_401 + "\n", overwatch_judgment("pass"))
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: the ChemSpider"):
        design_ops.gate_judges(ctx)


def test_a_judges_live_run_crash_phrased_unavailable_goes_back(tmp_path):
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    judgment = overwatch_judgment("redo", must_fix=[{
        "what": "UNAVAILABLE: refactory run of QA case1 crashed: ModuleNotFoundError: No "
                "module named 'rdkit' (the package does not declare it)",
        "where": "pyproject", "severity": "high"}])
    ctx = _judged(tmp_path, "# QA\ncase1 crashed\n", judgment)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "No module named 'rdkit'" in verdict.reason


def test_an_unavailable_dependency_of_the_artifact_still_stops_the_run(tmp_path):
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "ran what I could\nUNAVAILABLE: no display; run under xvfb\n",
                  overwatch_judgment("pass"))
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: no display"):
        design_ops.gate_judges(ctx)
