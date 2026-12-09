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


def _tool_home(base: Path) -> Path:
    home = base / "workspace" / workspace.OWN / "dsh-home"
    home.mkdir(parents=True)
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


def _refusal_checks(done: subprocess.CompletedProcess[str]) -> None:
    assert done.returncode != 0
    assert done.stderr.strip() == workspace.TOOL_SHELL_REFUSAL, done.stderr
    assert "dsh plugin" not in done.stderr and "profiles" not in done.stderr
    assert "does not exist" not in done.stderr and "Traceback" not in done.stderr


@pytest.mark.parametrize("command", [
    ["-m", "refactory_dsh.cli", "run", f"{NAME}/count", "--knob", "input_dir=in"],
    ["-c", "from refactory_dsh import sandbox; sandbox.smoke('plate_pkg/count', 'w')"],
], ids=["refactory-run", "sandbox-smoke"])
def test_a_mode_run_in_an_agents_shell_refuses_with_one_plain_line(tmp_path, command):
    """`refactory run` and a direct `sandbox.smoke`, as QA called them in c2_g1 and
    d1_w19a: one line, no profile path, no command that makes a profile."""
    env = {**os.environ, "DSH_HOME": str(_tool_home(tmp_path)),
           "PYTHONPATH": str(REFACTORY)}
    env.pop("REFACTORY_MODEL_DSH_HOME", None)
    done = subprocess.run([sys.executable, *command], cwd=tmp_path / "workspace", env=env,
                          capture_output=True, text=True, timeout=120)
    _refusal_checks(done)


def test_the_profile_requirement_names_no_profile_in_an_agents_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_HOME", str(_tool_home(tmp_path)))
    said = dsh_profile.requirement()
    assert said == workspace.TOOL_SHELL_REFUSAL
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


def test_cases_load_with_their_inputs_made_absolute(tmp_path):
    folder = _case(tmp_path, "readme", {"input_dir": "input/plates", "limit": 3})
    [case] = qa_cases.load(tmp_path)
    assert case["name"] == "readme" and case["expect"] == "one row per plate"
    assert case["knobs"] == {"input_dir": str((folder / "input" / "plates").resolve()),
                             "limit": "3"}


def test_a_third_case_is_refused(tmp_path):
    for name in ("one", "two", "three"):
        _case(tmp_path, name)
    with pytest.raises(qa_cases.CaseError, match="at most 2"):
        qa_cases.load(tmp_path)


@pytest.mark.parametrize("value", ["/etc", "../../plates", "input/../../x", "~/.dsh"])
def test_a_knob_outside_the_cases_input_is_refused(tmp_path, value):
    _case(tmp_path, "out", {"input_dir": value})
    with pytest.raises(qa_cases.CaseError, match="input"):
        qa_cases.load(tmp_path)


def test_a_link_out_of_the_case_folder_is_refused(tmp_path):
    folder = _case(tmp_path, "linked")
    secret = tmp_path / "elsewhere"
    secret.mkdir()
    (folder / "input" / "plates" / "more").symlink_to(secret)
    with pytest.raises(qa_cases.CaseError, match="links out"):
        qa_cases.load(tmp_path)


def test_a_past_rounds_case_is_not_this_rounds(tmp_path):
    folder = _case(tmp_path, "old")
    os.utime(folder / "case.json", (1000, 1000))
    assert qa_cases.load(tmp_path, since=2000) == []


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
    assert receipt["status"] == "none" and "300 s" in receipt["reason"]
    assert clock.now >= qa_cases.QA_CASES_WAIT_S and len(clock.slept) > 1


def test_a_fix_round_with_no_qa_item_waits_for_nothing(tmp_path, shielded):
    ctx = _ctx(tmp_path, fix_round=True, fix_for_qa_director="")
    clock = _Clock()
    assert _job(ctx, clock)["status"] == "none" and clock.slept == []


def test_ready_cases_run_through_run_adversarial(tmp_path, shielded, monkeypatch):
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")
    given = []

    def run_adversarial(ctx_, **kwargs):
        given.append(kwargs)
        workdir = Path(kwargs["output_root"]) / "r1"
        (workdir / run_confine.RECORD).parent.mkdir(parents=True)
        (workdir / run_confine.RECORD).write_text("{}")
        result = sandbox.SandboxResult(ok=True, payload={"exit_ok": True, "score": 1.0})
        plan = {"case": kwargs["cases"][0], "workdir": workdir}
        return {"planned": [plan], "outcomes": [{"result": result, "written": []}],
                "results": [{"name": "readme", "mode": f"{NAME}/count",
                             "workdir": str(workdir), "elapsed_s": 2.0}]}

    monkeypatch.setattr(create_ops, "run_adversarial", run_adversarial)
    receipt = _job(ctx, _Clock())
    [call] = given
    assert call["output_root"] == ctx.workdir / qa_cases.RUNS
    assert call["receipt_name"] == qa_cases.RECEIPT and call["check_input"] is False
    assert call["guard"] == ctx.workdir / "g" / "qa"
    assert [case["name"] for case in call["cases"]] == ["readme"]
    assert receipt["status"] == "ran"
    [row] = receipt["cases"]
    assert row["status"] == "ran" and row["ok"] is True and row["confined"] is True
    assert row["folder"] == str(ctx.workdir / qa_cases.RUNS / "r1")


def test_without_the_shield_nothing_runs_and_the_receipt_says_refused(tmp_path, shielded,
                                                                       monkeypatch):
    monkeypatch.setattr(run_confine, "shield_unavailable",
                        lambda route, root=None: "no bubblewrap and no Landlock here")
    monkeypatch.setattr(create_ops, "run_adversarial",
                        lambda *a, **k: pytest.fail("a QA case ran without the shield"))
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")
    receipt = _job(ctx, _Clock())
    assert receipt["status"] == "refused" and receipt["cases"] == []
    assert "no bubblewrap and no Landlock here" in receipt["reason"]


# ── in the package check, on a real package ──────────────────────────────────

def _qa_wrote(ctx: nn.RunContext, plates_dir: Path) -> None:
    files = {f"input/plates/{path.name}": path.read_text() for path in plates_dir.iterdir()}
    _case(ctx.workdir, "readme", {"input_dir": "input/plates"}, files)
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")


def test_beside_the_reviews_qas_case_runs_the_built_mode_behind_the_shield(
        tmp_path, project, plates, monkeypatch):  # noqa: F811 - fixtures
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _qa_wrote(ctx, plates)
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
    assert "`smoke.json`" in review and "Do not run the command" in review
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


def test_d1_g1s_mode_finding_still_goes_back(tmp_path):
    """QA's finding about the mode stays a send-back; the runner's UNAVAILABLE, in the
    judge's must-fix list too, is not sent to the builder."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    judgment = overwatch_judgment("redo", must_fix=[
        {"what": "the target knob is not required", "where": "mode.py", "severity": "high"},
        {"what": D1_G1_UNAVAILABLE}])
    ctx = _judged(tmp_path, D1_G1_QA, judgment)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop", verdict
    assert "the target knob is not required" in verdict.reason
    assert "dsh plugin" not in verdict.reason and "ProfileError" not in verdict.reason


def test_an_unavailable_dependency_of_the_artifact_still_stops_the_run(tmp_path):
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "ran what I could\nUNAVAILABLE: no display; run under xvfb\n",
                  overwatch_judgment("pass"))
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: no display"):
        design_ops.gate_judges(ctx)
