"""Small fix rounds (C51) in whole runs: design on the walker with a scripted model, the
judges' gate and the builder's prompt on the spine node by node, and the builder's session
resumed through each runtime's own dispatch."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from refactory_dsh import design_ops, fix_tier, judges, lowering, nn, workers
from refactory_dsh.design import DesignMode
from refactory_dsh.run import main as runner_main
from tests_support import (DESIGN_DOC_ANSWER, OVERWATCH_JUDGE_MARK, PITFALLS_ANSWER,
                           RESEARCH_ANSWER, VERIFICATION_ANSWER, FakeModel,
                           git_repo, overwatch_judgment, render)

pytestmark = pytest.mark.usefixtures("fake_gh")

NAME = "fixed_tool"
EMIT_MARK = "Write the artifact `"
NARROW_REVIEW = "## A fix round: re-review only these"
IDLE_REVIEW = "No finding of mine was fixed this round."
CODE, QA = "code review: matches the design", "qa: ok"


def _tool(word: str) -> str:
    return render({"tool.py": f"print({word!r})\n"})


def _round(emission: str, *, overwatch: str | None = None) -> list[str]:
    return [emission, CODE, QA, VERIFICATION_ANSWER,
            *([overwatch] if overwatch else [])]


def _design(tmp_path: Path, *rounds: list[str], **knobs: int):
    repo = git_repo(tmp_path / "repo")
    model = FakeModel([RESEARCH_ANSWER, "one plan",
                       DESIGN_DOC_ANSWER, *(answer for one in rounds for answer in one)])
    mode = DesignMode()
    state = mode.state_dict()
    for key, value in {"fix_rounds": 3, **knobs}.items():
        state["knobs"][key]["value"] = value
    mode.load_state_dict(state)
    run = tmp_path / "run"
    result = mode.run(run, model=model, verdicts={"gate_strategy": "proceed"},
                      task={"name": NAME, "brief": "a tool that prints built",
                            "check": "python tool.py", "target": str(repo)})
    return result, model, run


def _asked(model: FakeModel, mark: str) -> list[str]:
    return [prompt for prompt in model.prompts if mark in prompt]


DEFECT = {"source": "code_reviewer", "where": "tool.py:1", "what": "prints the wrong word",
          "why": "the brief asks for built", "kind": "defect", "severity": "high"}
UNBUILT = {**DEFECT, "kind": "ask", "what": "the --quiet flag the brief asks for is not built"}


def test_an_exact_send_back_is_a_fix_round_with_narrow_reviews_and_judges(tmp_path):
    """The overwatch sends back one exact defect: the builder's next session is the short fix
    prompt, the code reviewer that raised it re-reviews only it, the other reviewer writes
    one line, the verifier stands down, the check runs in full, and the overwatch confirms
    the item. One review attempt is spent, as for any send-back."""
    result, model, run = _design(
        tmp_path, _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[DEFECT])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass")))
    assert result.exit_ok, result.error
    full = _asked(model, EMIT_MARK)
    fixes = _asked(model, fix_tier.FIX_MARK)
    assert len(full) == 1 and len(fixes) == 1
    assert "[code_reviewer] tool.py:1: prints the wrong word" in fixes[0]
    # The template's part, past the execution block every session gets: short, and none of
    # the full prompt's sections.
    body = fixes[0][fixes[0].index("## A fix to the attempt you built"):]
    assert len(body.encode()) < 2048 and "## Your workspace" not in body
    narrow = _asked(model, NARROW_REVIEW)
    assert len(narrow) == 1 and "prints the wrong word" in narrow[0]
    assert len(_asked(model, IDLE_REVIEW)) == 1
    assert len(_asked(model, "A fix round: nothing for you to do.")) == 1
    last = _asked(model, OVERWATCH_JUDGE_MARK)[-1]
    assert "## A fix round" in last and "prints the wrong word" in last
    assert result.facts["review_attempts_used"] == 1 and result.facts["finish_rounds"] == 1
    # The round passed: nothing is narrowed any more.
    assert not any(result.facts.get(name) for name in fix_tier.FACTS)


def test_a_design_level_send_back_is_a_full_round(tmp_path):
    result, model, _ = _design(
        tmp_path, _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[UNBUILT])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass")))
    assert result.exit_ok, result.error
    assert len(_asked(model, EMIT_MARK)) == 2 and not _asked(model, fix_tier.FIX_MARK)
    assert not _asked(model, NARROW_REVIEW)


def test_a_fix_round_sent_back_with_new_finding_continues(tmp_path):
    """When the second round introduces a different finding (progress), a third round runs."""
    other_defect = {**DEFECT, "where": "tool.py:5", "what": "also prints the wrong greeting"}
    result, model, _ = _design(
        tmp_path, _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[DEFECT])),
        _round(_tool("bilt!"), overwatch=overwatch_judgment("redo", must_fix=[other_defect])),
        _round(_tool("built"), overwatch=overwatch_judgment("pass")))
    assert result.exit_ok, result.error
    prompts = [prompt for prompt in model.prompts
               if EMIT_MARK in prompt or fix_tier.FIX_MARK in prompt]
    assert [fix_tier.FIX_MARK in prompt for prompt in prompts] == [False, True, False]
    assert result.facts["review_attempts_used"] == 2


def test_same_finding_twice_stops_as_no_progress(tmp_path):
    """The same finding sent back twice with no change is 'no progress': the run drafts."""
    result, model, _ = _design(
        tmp_path, _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[DEFECT])),
        _round(_tool("bilt!"), overwatch=overwatch_judgment("redo", must_fix=[DEFECT])))
    assert result.exit_ok, result.error
    assert isinstance(result.facts.get("draft_delivery"), dict)
    reason = result.facts["draft_delivery"]["reason"]
    assert "no progress" in reason


def test_the_fix_round_counts_against_fix_rounds(tmp_path):
    """With one fix round, a narrow round spends it; the round after is a draft."""
    result, model, _ = _design(
        tmp_path, _round(_tool("bilt"), overwatch=overwatch_judgment("redo", must_fix=[DEFECT])),
        _round(_tool("bilt!"), overwatch=overwatch_judgment("redo", must_fix=[DEFECT])),
        fix_rounds=1)
    assert result.exit_ok, result.error
    assert len(_asked(model, fix_tier.FIX_MARK)) == 1
    assert result.facts["finish_rounds"] == 1
    assert result.facts["draft_delivery"]["reason"].startswith("fix round budget spent")


# ── on the spine, node by node ──────────────────────────────────────────────────

def _on_the_spine(run: Path, monkeypatch, node: str, kind: str) -> tuple[int, str]:
    monkeypatch.setenv("REFACTORY_WORKDIR", str(run))
    monkeypatch.setenv("DSH_WORKFLOW_NODE", json.dumps({"id": node, "type": kind}))
    monkeypatch.setenv("REFACTORY_KNOBS", json.dumps({"review_attempts": 3, "check_attempts": 3,
                                                      "fix_rounds": 3}))
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    code = runner_main([f"{design_ops.__name__}:{node}", "--node", node])
    monkeypatch.undo()
    return code, out.getvalue() + err.getvalue()


def test_the_judges_gate_sets_the_fix_round_and_the_builder_renders_it_on_the_spine(
        tmp_path, monkeypatch):
    """gate_judges, its own process as the spine runs it, reads both verdicts, sends the
    exact item back as a fix round and writes its facts to facts.json; emit's lowered
    prompt, rendered from those facts, is the fix prompt."""
    from refactory_dsh import worktree

    repo = git_repo(tmp_path / "repo")
    run = tmp_path / "run"
    worktree.create(repo, "HEAD", "abcdef123123", run)
    (Path(worktree.recorded(run).path) / "tool.py").write_text("print('bilt')\n")
    lowering.write_declarations(DesignMode().state_dict(), run)
    (run / "facts.json").write_text(json.dumps({"name": NAME, "brief": "a tool", "check": "true",
                                                "commit": "c0ffee"}))
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text("ran it\n")
    (run / judges.OVERWATCH_VERDICT).write_text(overwatch_judgment("redo", must_fix=[DEFECT]))
    from refactory_dsh import authoring_evidence

    monkeypatch.setattr(authoring_evidence, "current_problems", lambda ctx, workers: [])
    code, out = _on_the_spine(run, monkeypatch, "gate_judges", "gate")
    assert code == 0, out
    assert out.split()[-1] == "reloop" and "A fix round: 1 exact item(s) in 1 file(s)." in out
    facts = json.loads((run / "facts.json").read_text())
    assert facts["fix_round"] == "review" and facts["fix_base"] == "c0ffee"
    assert "prints the wrong word" in facts["fix_now"] and facts["fix_files"] == "tool.py"
    emit = lowering.to_workflow(DesignMode().state_dict()).nodes["emit"]
    rendered = nn.executor.render(emit.prompt_template, nn.RunContext(run, facts=facts))
    assert fix_tier.FIX_MARK in rendered and EMIT_MARK not in rendered


# ── the builder's session, resumed through each runtime's dispatch ──────────────

def _earlier_emit(run: Path) -> None:
    receipt = run / ".refactory" / "workers" / "worker-earlier.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"node_id": "emit", "state": "completed",
                                   "finished": "2026-11-30T10:00:00",
                                   "runtime_session_id": "session-built"}))
    (workers.session_store(receipt) / "sessions" / "--emit--" / "session-built").mkdir(parents=True)


def _capture(monkeypatch) -> list[list[str]]:
    import subprocess

    from refactory_dsh.model import DshModelClient

    seen: list[list[str]] = []

    def run(self, cmd, run_dir, stop_at=None, budget_s=None, task=None, target_workdir=None):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "fixed", "")
    monkeypatch.setattr(DshModelClient, "_run_completion", run)
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)
    return seen


def test_the_walker_resumes_the_builders_session_for_a_fix(tmp_path, monkeypatch):
    from refactory_dsh.model import DshModelClient

    seen = _capture(monkeypatch)
    run = tmp_path / "run"
    _earlier_emit(run)
    graph = nn.Graph()
    graph.add(nn.Node("emit", "agent", prompt_template="{{fix_now}}", writes=("emit.txt",)))
    result = nn.execute(graph, run, facts={"fix_now": "- fix it", "resume_session_of": "emit"},
                        model=DshModelClient(provider="p", model="m"))
    assert result.exit_ok, result.error
    [cmd] = seen
    assert cmd[cmd.index("--session-id") + 1] == "session-built"


def test_the_spines_worker_resumes_the_builders_session_for_a_fix(tmp_path, monkeypatch):
    import shlex

    from refactory_dsh.model import DshModelClient
    from refactory_dsh.worker_node import execute

    seen = _capture(monkeypatch)
    monkeypatch.setenv("REFACTORY_WORKER_BACKEND", "dsh")
    run = tmp_path / "run"
    run.mkdir()
    graph = nn.Graph()
    graph.add(nn.Node("emit", "agent", prompt_template="{{fix_now}}", writes=("emit.txt",)))
    state = {"graph": graph.to_state(), "knobs": {}}
    lowering.write_declarations(state, run)
    lowered = workers.lower_workflow(lowering.to_workflow(state), run,
                                     DshModelClient(provider="p", model="m",
                                                    python_bin=Path(sys.executable).parent).context(),
                                     lowering.node_declarations(state))
    spec = json.loads(Path(shlex.split(lowered.nodes["emit"].dispatch_command)[-1]).read_text())
    (run / "facts.json").write_text(json.dumps({"fix_now": "- fix it", "resume_session_of": "emit"}))
    _earlier_emit(run)
    monkeypatch.setenv("DSH_WORKFLOW_NODE", json.dumps({"id": "emit", "type": "AgentNode"}))
    receipt = execute(spec, run)
    assert receipt["status"] == "delivered", receipt
    [cmd] = seen
    assert cmd[cmd.index("--session-id") + 1] == "session-built"


def test_a_create_run_takes_a_fix_round_too(tmp_path, monkeypatch):
    """Create mode, on the walker, with a package's acceptance: an exact defect in the
    package goes back as a fix round. The builder gets the fix prompt; in that round the
    self-check is the package's structure only, and the whole package check (the smoke
    included) runs beside the narrow reviews and stays binding; the package installs."""
    from refactory_dsh import create as create_module, registry
    from refactory_dsh.create import CreateConfig
    from tests_support import (DESIGN_ANSWER, OVERWATCH_PASS, PERSPECTIVES_ANSWER,
                               good_files, strategy_answer)

    name = "fixed_pkg"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    files = good_files(name)
    fixed = {"ops.py": files["ops.py"] + "\n# the wrong word, fixed\n"}
    defect = {**DEFECT, "where": "ops.py:1", "what": "reports the wrong word"}
    reviews = ["code review: it matches the design",
               "qa: every criterion holds", VERIFICATION_ANSWER]
    model = FakeModel([RESEARCH_ANSWER, PERSPECTIVES_ANSWER, strategy_answer(name), DESIGN_ANSWER,
                       render(files), *reviews, overwatch_judgment("redo", must_fix=[defect]),
                       render(fixed), *reviews, OVERWATCH_PASS])
    create_module.create(CreateConfig(name=name, brief="count to a target",
                                      workdir=tmp_path / "run",
                                      verdicts={"gate_strategy": "proceed"}, single_shot=True),
                         client=model)
    run = tmp_path / "run"
    fixes = _asked(model, fix_tier.FIX_MARK)
    assert len(fixes) == 1 and "reports the wrong word" in fixes[0]
    assert len(_asked(model, "Write the package `")) == 1
    assert len(_asked(model, NARROW_REVIEW)) == 1 and len(_asked(model, IDLE_REVIEW)) == 1
    # The fix round's self-check ran the structure only: the smoke ran beside the reviews.
    checks = [json.loads(line) for line in (run / "self-check-record.jsonl").read_text().splitlines()]
    assert checks[-1].get("stage") == "pass"
    assert checks[-1]["notes"] == [design_ops.FIX_ROUND_STRUCTURE]
    assert design_ops.FIX_ROUND_STRUCTURE not in json.dumps(checks[0])
    # Only the first round's self-check ran the package (its smoke had an input window);
    # the fix round's ran no stage of it.
    assert len(list(run.rglob("*.self.guard"))) == 1
    assert json.loads((run / "smoke.json").read_text())["status"] == "pass"
    installed = registry.workspace_root(project) / name / "ops.py"
    assert installed.read_text().endswith("# the wrong word, fixed\n")


@pytest.mark.parametrize("routed, kept", [("proceed", True), ("reloop", False), ("draft", False)])
def test_a_fix_round_whose_check_fails_goes_back_as_a_full_round(tmp_path, monkeypatch, routed, kept):
    """gate_check keeps a fix round going when the check and reviews pass; any send-back
    or draft from it (the full check failing, asks not built) is a full round."""
    from refactory_dsh.nn import Verdict

    ctx = nn.RunContext(tmp_path, facts=fix_tier.facts_for([DEFECT], base="c0ffee"))
    monkeypatch.setattr(design_ops, "_gate_check", lambda ctx: Verdict(routed))
    design_ops.gate_check(ctx)
    assert bool(ctx.facts["fix_round"]) is kept and bool(ctx.facts["fix_now"]) is kept
