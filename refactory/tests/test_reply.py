"""A person's plain words to a run (`refactory_dsh.reply`): read by one judge, acted on by code.

The judge is scripted here (`Judge`): what is tested is what the code does with each
reading, at the gate the spine asks through (the gate bridge) and from ``refactory steer
"<text>"``, on design's and create's real graphs on the walker. The spine's own run of
the same replies is in `test_reply_runtimes.py`.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from refactory_dsh import reply
from refactory_dsh.reply import Reading, ReplyError

READS = ["delivery.md", "design.md"]
LABELS = ["proceed", "reloop"]


class Judge:
    """The reply judge, scripted: each call answers with the next reading, as JSON."""

    def __init__(self, *answers: dict | str) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def complete(self, prompt: str, **_kwargs) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise AssertionError("the judge was asked more times than scripted")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)


def said(action: str, *corrections: str, confidence: str = "high", mixed: bool = False,
         question: str = "") -> dict:
    return {"action": action, "corrections": list(corrections), "question": question,
            "confidence": confidence, "mixed": mixed, "understood": f"they want {action}"}


@pytest.fixture
def judge(monkeypatch) -> Judge:
    found = Judge()
    monkeypatch.setattr(reply, "_client", lambda _root: found)
    return found


def _gate_run(tmp_path: Path) -> Path:
    from refactory_dsh.steering import Ledger

    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text("# a design\n")
    (run / "delivery.md").write_text("delivery\n")
    Ledger.seed(run, "Build a tool.")
    return run


def _bridge(run: Path, monkeypatch, capsys, **request) -> dict:
    """One call of the gate bridge, as the spine makes it while it asks the question."""
    from refactory_dsh import steering

    body = {"gate": "gate_strategy", "reads": READS, "labels": LABELS, **request}
    body.setdefault("review", steering.Ledger(run).review("gate_strategy", READS))
    monkeypatch.chdir(run)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(body)))
    capsys.readouterr()
    assert steering.main() == 0, capsys.readouterr().err
    return json.loads(capsys.readouterr().out)


def _corrections(run: Path) -> str:
    from refactory_dsh.design_ops import pick_gate_corrections

    class Ctx:
        workdir = run
        facts: dict = {}

        def set_fact(self, name, value):
            self.facts[name] = value

    ctx = Ctx()
    pick_gate_corrections(ctx)
    return ctx.facts["gate_corrections"]


# ── the reading ────────────────────────────────────────────────────────────


def test_a_reading_keeps_the_persons_words_and_never_a_paraphrase():
    place = {"gate": "gate_strategy", "labels": LABELS}
    text = "Looks good, but use Decimal for money."
    kept = reply.parse(json.dumps(said("approve", "use Decimal for money")), text, place)
    assert kept.corrections == ["use Decimal for money"]
    # Reworded by the judge: the whole reply is the correction instead.
    reworded = reply.parse(json.dumps(said("approve", "switch money to the Decimal type")), text, place)
    assert reworded.corrections == [text]
    assert reworded.gate == "gate_strategy" and reworded.labels == LABELS


@pytest.mark.parametrize("answer", ["no json here", json.dumps(said("merge")), ""])
def test_an_unreadable_or_impossible_reading_is_refused(answer):
    with pytest.raises(ReplyError):
        reply.parse(answer, "do something", {})


@pytest.mark.parametrize("action, confidence, mixed, asks", [
    ("approve", "high", False, False),
    ("correct", "high", False, False),
    ("question", "high", False, False),
    ("resume", "high", False, False),
    ("approve", "medium", False, True),
    ("approve", "low", False, True),
    ("approve", "high", True, True),
    ("stop", "high", False, True),
    ("send_back", "high", False, True),
    ("deliver_draft", "high", False, True),
])
def test_it_asks_first_only_when_unsure_mixed_or_costly(action, confidence, mixed, asks):
    reading = Reading(text="x", action=action, confidence=confidence, mixed=mixed)
    assert reading.needs_confirmation() is asks


@pytest.mark.parametrize("reading, line", [
    (Reading(text="t", action="approve", corrections=["use Decimal"]),
     'Understood: approve, with 1 correction ("use Decimal"). Going ahead.'),
    (Reading(text="t", action="approve"), "Understood: approve. Going ahead."),
    (Reading(text="t", action="correct", corrections=["a", "b"]),
     'Understood: 2 corrections ("a", "b"). Going ahead.'),
    (Reading(text="t", action="send_back", corrections=["use a queue"]),
     'Understood: send it back ("use a queue"). Going ahead.'),
    (Reading(text="t", action="stop"), "Understood: pause the run. Going ahead."),
])
def test_the_echo_is_one_plain_line(reading, line):
    text = reply.echo(reading, "Going ahead.")
    assert text == line
    assert "\n" not in text
    for jargon in ("ledger", "reloop", "verdict", "proceed", "gate_"):
        assert jargon not in text.lower()


# ── at the question, as the spine asks it (the gate bridge) ─────────────────


def test_approve_with_a_correction_is_routed_and_the_correction_built(tmp_path, monkeypatch, capsys,
                                                                     judge):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("approve", "use Decimal")]
    result = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"],
                     text="looks good, but use Decimal")
    assert result["status"] == "applied" and result["verdict"] == "proceed"
    assert result["echo"] == 'Understood: approve, with 1 correction ("use Decimal"). Going ahead.'
    # Used at once, as an answer the gate took: never replayed at a later visit.
    assert "consumed: used" in (run / "intent-ledger.md").read_text()
    assert _corrections(run) == "- use Decimal"
    # The judge saw where the run is and the reply as written.
    assert "gate_strategy" in judge.prompts[0] and "looks good, but use Decimal" in judge.prompts[0]


def test_a_costly_reading_waits_for_yes_and_then_sends_the_design_back(tmp_path, monkeypatch,
                                                                       capsys, judge):
    from refactory_dsh.design_ops import _gate_reloop_feedback

    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("send_back", "use a queue instead")]
    held = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"],
                   text="no, use a queue instead")
    assert held["status"] == "pending" and "verdict" not in held
    assert held["echo"].endswith("Do that? (yes/no)")
    assert "verdict" not in (run / "intent-ledger.md").read_text().split("gate-visit")[-1]
    done = _bridge(run, monkeypatch, capsys, action="confirm", review=begun["review"],
                   id=held["id"], yes=True)
    assert done["verdict"] == "reloop" and done["feedback"] == "use a queue instead"
    assert _gate_reloop_feedback(run, "gate_strategy") == "use a queue instead"


def test_a_declined_reading_does_nothing(tmp_path, monkeypatch, capsys, judge):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    before = (run / "intent-ledger.md").read_text()
    judge.answers = [said("send_back", confidence="medium")]
    held = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"], text="hmm redo?")
    done = _bridge(run, monkeypatch, capsys, action="confirm", review=begun["review"],
                   id=held["id"], yes=False)
    assert done["status"] == "declined" and "verdict" not in done
    assert (run / "intent-ledger.md").read_text() == before


def test_a_correction_without_an_approval_is_shown_again_and_built_on_approval(
        tmp_path, monkeypatch, capsys, judge):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("correct", "count in steps of two")]
    noted = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"],
                    text="count in steps of two")
    assert noted["status"] == "applied" and "verdict" not in noted
    assert "still waiting" in noted["echo"]
    # Asked again: the question shows what they corrected so far.
    again = _bridge(run, monkeypatch, capsys, action="begin")
    assert again["noted"] == ["count in steps of two"] and again["verdict"] == ""
    judge.answers = [said("approve")]
    approved = _bridge(run, monkeypatch, capsys, action="read", review=again["review"], text="ok go")
    assert approved["verdict"] == "proceed"
    assert _corrections(run) == "- count in steps of two"


@pytest.mark.parametrize("answer", ["not a reading", RuntimeError("the model is down")])
def test_a_reply_that_cannot_be_read_changes_nothing(tmp_path, monkeypatch, capsys, judge, answer):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    before = (run / "intent-ledger.md").read_text()
    judge.answers = [answer]
    result = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"], text="sure thing")
    assert result["status"] == "refused" and "verdict" not in result
    assert (run / "intent-ledger.md").read_text() == before


def test_deliver_draft_at_the_question_says_nothing_is_built(tmp_path, monkeypatch, capsys, judge):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("deliver_draft")]
    held = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"],
                   text="just give me what you have")
    done = _bridge(run, monkeypatch, capsys, action="confirm", review=begun["review"],
                   id=held["id"], yes=True)
    assert done["status"] == "refused" and "nothing is built yet" in done["echo"]


# ── refactory steer "<text>", on the walker, in design and in create ────────


def _design_stop(tmp_path, monkeypatch):
    from refactory_dsh import design
    from test_walker_gate_core import PRE_GATE, _patch_model
    from tests_support import FakeModel

    run = tmp_path / "run"
    fake = FakeModel(list(PRE_GATE))
    _patch_model(monkeypatch, fake)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--name", "probe_tool", "--brief", "a tool", "--check", "python tool.py",
                        "--no-worktree", "--workdir", str(run)]) == 2
    return run, fake


def _design_finish(run, fake, *, applied: str):
    from refactory_dsh import design
    from test_walker_gate_core import POST_GATE_PROCEED
    from tests_support import DESIGN_DOC_ANSWER

    fake.answers = [DESIGN_DOC_ANSWER, *POST_GATE_PROCEED]
    assert design.main(["--resume", str(run)]) == 0
    prompts = [p for p in fake.prompts if "corrections when approving the design, or since" in p]
    assert len(prompts) == 1 and f"- {applied}" in prompts[0]


def _create_stop(tmp_path, monkeypatch):
    from refactory_dsh import create
    from test_walker_gate_core import _patch_model
    from tests_support import (RESEARCH_ANSWER, FakeModel, strategy_answer)

    run = tmp_path / "run"
    fake = FakeModel([RESEARCH_ANSWER, strategy_answer("looped_pkg")])
    _patch_model(monkeypatch, fake)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    assert create.main(["--name", "looped_pkg", "--brief", "count to a target", "--single",
                        "--workdir", str(run)]) == 2
    return run, fake


def _create_finish(run, fake, *, applied: str):
    from refactory_dsh import create
    from test_create_loop import PASSING_REVIEWS
    from tests_support import DESIGN_ANSWER, OVERWATCH_PASS, good_files, render

    fake.answers = [DESIGN_ANSWER, "a design, corrected", render(good_files("looped_pkg")),
                    *PASSING_REVIEWS, OVERWATCH_PASS]
    assert create.main(["--resume", str(run)]) == 0
    prompts = [p for p in fake.prompts if "corrections when approving the design, or since" in p]
    assert len(prompts) == 1 and f"- {applied}" in prompts[0]
    assert json.loads((run / "facts.json").read_text())["gate_corrections"] == f"- {applied}"


MODES = {"design": (_design_stop, _design_finish), "create": (_create_stop, _create_finish)}


@pytest.mark.parametrize("mode", MODES)
def test_steer_in_words_approves_with_a_correction_on_either_mode(tmp_path, monkeypatch, capsys,
                                                                 judge, mode):
    from refactory_dsh import console

    stop, finish = MODES[mode]
    run, fake = stop(tmp_path, monkeypatch)
    judge.answers = [said("approve", "PROBE use Decimal")]
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "Looks good. PROBE use Decimal, please"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["text"].startswith(f'run {run.name}: Understood: approve, with 1 correction ("PROBE use Decimal"). '
                                  'Going ahead.')
    # A walked run is continued by its own command, which the reply names.
    assert "--resume" in out["text"]
    finish(run, fake, applied="PROBE use Decimal")


@pytest.mark.parametrize("mode", MODES)
def test_steer_in_words_holds_a_costly_reply_until_yes(tmp_path, monkeypatch, capsys, judge, mode):
    from refactory_dsh import console
    from refactory_dsh.design_ops import _gate_reloop_feedback

    stop, _finish = MODES[mode]
    run, _fake = stop(tmp_path, monkeypatch)
    judge.answers = [said("send_back", "PROBE use a queue")]
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "No. PROBE use a queue"]) == 0
    held = json.loads(capsys.readouterr().out)
    assert held["reply"]["status"] == "pending"
    assert f"--confirm {held['reply']['id']}" in held["text"]
    assert "reloop" not in (run / "intent-ledger.md").read_text()
    # A bare yes needs no judge.
    assert console.main(["steer", "--run", str(run), "yes"]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["reply"]["status"] == "applied"
    assert done["text"].startswith(f'run {run.name}: Understood: send it back ("PROBE use a queue"). Redoing it.')
    assert _gate_reloop_feedback(run, "gate_strategy") == "PROBE use a queue"
    assert len(judge.prompts) == 1


def test_steer_infers_the_run_it_is_run_in(tmp_path, monkeypatch, capsys, judge):
    from refactory_dsh import console

    run, _fake = _design_stop(tmp_path, monkeypatch)
    monkeypatch.chdir(run)
    judge.answers = [said("correct", "PROBE use Decimal")]
    capsys.readouterr()
    assert console.main(["steer", "PROBE use Decimal"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run"] == str(run.resolve()) and out["reply"]["action"] == "correct"


def test_steer_with_no_run_and_none_waiting_names_the_flag(tmp_path, monkeypatch, capsys, judge):
    from refactory_dsh import console

    monkeypatch.chdir(tmp_path)
    assert console.main(["steer", "--project", str(tmp_path), "approve"]) != 0
    assert "--run" in capsys.readouterr().out


def test_words_and_flags_together_are_refused(tmp_path, monkeypatch, capsys, judge):
    from refactory_dsh import console

    run = _gate_run(tmp_path)
    assert console.main(["steer", "--run", str(run), "approve", "--verdict",
                         "gate_strategy=proceed"]) != 0
    assert "not both" in capsys.readouterr().out
    assert judge.prompts == []


def test_the_judge_runs_on_the_runs_own_route_with_no_tools(tmp_path, monkeypatch):
    """`_client` builds the judge from the run's recorded route (`run-config.json`), with no
    tools, under its own node id, and keeps its worker receipt out of the run's own
    files: the reading comes back from a stand-in DSH."""
    from tests_support import model_home_with_a_key

    run = _gate_run(tmp_path)
    home = model_home_with_a_key(tmp_path / "dsh-home")
    answer = tmp_path / "answer.json"
    answer.write_text(json.dumps(said("approve", "use Decimal")))
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "dsh"
    fake.write_text(f"#!/bin/sh\necho \"$REFACTORY_WORKER_RECEIPT\" >> {calls}\ncat > /dev/null\ncat {answer}\n")
    fake.chmod(0o755)
    monkeypatch.setenv("DSH_HOME", str(home))
    (run / ".refactory").mkdir()
    (run / ".refactory/run-config.json").write_text(json.dumps({"model_context": {
        "worker_backend": "dsh", "provider": "fakeprov", "model": "fake-model",
        "dsh_cli": str(fake), "dsh_home": str(home)}}))
    reading = reply.judge(run, "looks good, but use Decimal", {"gate": "gate_strategy", "labels": LABELS})
    assert reading.action == "approve" and reading.corrections == ["use Decimal"]
    receipt = Path(calls.read_text().strip())
    assert receipt.is_relative_to(run / reply.JUDGE_DIR)
    record = json.loads(receipt.read_text())
    assert record["node_id"] == reply.JUDGE_NODE and record["requested_tool_policy"] == "none"


# ── between questions (mid-run) ─────────────────────────────────────────────


def _working_run(tmp_path: Path, *, status: str = "executing", nodes=("emit",), facts=None) -> Path:
    run = _gate_run(tmp_path)
    (run / ".refactory").mkdir(exist_ok=True)
    (run / ".refactory/spine-status.json").write_text(json.dumps(
        {"status": status, "nodes": list(nodes), "completed": [], "runtime": "spine"}))
    if facts is not None:
        (run / "facts.json").write_text(json.dumps(facts))
    return run


def test_a_correction_before_the_approval_is_for_every_step_from_now(tmp_path, judge):
    from refactory_dsh.steering import Ledger

    run = _working_run(tmp_path, nodes=("research_director",))
    judge.answers = [said("correct", "keep it in one file")]
    reading = reply.respond(run, "please keep it in one file")
    assert reading.status == "applied"
    assert reading.echo == ('Understood: 1 correction ("keep it in one file"). '
                            "Every step from here works with it.")
    entry = Ledger(run).entries()[-1]
    assert (entry["kind"], entry["text"], entry["source"]) == ("correction", "keep it in one file",
                                                               "user-relayed")


def test_a_correction_after_the_approval_is_built_before_the_next_round(tmp_path, judge):
    from refactory_dsh.design_ops import CORRECTIONS_PICKED, unapplied_corrections
    from refactory_dsh.steering import Ledger

    run = _working_run(tmp_path, nodes=("code_reviewer",))
    ledger = Ledger(run)
    review = ledger.visit("gate_strategy", READS)
    entry = ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    facts = {CORRECTIONS_PICKED: json.dumps({"approval": entry["id"], "keys": []})}
    (run / "facts.json").write_text(json.dumps(facts))
    judge.answers = [said("correct", "use Decimal")]
    reading = reply.respond(run, "oh, and use Decimal")
    assert "goes into the design before the builder's next round" in reading.echo
    assert unapplied_corrections(run, facts) == ["use Decimal"]


def test_an_approval_with_nothing_waiting_is_noted_and_routes_nothing(tmp_path, judge):
    run = _working_run(tmp_path)
    judge.answers = [said("approve")]
    reading = reply.respond(run, "looks great so far")
    assert reading.echo == "Understood: approve. Nothing is waiting for your approval right now; noted."
    assert "verdict" not in (run / "intent-ledger.md").read_text()


def test_a_question_between_questions_records_nothing(tmp_path, judge):
    run = _working_run(tmp_path)
    before = (run / "intent-ledger.md").read_text()
    judge.answers = [said("question", question="how far along is it?")]
    reading = reply.respond(run, "how far along is it?")
    assert reading.echo == 'Understood: a question ("how far along is it?"). The run is working.'
    assert (run / "intent-ledger.md").read_text() == before


def test_a_pause_waits_for_yes_and_then_asks_the_run_to_pause(tmp_path, judge, monkeypatch):
    from refactory_dsh import graph_control

    asked: list[str] = []
    monkeypatch.setattr(graph_control, "request", lambda root, action, **_: asked.append(action) or {
        "action": action, "status": "queued"})
    run = _working_run(tmp_path)
    judge.answers = [said("stop")]
    held = reply.respond(run, "stop for now")
    assert held.status == "pending" and asked == []
    done = reply.respond(run, "yes")
    assert done.status == "applied" and asked == ["pause-now"]
    assert done.echo == ('Understood: pause the run. Paused now: the steps that were running are '
                         'stopped and their work is kept. Say "go on" to carry on.')



def test_a_reopen_after_a_failed_step_does_not_wait_for_a_pause_nobody_applies(tmp_path, monkeypatch):
    """F36: "give me what you have" after a failed gate deadlocked a live run. The failure
    left the status `ready`, which `_reopen` did not count as stopped: it queued `pause-now`
    and waited 300 s for the owner, which applies controls only at the CEO's next step, while
    the CEO waited on this reply. A failure nobody retried runs nothing: the reopen and the
    resume are queued at once. A `ready` run with no failure is still paused first."""
    from refactory_dsh import graph_control, run_state

    asked: list[str] = []
    monkeypatch.setattr(graph_control, "request", lambda root, action, **_: asked.append(action) or {
        "action": action, "status": "queued"})
    monkeypatch.setattr(reply, "_owner_alive", lambda root: True)

    def never(*_args, **_kwargs):
        raise AssertionError("waited for a pause that nothing would apply")
    monkeypatch.setattr(reply, "_wait_paused", never)
    run = _working_run(tmp_path, status="ready", nodes=())
    (run / "graphs").mkdir()
    (run / "graphs/x.graph.json").write_text(json.dumps({"nodes": {"report": {}}, "edges": [
        {"source": "gate_judges", "target": "report", "condition": "draft"}]}))
    status = json.loads((run / ".refactory/spine-status.json").read_text())
    status["last_failure"] = {"node": "gate_judges", "error": "validation unavailable"}
    (run / ".refactory/spine-status.json").write_text(json.dumps(status))
    assert run_state.unretried_failure(run) == {"node": "gate_judges", "error": "validation unavailable"}
    done = reply._reopen(run, {"status": "ready", "walked": False}, "report", lambda: {})
    assert asked == ["reopen", "resume"] and done["reopened"] == "report" and "paused" not in done

    asked.clear()
    del status["last_failure"]
    (run / ".refactory/spine-status.json").write_text(json.dumps(status))
    assert run_state.unretried_failure(run) is None
    with pytest.raises(AssertionError, match="waited for a pause"):
        reply._reopen(run, {"status": "ready", "walked": False}, "report", lambda: {})
    assert asked == ["pause-now"]


# ── the window: said after the design was written, before the question ───────


def test_a_correction_said_after_the_design_was_written_belongs_to_its_question(tmp_path, monkeypatch):
    import os
    from datetime import datetime, timezone

    from refactory_dsh import steering
    from refactory_dsh.design_ops import _gate_reloop_feedback, gate_corrections_due

    run = _gate_run(tmp_path)
    ledger = steering.Ledger(run)
    clock = iter(["2026-11-30T10:00:00+00:00", "2026-11-30T10:00:20+00:00",
                  "2026-11-30T10:00:30+00:00", "2026-11-30T10:00:40+00:00"])
    monkeypatch.setattr(steering, "_now", lambda: next(clock))
    ledger.note("correction", "said while it was drafted")  # 10:00:00
    written = datetime(2026, 11, 30, 10, 0, 10, tzinfo=timezone.utc).timestamp()
    for name in READS:  # the design (and its delivery plan) is written at 10:00:10
        os.utime(run / name, (written, written))
    ledger.note("correction", "use Decimal")  # 10:00:20, before the question is put
    review = ledger.visit("gate_strategy", READS)  # 10:00:30
    assert "written: 2026-11-30T10:00:10+00:00" in (run / "intent-ledger.md").read_text()
    assert reply.noted_at_gate(run, "gate_strategy") == ["use Decimal"]
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)  # 10:00:40
    assert [text for _, text in gate_corrections_due(run)[1]] == ["use Decimal"]
    assert _gate_reloop_feedback(run, "gate_strategy") == ""


def test_a_send_back_takes_what_was_said_after_the_design_was_written(tmp_path, monkeypatch):
    import os
    from datetime import datetime, timezone

    from refactory_dsh import steering
    from refactory_dsh.design_ops import _gate_reloop_feedback

    run = _gate_run(tmp_path)
    ledger = steering.Ledger(run)
    clock = iter(["2026-11-30T10:00:20+00:00", "2026-11-30T10:00:30+00:00",
                  "2026-11-30T10:00:40+00:00"])
    monkeypatch.setattr(steering, "_now", lambda: next(clock))
    written = datetime(2026, 11, 30, 10, 0, 10, tzinfo=timezone.utc).timestamp()
    for name in READS:
        os.utime(run / name, (written, written))
    ledger.note("correction", "the storage is wrong")
    review = ledger.visit("gate_strategy", READS)
    ledger.verdict("gate_strategy", "reloop", review=review, answered=True)
    assert _gate_reloop_feedback(run, "gate_strategy") == "the storage is wrong"


def test_a_note_said_while_another_question_asked_is_that_questions(tmp_path):
    from refactory_dsh.design_ops import gate_corrections_due
    from refactory_dsh.steering import Ledger

    run = _gate_run(tmp_path)
    ledger = Ledger(run)
    ledger.visit("delivery_gate", ["delivery.md"])
    ledger.note("correction", "for the delivery")
    review = ledger.visit("gate_strategy", READS)
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    assert gate_corrections_due(run)[1] == []


def test_steer_takes_words_after_double_dash_as_the_ceo_relays_them(tmp_path, capsys, judge):
    """`wf_steer text` runs `steer --run <run> --source=... --channel=ceo -- <words>`: words
    that start with a dash stay words; the CEO may relay a correction, never decide."""
    from refactory_dsh import console
    from refactory_dsh.steering import Ledger

    run = _working_run(tmp_path)
    judge.answers = [said("correct", "-v output too"), said("approve")]
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "--source=user-relayed", "--channel=ceo", "--",
                         "-v output too"]) == 0
    assert json.loads(capsys.readouterr().out)["reply"]["corrections"] == ["-v output too"]
    assert Ledger(run).entries()[-1]["text"] == "-v output too"
    assert console.main(["steer", "--run", str(run), "--source=ceo", "--", "approve it"]) != 0
    assert "Only the person" in capsys.readouterr().out
    assert "verdict" not in (run / "intent-ledger.md").read_text()



# ── pause now: a stopped step is told what it had done ───────────────────────


def test_a_stopped_step_is_told_once_what_its_workspace_holds(tmp_path):
    import subprocess

    from refactory_dsh import interruption

    run = tmp_path / "run"
    repo = run / ".refactory/workspaces/emit/repo"
    repo.mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / "counter.py").write_text("one\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
    (repo / "counter.py").write_text("one\ntwo\n")
    (repo / "notes.md").write_text("new\n")
    assert interruption.with_notice("THE TASK", run, "emit") == "THE TASK"  # not stopped
    interruption.mark(run, "emit")
    told = interruption.with_notice("THE TASK", run, "emit")
    assert told.startswith("## You were interrupted")
    assert "- counter.py (+1 -0)" in told and "- notes.md (new)" in told
    assert told.endswith("THE TASK")
    # Once: the record went with the notice.
    assert interruption.with_notice("THE TASK", run, "emit") == "THE TASK"


def test_a_stopped_step_without_a_workspace_is_told_the_files_it_wrote(tmp_path):
    from refactory_dsh import interruption

    run = tmp_path / "run"
    run.mkdir()
    (run / "research.md").write_text("half done")
    interruption.mark(run, "research_director")
    told = interruption.notice(run, "research_director", writes=["research.md", "plan.json"])
    assert "- research.md (9 bytes)" in told and "plan.json" not in told


def test_a_paused_workers_delivery_record_does_not_hold_the_resume_back(tmp_path):
    import hashlib

    from refactory_dsh import interruption, recovery

    run = tmp_path / "run"
    pending = run / ".refactory/agent-delivery/pending"
    pending.mkdir(parents=True)
    for node in ("emit", "other"):
        (pending / (hashlib.sha256(node.encode()).hexdigest() + ".json")).write_text("{}")
    interruption.mark(run, "emit")
    assert [path.name for path in recovery._pending_markers(run)] == [
        hashlib.sha256(b"other").hexdigest() + ".json"]


def _paused_mid_build(answers: list, run: Path, builder: str = "Write the package `"):
    """A scripted model whose builder call is where the person's pause lands: the marker
    the pause leaves, then the interrupt the stop sends (`reply._pause` on a walked run)."""
    from tests_support import FakeModel

    class PausedMidBuild(FakeModel):
        paused = False

        def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
            if not PausedMidBuild.paused and builder in prompt:
                from refactory_dsh import interruption

                PausedMidBuild.paused = True
                (run / interruption.PAUSE_REQUESTED).write_text("{}")
                raise KeyboardInterrupt
            return super().complete(prompt, system=system, workdir=workdir, cwd=cwd, env=env,
                                    confine=confine)

    return PausedMidBuild(answers)


def test_on_the_walker_a_pause_stops_the_builder_and_carry_on_tells_it(tmp_path, monkeypatch, capsys):
    """create on the walker: the pause lands while the builder works; the run stops as
    paused (not failed), resumes with no acknowledgement, and the builder is told it was
    interrupted."""
    from refactory_dsh import create
    from test_create_loop import PASSING_REVIEWS
    from test_walker_gate_core import _patch_model
    from tests_support import (DESIGN_ANSWER, OVERWATCH_PASS, RESEARCH_ANSWER,
                               good_files, render, strategy_answer)

    run = tmp_path / "run"
    fake = _paused_mid_build([RESEARCH_ANSWER, strategy_answer("looped_pkg"), DESIGN_ANSWER,
                              render(good_files("looped_pkg")), *PASSING_REVIEWS, OVERWATCH_PASS], run)
    _patch_model(monkeypatch, fake)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    assert create.main(["--name", "looped_pkg", "--brief", "count to a target", "--single",
                        "--workdir", str(run), "--verdict", "gate_strategy=proceed"]) == 2
    status = json.loads((run / ".refactory/spine-status.json").read_text())
    assert status["status"] == "paused" and "paused by the person" in status["error"]
    assert json.loads((run / ".refactory/progress.json").read_text())["outcome"] == "pending"
    assert json.loads((run / ".refactory/interrupted/emit.json").read_text())["node"] == "emit"
    assert create.main(["--resume", str(run)]) == 0
    builders = [p for p in fake.prompts if "Write the package `" in p]
    assert len(builders) == 1 and "## You were interrupted" in builders[0]
    assert not (run / ".refactory/interrupted").exists() or not any((run / ".refactory/interrupted").iterdir())


def test_on_the_walker_a_pause_stops_designs_builder_and_carry_on_tells_it(tmp_path, monkeypatch):
    """The same pause on design mode's walked build loop."""
    from refactory_dsh import design
    from test_walker_gate_core import POST_GATE_PROCEED, PRE_GATE, _patch_model
    from tests_support import DESIGN_DOC_ANSWER

    run = tmp_path / "run"
    builder = "Write the artifact `"
    fake = _paused_mid_build([*PRE_GATE, DESIGN_DOC_ANSWER, *POST_GATE_PROCEED], run, builder)
    _patch_model(monkeypatch, fake)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--name", "probe_tool", "--brief", "a tool", "--check", "python tool.py",
                        "--no-worktree", "--workdir", str(run), "--verdict", "gate_strategy=proceed"]) == 2
    assert json.loads((run / ".refactory/spine-status.json").read_text())["status"] == "paused"
    assert design.main(["--resume", str(run)]) == 0
    builders = [p for p in fake.prompts if builder in p]
    # The first build after the pause is told; it is told once.
    assert "## You were interrupted" in builders[0]
    assert sum("## You were interrupted" in p for p in fake.prompts) == 1


def test_a_bare_interrupt_without_a_pause_marker_crashes_the_walker(tmp_path, monkeypatch):
    """A KeyboardInterrupt without the pause marker is not a pause: it re-raises
    and the run is not recorded as paused."""
    from refactory_dsh import create
    from test_create_loop import PASSING_REVIEWS
    from test_walker_gate_core import _patch_model
    from tests_support import (DESIGN_ANSWER, OVERWATCH_PASS, RESEARCH_ANSWER,
                                good_files, render, strategy_answer)

    run = tmp_path / "run"
    from tests_support import FakeModel

    class InterruptedNoPause(FakeModel):
        hit = False

        def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None, confine=False):
            if not InterruptedNoPause.hit and "Write the package `" in prompt:
                InterruptedNoPause.hit = True
                raise KeyboardInterrupt
            return super().complete(prompt, system=system, workdir=workdir, cwd=cwd, env=env,
                                    confine=confine)

    fake = InterruptedNoPause([RESEARCH_ANSWER, strategy_answer("looped_pkg"), DESIGN_ANSWER,
                                render(good_files("looped_pkg")), *PASSING_REVIEWS, OVERWATCH_PASS])
    _patch_model(monkeypatch, fake)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    with pytest.raises(KeyboardInterrupt):
        create.main(["--name", "looped_pkg", "--brief", "count to a target", "--single",
                      "--workdir", str(run), "--verdict", "gate_strategy=proceed"])
    interrupted_dir = run / ".refactory/interrupted"
    assert not interrupted_dir.exists() or not any(interrupted_dir.iterdir())
    status_path = run / ".refactory/spine-status.json"
    if status_path.exists():
        assert json.loads(status_path.read_text()).get("status") != "paused"


def test_the_run_end_sweep_keeps_a_paused_steps_workspace(tmp_path):
    from refactory_dsh import interruption, workspace

    run = tmp_path / "run"
    for node in ("emit", "verifier"):
        (run / workspace.ROOT / node / "repo").mkdir(parents=True)
        (run / workspace.ROOT / node / "repo" / "work.py").write_text("x")
    interruption.mark(run, "emit")
    workspace.sweep(run)
    assert (run / workspace.ROOT / "emit" / "repo" / "work.py").is_file()
    assert not (run / workspace.ROOT / "verifier").exists()


def test_stale_git_locks_cleared_on_clone_dispatch(tmp_path):
    from refactory_dsh.workspace import _clear_stale_git_locks

    clone = tmp_path / "clone"
    git_dir = clone / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "index.lock").write_text("")
    (git_dir / "refs.lock").write_text("")
    (git_dir / "HEAD").write_text("ref: refs/heads/main")
    _clear_stale_git_locks(clone)
    assert not (git_dir / "index.lock").exists()
    assert not (git_dir / "refs.lock").exists()
    assert (git_dir / "HEAD").exists()


def test_stale_git_locks_kept_when_proc_missing(tmp_path, monkeypatch):
    """On macOS (no /proc), if the ps fallback also fails, locks are kept."""
    from refactory_dsh.workspace import _clear_stale_git_locks

    clone = tmp_path / "clone"
    git_dir = clone / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "index.lock").write_text("")

    _orig_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self: False if str(self) == "/proc" else _orig_is_dir(self))
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("no ps")),
    )
    _clear_stale_git_locks(clone)
    assert (git_dir / "index.lock").exists()


def test_stale_git_locks_kept_when_git_cwd_in_clone(tmp_path, monkeypatch):
    """A git process whose cwd is inside the clone keeps the locks (the /proc scan)."""
    from refactory_dsh import workspace as ws

    clone = tmp_path / "clone"
    git_dir = clone / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "index.lock").write_text("")
    resolved = str(clone.resolve())

    def fake_holds(r):
        return r == resolved

    # The /proc scan is the detector stubbed here, so take its branch on every platform.
    _orig_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self: True if str(self) == "/proc" else _orig_is_dir(self))
    monkeypatch.setattr(ws, "_any_git_holds_path_linux", fake_holds)
    ws._clear_stale_git_locks(clone)
    assert (git_dir / "index.lock").exists()


def test_stale_git_locks_kept_while_git_runs_inside_clone(tmp_path):
    """A real git process working inside the clone, with no path in its args, keeps the
    locks on whichever detector the platform uses (/proc, or ps and lsof)."""
    import subprocess

    from refactory_dsh.workspace import _clear_stale_git_locks

    clone = tmp_path / "clone"
    clone.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=clone, check=True)
    (clone / ".git" / "index.lock").write_text("")
    git = subprocess.Popen(["git", "hash-object", "--stdin"], cwd=clone,
                           stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    try:
        _clear_stale_git_locks(clone)
        assert (clone / ".git" / "index.lock").exists()
    finally:
        git.communicate(b"", timeout=10)


def test_stale_git_lock_fallback_reads_each_git_processes_cwd(tmp_path, monkeypatch):
    """Without /proc, a git process whose args name no path is held by its cwd (lsof): at
    or under the clone holds it, a sibling folder sharing its prefix does not, and no
    lsof means the locks are kept."""
    import subprocess

    from refactory_dsh import workspace as ws

    resolved = str(tmp_path / "clone")
    cwd = {"value": resolved + "/src"}

    def fake_run(argv, **_kw):
        if argv[0] == "ps":
            return subprocess.CompletedProcess(argv, 0, "  41 /usr/bin/git commit -q\n 42 /bin/zsh\n", "")
        if argv[0] == "lsof":
            assert argv[argv.index("-p") + 1] == "41"
            if cwd["value"] is None:
                raise OSError("no lsof")
            return subprocess.CompletedProcess(argv, 1, f"p41\nfcwd\nn{cwd['value']}\n", "")
        raise AssertionError(argv)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert ws._any_git_holds_path_fallback(resolved) is True
    cwd["value"] = resolved
    assert ws._any_git_holds_path_fallback(resolved) is True
    cwd["value"] = resolved + "2"
    assert ws._any_git_holds_path_fallback(resolved) is False
    cwd["value"] = None
    assert ws._any_git_holds_path_fallback(resolved) is None


def test_stale_git_locks_not_touched_for_worktree_gitfile(tmp_path):
    """A worktree whose .git is a file (not a dir) is never touched."""
    from refactory_dsh.workspace import _clear_stale_git_locks

    wt = tmp_path / "worktree"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: /somewhere/else/.git/worktrees/wt")
    _clear_stale_git_locks(wt)


def test_stale_git_locks_not_touched_for_persons_repo(tmp_path):
    """The function is only called for place.kind == 'clone'; a person's repo
    would never reach it, but verify .git-is-a-dir guard works."""
    from refactory_dsh.workspace import _clear_stale_git_locks

    repo = tmp_path / "person-repo"
    repo.mkdir()
    _clear_stale_git_locks(repo)


# ── (d) a send-back or a draft while the run works ───────────────────────────


def _create_paused_at(tmp_path, monkeypatch, marker: str, answers: list):
    """A create run on the walker, approved up front and paused where ``marker`` is asked."""
    from refactory_dsh import create
    from test_walker_gate_core import _patch_model

    run = tmp_path / "run"
    fake = _paused_mid_build(answers, run, marker)
    _patch_model(monkeypatch, fake)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    assert create.main(["--name", "looped_pkg", "--brief", "count to a target", "--single",
                        "--workdir", str(run), "--verdict", "gate_strategy=proceed"]) == 2
    assert json.loads((run / ".refactory/spine-status.json").read_text())["status"] == "paused"
    return run, fake


def test_a_send_back_while_create_builds_puts_the_approval_again_with_the_words(tmp_path, monkeypatch, judge):
    from refactory_dsh import create
    from tests_support import (DESIGN_ANSWER, RESEARCH_ANSWER, strategy_answer)

    run, fake = _create_paused_at(tmp_path, monkeypatch, "Write the package `",
                                  [RESEARCH_ANSWER, strategy_answer("looped_pkg"),
                                   DESIGN_ANSWER])
    judge.answers = [said("send_back", "count with a queue instead")]
    held = reply.respond(run, "No, count with a queue instead")
    assert held.status == "pending"
    done = reply.respond(run, "yes")
    assert done.status == "applied" and done.applied["reopened"] == "gate_strategy"
    assert done.echo == ('Understood: send it back ("count with a queue instead"). '
                         "The run stopped; the design is being redone.")
    assert "--resume" in done.applied["resume_command"]
    progress = json.loads((run / ".refactory/progress.json").read_text())
    assert progress["node"] == "gate_strategy" and "gate_strategy" not in progress["completed"]
    # The stopped builder's work was for the design being redone: set aside, not resumed.
    assert not (run / ".refactory/interrupted/emit.json").exists()
    fake.answers = ['{"scope": "document", "reason": "the counting"}', DESIGN_ANSWER]
    assert create.main(["--resume", str(run)]) == 2  # the redone design waits for approval
    classify = [p for p in fake.prompts if "Classify whether they want" in p]
    assert len(classify) == 1 and "count with a queue instead" in classify[0]
    # The redone design is written with the send-back's words as its feedback.
    redone = [p for p in fake.prompts if "## Approval gate feedback" in p][-1]
    assert "count with a queue instead" in redone.split("## Approval gate feedback", 1)[1][:200]
    status = json.loads((run / ".refactory/spine-status.json").read_text())
    assert status["status"] == "refused" and "gate_strategy" in status["nodes"]


def test_a_send_back_while_design_builds_puts_the_approval_again(tmp_path, monkeypatch, judge):
    from refactory_dsh import design
    from test_walker_gate_core import POST_GATE_RELOOP, PRE_GATE, _patch_model
    from tests_support import DESIGN_DOC_ANSWER

    run = tmp_path / "run"
    fake = _paused_mid_build([*PRE_GATE, DESIGN_DOC_ANSWER], run, "Write the artifact `")
    _patch_model(monkeypatch, fake)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--name", "probe_tool", "--brief", "a tool", "--check", "python tool.py",
                        "--no-worktree", "--workdir", str(run), "--verdict", "gate_strategy=proceed"]) == 2
    judge.answers = [said("send_back", "use argparse")]
    reply.respond(run, "redo it, use argparse")
    assert reply.respond(run, "yes").applied["reopened"] == "gate_strategy"
    fake.answers = list(POST_GATE_RELOOP)
    assert design.main(["--resume", str(run)]) == 2
    redone = [p for p in fake.prompts if "## Strategy gate feedback" in p][-1]
    assert "use argparse" in redone.split("## Strategy gate feedback", 1)[1][:200]


def test_a_send_back_before_anything_was_approved_is_refused(tmp_path, judge):
    run = _working_run(tmp_path, nodes=("research_director",))
    (run / "graphs").mkdir()
    (run / "graphs/x.graph.json").write_text(json.dumps({"nodes": {
        "gate_strategy": {"_type": "GateNode", "evaluator_type": "user"}}, "edges": []}))
    judge.answers = [said("send_back", "use a queue")]
    held = reply.respond(run, "use a queue, redo it")
    with pytest.raises(ReplyError, match="nothing has been approved yet"):
        reply.confirm(run, held.id)


def test_a_draft_while_create_is_judged_delivers_the_checked_package_as_a_draft(tmp_path, monkeypatch, judge):
    from refactory_dsh import create
    from test_create_loop import PASSING_REVIEWS
    from tests_support import (DESIGN_ANSWER, RESEARCH_ANSWER, good_files, render,
                               strategy_answer)

    # Paused where the overwatch is asked: the package is built and checked by then.
    run, fake = _create_paused_at(tmp_path, monkeypatch, "Write `overwatch-verdict.json`",
                                  [RESEARCH_ANSWER, strategy_answer("looped_pkg"),
                                   DESIGN_ANSWER, render(good_files("looped_pkg")), *PASSING_REVIEWS])
    judge.answers = [said("deliver_draft")]
    held = reply.respond(run, "just give me what you have")
    done = reply.confirm(run, held.id)
    assert done.applied["reopened"] == "report"
    assert done.echo == ("Understood: deliver what exists now as a draft. "
                         "The run stopped; what exists is being delivered as a draft.")
    facts = json.loads((run / "facts.json").read_text())
    assert facts["draft_delivery"]["reason"].startswith("the person asked for what exists now")
    from refactory_dsh.package_delivery import EXIT_DELIVERED_DRAFT
    assert create.main(["--resume", str(run)]) == EXIT_DELIVERED_DRAFT
    created = json.loads((run / "create.json").read_text())
    assert created.get("draft") is True and created["installed"] is False
    assert "Write `overwatch-verdict.json`" not in "".join(fake.prompts)


def test_a_draft_with_nothing_checked_is_refused_before_anything_stops(tmp_path, judge, monkeypatch):
    from refactory_dsh import graph_control

    asked: list[str] = []
    monkeypatch.setattr(graph_control, "request", lambda root, action, **_: asked.append(action) or {})
    run = _working_run(tmp_path, nodes=("emit",))
    (run / "graphs").mkdir()
    (run / "graphs/x.graph.json").write_text(json.dumps({"nodes": {}, "edges": [
        {"source": "gate_check", "target": "report", "condition": "draft"}]}))
    judge.answers = [said("deliver_draft")]
    held = reply.respond(run, "give me what you have")
    with pytest.raises(ReplyError, match="nothing checked has been built yet"):
        reply.confirm(run, held.id)
    assert asked == []
