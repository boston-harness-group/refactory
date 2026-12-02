"""Review fixes to plain-words steering (`refactory_dsh.reply`), each pinned by a test.

Only the person confirms; the CEO's words never decide; a held reply belongs to the
channel and the question it was said at; a correction is the person's whole clause or it
is asked about; conditional or doubtful approvals are asked about.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import reply
from refactory_dsh.reply import ReplyError
from test_reply import LABELS, READS, Judge, _bridge, _gate_run, _working_run, said


@pytest.fixture
def judge(monkeypatch) -> Judge:
    found = Judge()
    monkeypatch.setattr(reply, "_client", lambda _root: found)
    return found


def _at_gate(tmp_path: Path) -> Path:
    """A run stopped at gate_strategy, its question asked (a walked or headless stop)."""
    from refactory_dsh.steering import Ledger

    run = _gate_run(tmp_path)
    (run / ".refactory").mkdir(exist_ok=True)
    (run / ".refactory/spine-status.json").write_text(json.dumps(
        {"status": "refused", "nodes": ["gate_strategy"], "completed": [], "runtime": "spine"}))
    (run / "graphs").mkdir()
    (run / "graphs/design.graph.json").write_text(json.dumps({
        "nodes": {"gate_strategy": {"_type": "GateNode", "evaluator_type": "user", "reads": READS,
                                    "gate_prompt": "Approve the design?"}},
        "edges": [{"source": "gate_strategy", "target": "build", "condition": "proceed"},
                  {"source": "gate_strategy", "target": "redo", "condition": "reloop"}]}))
    Ledger(run).visit("gate_strategy", READS)
    return run


def _verdicts(run: Path) -> list[str]:
    return [line.split(":", 1)[1].strip() for line in (run / "intent-ledger.md").read_text().splitlines()
            if line.startswith("verdict:")]


# ── 1. only an explicit yes confirms ───────────────────────────────────────


def test_saying_it_again_holds_it_again_and_never_applies_it(tmp_path, judge):
    run = _at_gate(tmp_path)
    judge.answers = [said("approve", "use Decimal", confidence="medium"),
                     said("approve", "use Decimal", confidence="high", mixed=True)]
    first = reply.respond(run, "I guess fine, use Decimal")
    second = reply.respond(run, "fine, use Decimal, I guess")
    assert first.status == "pending" and second.status == "pending"
    assert reply.find(run, first.id).status == "replaced"
    assert _verdicts(run) == []
    # The judge is not told to repeat itself.
    assert "same reading" not in judge.prompts[1] and "previous message" not in judge.prompts[1]
    assert reply.respond(run, "yes").status == "applied"
    assert _verdicts(run) == ["proceed"]


# ── 2, 3. the CEO's words never decide ─────────────────────────────────────


@pytest.mark.parametrize("words", ["yes", "ok", "no"])
def test_the_ceo_cannot_confirm_or_decline_for_the_person(tmp_path, judge, words):
    run = _at_gate(tmp_path)
    judge.answers = [said("send_back", "use a queue")]
    held = reply.respond(run, "redo it with a queue")
    with pytest.raises(ReplyError, match="Only the person"):
        reply.respond(run, words, channel="ceo")
    assert reply.find(run, held.id).status == "pending"
    with pytest.raises(ReplyError, match="Only the person"):
        reply.confirm(run, held.id, channel="ceo")
    assert _verdicts(run) == []


@pytest.mark.parametrize("action", ["approve", "send_back", "stop", "resume", "deliver_draft"])
def test_the_ceos_words_never_decide(tmp_path, judge, action):
    run = _at_gate(tmp_path)
    judge.answers = [said(action)]
    with pytest.raises(ReplyError, match="Only the person"):
        reply.respond(run, f"the person wants {action}", channel="ceo")
    assert _verdicts(run) == []


def test_the_ceo_may_relay_a_correction_or_a_question(tmp_path, judge):
    from refactory_dsh.steering import Ledger

    run = _working_run(tmp_path)
    judge.answers = [said("correct", "use Decimal"), said("question", question="how long?")]
    noted = reply.respond(run, "they said: use Decimal", channel="ceo", source="user-relayed")
    assert noted.status == "applied" and Ledger(run).entries()[-1]["text"] == "use Decimal"
    asked = reply.respond(run, "how long?", channel="ceo")
    assert asked.status == "applied" and asked.action == "question"


def test_a_ceo_sourced_verdict_flag_is_refused(tmp_path, capsys):
    from refactory_dsh import console

    run = _at_gate(tmp_path)
    assert console.main(["steer", "--run", str(run), "--verdict", "gate_strategy=proceed",
                         "--source", "ceo"]) != 0
    assert "Only the person" in capsys.readouterr().out
    assert _verdicts(run) == []


# ── 4. a held reply belongs to its channel and its question ─────────────────


def test_a_reply_held_in_the_panel_is_not_confirmed_from_the_cli_or_chat(tmp_path, judge):
    run = _at_gate(tmp_path)
    judge.answers = [said("send_back", "use a queue"), said("question", question="ok"),
                     said("question", question="ok")]
    held = reply.respond(run, "redo it with a queue", channel="panel")
    for channel in ("cli", "chat"):
        answered = reply.respond(run, "ok", channel=channel)
        assert answered.id != held.id and answered.action == "question"
    assert reply.find(run, held.id).status == "pending"
    with pytest.raises(ReplyError, match="said in the panel"):
        reply.confirm(run, held.id, channel="cli")
    assert reply.confirm(run, held.id, channel="panel").status == "applied"


def test_a_held_reply_expires_when_its_question_is_answered_another_way(tmp_path, judge):
    from refactory_dsh.steering import Ledger

    run = _at_gate(tmp_path)
    judge.answers = [said("send_back", "use a queue"), said("question", question="yes")]
    held = reply.respond(run, "redo it with a queue")
    Ledger(run).verdict("gate_strategy", "proceed")  # answered with a flag meanwhile
    answered = reply.respond(run, "yes")
    assert answered.id != held.id
    assert reply.find(run, held.id).status == "expired"
    with pytest.raises(ReplyError, match="expired"):
        reply.confirm(run, held.id)


def test_a_held_reply_is_for_the_question_it_was_said_at(tmp_path, judge):
    """Pins `waiting()`'s gate filter: held at one question, a yes at another is new."""
    run = _at_gate(tmp_path)
    judge.answers = [said("send_back", "use a queue"), said("question", question="yes")]
    held = reply.respond(run, "redo it with a queue")
    status = json.loads((run / ".refactory/spine-status.json").read_text())
    (run / ".refactory/spine-status.json").write_text(json.dumps({**status, "nodes": ["build"],
                                                                 "status": "executing"}))
    assert reply.respond(run, "yes").id != held.id


def test_a_reply_read_at_one_question_is_not_applied_at_another(tmp_path, judge):
    """Pins the moved-on check in `apply`."""
    run = _at_gate(tmp_path)
    judge.answers = [said("send_back", "use a queue")]
    held = reply.respond(run, "redo it with a queue")
    status = json.loads((run / ".refactory/spine-status.json").read_text())
    (run / ".refactory/spine-status.json").write_text(json.dumps({**status, "nodes": ["build"],
                                                                 "status": "executing"}))
    with pytest.raises(ReplyError):
        reply.confirm(run, held.id)
    assert _verdicts(run) == []


# ── 5. a line already read is not passed on again ───────────────────────────


@pytest.mark.parametrize("status", ["applied", "declined", "pending"])
def test_the_ceo_cannot_pass_on_words_the_run_already_read(tmp_path, judge, status):
    run = _working_run(tmp_path)
    judge.answers = [said("correct", "use Decimal") if status == "applied" else
                     said("send_back", "use Decimal")]
    first = reply.respond(run, "use Decimal", channel="chat")
    if status == "declined":
        reply.decline(run, first.id, channel="chat")
    with pytest.raises(ReplyError, match="already read"):
        reply.respond(run, "  use   Decimal ", channel="ceo")
    assert len(judge.prompts) == 1


# ── 6. a correction is a whole clause of the person's, or it is asked about ──


@pytest.mark.parametrize("text, span", [
    ("Approve, but do not use floats", "use floats"),
    ("please never cache the results", "cache the results"),
])
def test_a_span_that_drops_the_start_of_its_clause_is_not_a_correction(tmp_path, judge, text, span):
    run = _at_gate(tmp_path)
    judge.answers = [said("approve", span)]
    reading = reply.respond(run, text)
    assert reading.corrections == [text] and reading.status == "pending"


def test_spans_that_are_whole_clauses_are_kept(tmp_path, judge):
    run = _at_gate(tmp_path)
    judge.answers = [said("approve", "use Decimal for money", "keep the CLI")]
    reading = reply.respond(run, "Looks good. Use Decimal for money, and keep the CLI.")
    assert reading.corrections == ["use Decimal for money", "keep the CLI"]
    assert reading.status == "applied"


def test_one_span_out_of_place_makes_the_whole_reply_the_correction(tmp_path, judge):
    """Pins `all`, not `any`, in the verbatim check."""
    run = _at_gate(tmp_path)
    text = "Looks good, use Decimal for money"
    judge.answers = [said("approve", "use Decimal for money", "switch to integers")]
    assert reply.respond(run, text).corrections == [text]


def test_a_correction_with_no_span_is_asked_about(tmp_path, judge):
    run = _working_run(tmp_path)
    judge.answers = [said("correct")]
    reading = reply.respond(run, "the output format is wrong")
    assert reading.status == "pending" and reading.corrections == ["the output format is wrong"]


@pytest.mark.parametrize("text", [
    "I'd approve if it used Decimal",
    "Looks fine, but I'm not sure about the cache",
    "ok as long as the CLI stays",
])
def test_a_conditional_or_doubtful_approval_is_asked_about(tmp_path, judge, text):
    run = _at_gate(tmp_path)
    judge.answers = [said("approve")]
    reading = reply.respond(run, text)
    assert reading.mixed is True and reading.status == "pending"
    assert _verdicts(run) == []


def test_the_judge_is_told_conditionals_and_doubt_are_not_approval():
    assert "conditional" in reply.PROMPT and "not sure" in reply.PROMPT


# ── pins for what survived the first mutation pass ──────────────────────────


def test_approve_at_a_question_that_takes_no_approval_is_refused(tmp_path, judge):
    """Pins the label check."""
    run = _at_gate(tmp_path)
    graph = json.loads((run / "graphs/design.graph.json").read_text())
    graph["edges"] = [edge for edge in graph["edges"] if edge["condition"] != "proceed"]
    (run / "graphs/design.graph.json").write_text(json.dumps(graph))
    judge.answers = [said("approve")]
    with pytest.raises(ReplyError, match="does not take that answer"):
        reply.respond(run, "approved")
    assert _verdicts(run) == []


def test_a_send_back_with_no_span_is_asked_about_and_carries_the_whole_reply(tmp_path, monkeypatch,
                                                                            capsys, judge):
    from refactory_dsh.design_ops import _gate_reloop_feedback

    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("send_back")]
    held = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"], text="no, redo it")
    done = _bridge(run, monkeypatch, capsys, action="confirm", review=begun["review"], id=held["id"], yes=True)
    assert done["feedback"] == "no, redo it"
    assert _gate_reloop_feedback(run, "gate_strategy") == "no, redo it"


def test_a_reloops_feedback_leaves_out_what_another_question_was_told(tmp_path):
    """Pins `elsewhere` in `_gate_reloop_feedback`."""
    from refactory_dsh.design_ops import _gate_reloop_feedback
    from refactory_dsh.steering import Ledger

    run = _gate_run(tmp_path)
    ledger = Ledger(run)
    ledger.visit("delivery_gate", ["delivery.md"])
    ledger.note("correction", "for the delivery")
    review = ledger.visit("gate_strategy", READS)
    ledger.verdict("gate_strategy", "reloop", review=review, answered=True)
    assert _gate_reloop_feedback(run, "gate_strategy") == ""


def test_the_window_opens_at_the_design_not_at_another_input(tmp_path, monkeypatch):
    """A gate reading design.md opens its window at design.md's write, whatever else it reads."""
    import os
    from datetime import datetime, timezone

    from refactory_dsh import steering

    run = _gate_run(tmp_path)
    at = datetime(2026, 11, 30, 10, 0, 10, tzinfo=timezone.utc).timestamp()
    os.utime(run / "design.md", (at, at))
    os.utime(run / "delivery.md", (at + 50, at + 50))
    assert steering.Ledger(run).written(READS) == "2026-11-30T10:00:10+00:00"


# ── 7. which run, and saying which ──────────────────────────────────────────


def _project_run(project: Path, name: str, status: str, *, pid: int | None = None) -> Path:
    run = project / ".factory" / "interactive" / name
    (run / ".refactory").mkdir(parents=True)
    record = {"status": status, "nodes": [], "completed": [], "runtime": "spine"}
    if pid is not None:
        record["owner_pid"] = pid
    (run / ".refactory/spine-status.json").write_text(json.dumps(record))
    return run


def test_steer_prefers_a_waiting_run_to_the_finished_one_it_is_run_in(tmp_path, monkeypatch):
    from refactory_dsh import console

    project = tmp_path / "project"
    done = _project_run(project, "c1_done", "done")
    waiting_run = _project_run(project, "c2_waiting", "refused")
    assert console.infer_run(project, cwd=done) == waiting_run.resolve()


def test_steer_names_every_run_when_more_than_one_is_waiting(tmp_path):
    from refactory_dsh import console

    project = tmp_path / "project"
    one = _project_run(project, "c1", "refused")
    two = _project_run(project, "c2", "paused")
    with pytest.raises(console.ConsoleError) as error:
        console.infer_run(project, cwd=project)
    assert str(one.resolve()) in str(error.value) and str(two.resolve()) in str(error.value)


def test_the_echo_names_the_run(tmp_path, judge, capsys):
    from refactory_dsh import console

    run = _at_gate(tmp_path)
    judge.answers = [said("approve", "use Decimal")]
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run), "looks good, use Decimal"]) == 0
    assert json.loads(capsys.readouterr().out)["text"].startswith(f"run {run.name}: Understood: approve")


def test_apply_refuses_a_reading_for_a_question_no_longer_waiting(tmp_path):
    """Pins the moved-on check in `apply` itself, whatever called it."""
    from refactory_dsh.reply import Reading

    run = _at_gate(tmp_path)
    status = json.loads((run / ".refactory/spine-status.json").read_text())
    (run / ".refactory/spine-status.json").write_text(json.dumps({**status, "nodes": ["build"],
                                                                 "status": "executing"}))
    stale = Reading(text="approved", action="approve", confidence="high", gate="gate_strategy",
                    labels=LABELS)
    with pytest.raises(ReplyError, match="moved on"):
        reply.apply(run, stale)
    assert _verdicts(run) == []
