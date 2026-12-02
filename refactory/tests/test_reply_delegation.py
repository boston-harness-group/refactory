"""The person hands a decision to the CEO, and takes it back (`refactory_dsh.delegation`).

Without a delegation the CEO's words never decide. A person's delegation is read and
applied with their authority (and asked about first); while it covers a question, the
CEO's words may approve it, send it back, or answer a reply held there, each said back as
done on the person's behalf and recorded as the CEO's with the delegation's id.
"""

from __future__ import annotations

import json

import pytest

from refactory_dsh import delegation, reply
from refactory_dsh.reply import ReplyError
from test_reply import Judge, said
from test_reply_review import _at_gate, _verdicts


@pytest.fixture
def judge(monkeypatch) -> Judge:
    found = Judge()
    monkeypatch.setattr(reply, "_client", lambda _root: found)
    return found


def delegate(scope: str) -> dict:
    return {**said("delegate"), "delegate_scope": scope}


def _hand_over(run, judge, scope: str = "gate"):
    judge.answers.append(delegate(scope))
    held = reply.respond(run, "you decide on this one")
    assert held.status == "pending" and "let the CEO decide" in held.echo
    return reply.confirm(run, held.id)


def test_without_a_delegation_the_ceo_cannot_approve(tmp_path, judge):
    run = _at_gate(tmp_path)
    judge.answers = [said("approve")]
    with pytest.raises(ReplyError, match="Only the person"):
        reply.respond(run, "approve it", channel="ceo")
    assert _verdicts(run) == []


def test_a_delegated_question_lets_the_ceo_approve_on_the_persons_behalf(tmp_path, judge):
    run = _at_gate(tmp_path)
    given = _hand_over(run, judge)
    assert given.status == "applied"
    [active] = delegation.active(run)
    assert active.scope == "gate" and active.gate == "gate_strategy"
    judge.answers.append(said("approve", "keep it small"))
    done = reply.respond(run, "approve it, keep it small", channel="ceo")
    assert done.status == "applied"
    assert done.echo.startswith("CEO approved on your behalf (you delegated gate_strategy at ")
    ledger = (run / "intent-ledger.md").read_text()
    assert _verdicts(run) == ["proceed"]
    assert "by: ceo" in ledger and f"delegation: {active.id}" in ledger
    # The CEO's corrections are its own: context, not the person's requirements.
    assert "] correction (ceo)\nkeep it small" in ledger


def test_the_ceo_may_send_back_and_answer_a_held_reply_where_it_is_delegated(tmp_path, judge):
    run = _at_gate(tmp_path)
    _hand_over(run, judge)
    judge.answers.append(said("send_back", "use a queue"))
    held = reply.respond(run, "send it back, use a queue", channel="ceo")
    assert held.status == "pending"  # a send-back still asks: here, the CEO's own yes
    done = reply.respond(run, "yes", channel="ceo")
    assert done.status == "applied" and done.echo.startswith("CEO sent it back on your behalf")
    assert _verdicts(run) == ["reloop"]


def test_taking_it_back_refuses_the_ceo_again(tmp_path, judge):
    run = _at_gate(tmp_path)
    _hand_over(run, judge)
    judge.answers += [said("revoke"), said("approve")]
    back = reply.respond(run, "I'll decide again")
    assert back.status == "applied" and back.echo.startswith("Understood: you decide again.")
    assert delegation.active(run) == []
    with pytest.raises(ReplyError, match="Only the person"):
        reply.respond(run, "approve it", channel="ceo")
    assert _verdicts(run) == []


def test_a_delegation_for_this_asking_lapses_when_the_question_is_asked_again(tmp_path, judge):
    from refactory_dsh.steering import Ledger
    from test_reply import READS

    run = _at_gate(tmp_path)
    _hand_over(run, judge, "visit")
    Ledger(run).verdict("gate_strategy", "reloop")   # answered another way...
    Ledger(run).visit("gate_strategy", READS)         # ...and put again
    judge.answers.append(said("approve"))
    with pytest.raises(ReplyError, match="Only the person"):
        reply.respond(run, "approve it", channel="ceo")


def test_a_delegation_for_the_rest_of_the_run_covers_the_question_asked_again(tmp_path, judge):
    from refactory_dsh.steering import Ledger
    from test_reply import READS

    run = _at_gate(tmp_path)
    _hand_over(run, judge, "run")
    Ledger(run).verdict("gate_strategy", "reloop")
    Ledger(run).visit("gate_strategy", READS)
    judge.answers.append(said("approve"))
    assert reply.respond(run, "approve it", channel="ceo").status == "applied"


def test_the_ceo_cannot_delegate_to_itself_or_take_decisions_between_questions(tmp_path, judge):
    from test_reply import _working_run

    run = _at_gate(tmp_path)
    judge.answers = [delegate("run")]
    with pytest.raises(ReplyError, match="Only the person"):
        reply.respond(run, "I decide everything now", channel="ceo")
    assert delegation.active(run) == []
    (tmp_path / "mid").mkdir()
    work = _working_run(tmp_path / "mid")
    _hand_over(work, judge, "run")
    judge.answers.append(said("stop"))
    with pytest.raises(ReplyError, match="Only the person"):
        reply.respond(work, "pause it", channel="ceo")


def test_status_and_the_ledger_read_name_the_delegation(tmp_path, judge, capsys):
    from refactory_dsh import console

    run = _at_gate(tmp_path)
    _hand_over(run, judge)
    capsys.readouterr()
    assert console.main(["steer", "--run", str(run)]) == 0
    [shown] = json.loads(capsys.readouterr().out)["delegations"]
    assert shown["gate"] == "gate_strategy" and "every time it is asked" in shown["describe"]
    assert console.main(["status", "--run", str(run)]) == 0
    assert "The CEO decides for you: gate_strategy, every time it is asked" in capsys.readouterr().out


# ── on both runtimes: a create run whose approval the person hands to the CEO ──


@pytest.mark.slow
@pytest.mark.parametrize("runtime", ("walker", "spine"))
def test_on_each_runtime_the_ceo_approves_a_handed_over_question(tmp_path, runtime):
    from test_create_runtimes import BRIEF, PYTHON, REFACTORY, SCRIPT, World, _flags
    from test_reply_runtimes import _settled, _status

    world = World(tmp_path / runtime)
    (world.dsh / "scenario.json").write_text(json.dumps({**SCRIPT, "read_reply": [
        json.dumps(delegate("gate")), json.dumps(said("approve"))]}))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": []}))
    first = (world.call([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF, *_flags(world)])
             if runtime == "walker" else
             world.call([REFACTORY, "ceo", BRIEF, "--mode", "create", "--headless", *_flags(world)]))
    assert first.returncode != 0 and "gate_strategy" in first.stderr, first.stderr[-3000:]

    def steer(*args: str) -> dict:
        done = world.call([REFACTORY, "steer", "--run", str(world.run), *args, "--json"])
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
        return json.loads(done.stdout)

    refused = world.call([REFACTORY, "steer", "--run", str(world.run), "--channel", "ceo", "yes", "--json"])
    assert refused.returncode != 0 and "Only the person" in refused.stdout + refused.stderr
    assert steer("you decide on this one")["reply"]["status"] == "pending"
    handed = steer("yes")["reply"]
    assert handed["status"] == "applied" and "may now approve or send back gate_strategy" in handed["echo"]
    approved = steer("--channel", "ceo", "the design is sound, approve it")
    assert approved["reply"]["echo"].startswith("CEO approved on your behalf (you delegated gate_strategy at ")
    ledger = (world.run / "intent-ledger.md").read_text()
    assert "by: ceo" in ledger and f"delegation: {approved['delegations'][0]['id']}" in ledger
    if runtime == "walker":
        resumed = world.call([PYTHON, "-m", "refactory_dsh.create", "--resume", str(world.run)])
        assert resumed.returncode == 0, resumed.stderr[-5000:]
    else:
        _settled(world, "done")
    assert _status(world) == "done"
    assert json.loads((world.run / "create.json").read_text())["installed"] is True


def test_apply_itself_refuses_the_ceos_decision_without_a_delegation(tmp_path):
    """Pins the check in `apply`, whatever called it: a CEO reading never decides alone."""
    from refactory_dsh.reply import Reading

    run = _at_gate(tmp_path)
    for action in ("approve", "delegate"):
        reading = Reading(text="x", action=action, confidence="high", gate="gate_strategy",
                          labels=["proceed", "reloop"], channel="ceo", scope="run")
        with pytest.raises(ReplyError, match="Only the person"):
            reply.apply(run, reading)
    assert _verdicts(run) == [] and delegation.active(run) == []


@pytest.mark.parametrize("scope", ["gate", "run"])
@pytest.mark.parametrize("action, words", [("stop", "stop for now"),
                                           ("deliver_draft", "give me what you have")])
def test_a_delegation_never_lets_the_ceo_pause_or_take_a_draft(tmp_path, judge, scope, action, words):
    """Pins `DELEGABLE`: at a question the person handed over, for that question or for the
    rest of the run, the CEO may approve or send back, never stop the run or take a draft."""
    from refactory_dsh import graph_control

    run = _at_gate(tmp_path)
    _hand_over(run, judge, scope)
    judge.answers.append(said(action))
    asked: list[str] = []
    original = graph_control.request
    graph_control.request = lambda root, act, **_: asked.append(act) or {}
    try:
        with pytest.raises(ReplyError, match="Only the person"):
            reply.respond(run, words, channel="ceo")
    finally:
        graph_control.request = original
    assert asked == [] and _verdicts(run) == []
    assert reply.readings(run)[-1].status == "refused"
