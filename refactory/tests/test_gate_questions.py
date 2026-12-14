"""A person asks questions at create's approval gate: each gets one bounded answer, never a verdict.

A reply read as a question (`reply._shape`, then the judge) gets one model call with no
tools (`reply.answer_question`, node ``answer_question``) that reads design.md, brief.json
and strategy-review.txt as text. The answer is said back, recorded in the intent ledger,
and the same question is put again: nothing is approved or sent back. A failed or late
answer says why and the question keeps waiting.

Here: the classification; the gate bridge (what the spine calls) with a scripted answer,
a failing one and a late one; the answer call's route (no tools); and the whole create
run on each runtime, where a scripted person asks two questions and then approves.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from refactory_dsh import reply
from test_reply import LABELS, Judge, _bridge, _gate_run, said

Q1 = "Why does it count in steps of one?"
Q2 = "what happens when the target is zero"
A1 = 'It counts one at a time because the ops step by one (design.md, "Changes").'
A2 = "The design does not cover this. It only says the mode counts up to a target."


class Answerer(Judge):
    """The answer call, scripted: each call returns the next answer, or raises it."""


@pytest.fixture
def judge(monkeypatch) -> Judge:
    found = Judge()
    monkeypatch.setattr(reply, "_client", lambda _root: found)
    return found


@pytest.fixture
def answerer(monkeypatch) -> Answerer:
    found = Answerer()
    monkeypatch.setattr(reply, "_answer_client", lambda _root: found)
    return found


# ── the classification: the reply judge's, never a word list ───────────────

PLACE = {"gate": "gate_strategy", "labels": LABELS}


def test_the_judge_is_told_a_polite_request_is_not_a_question_and_a_question_beside_an_approval_is_a_note():
    told = reply.prompt("anything", PLACE)
    assert 'A request put politely as a question is the action it\n  asks for, not a question: "can you build it" approves' in told
    assert 'When they approve and\n  also ask something ("approve, but why X?"), the action is approve' in told
    assert '"approve, but why X?" is not mixed' in told


def test_a_question_mark_is_passed_to_the_judge_as_a_hint_not_a_rule():
    assert reply.QUESTION_MARK_HINT in reply.prompt("why does it need git?", PLACE)
    assert "question mark" not in reply.prompt("can you build it", PLACE)
    assert "hint, not the rule" in reply.QUESTION_MARK_HINT


def test_can_you_build_it_is_what_the_judge_read_never_a_question(tmp_path, monkeypatch, capsys, judge, answerer):
    """No word list turns a request into a question: the judge's approval stands."""
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("approve")]
    done = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"], text="can you build it")
    assert done["action"] == "approve" and done["verdict"] == "proceed"
    assert answerer.prompts == [] and "question mark" not in judge.prompts[0]
    # Read with less than certainty, it is held for a yes: still not a question.
    held = reply.parse(json.dumps(said("approve", confidence="medium")), "can you build it", PLACE)
    assert held.action == "approve" and held.needs_confirmation() and held.question == ""


def test_why_does_it_need_git_is_a_question_and_gets_an_answer(tmp_path, monkeypatch, capsys, judge, answerer):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("question", question="why does it need git?", confidence="medium")]
    answerer.answers = [A1]
    done = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"], text="why does it need git?")
    assert done["action"] == "question" and done["status"] == "applied" and "verdict" not in done
    assert "Answer: It counts one at a time because the ops step by one." in done["echo"]
    assert "See: Changes (design.md)." in done["echo"]
    assert reply.QUESTION_MARK_HINT in judge.prompts[0]


def test_a_question_is_kept_in_the_persons_words():
    reading = reply.parse(json.dumps(said("question", question="does it need git (paraphrased)")),
                          "Why does it need git?", PLACE)
    assert reading.action == "question" and reading.question == "Why does it need git?"


def test_an_approval_with_a_question_is_an_approval_with_the_question_as_its_note():
    reading = reply.parse(json.dumps(said("approve", question="why X?")), "approve, but why X?", PLACE)
    assert reading.action == "approve" and not reading.mixed and not reading.needs_confirmation()
    assert reading.question == "why X?" and reading.corrections == []


@pytest.mark.parametrize("text, question", [
    ("approve if it uses Decimal, why not?", "why not?"),   # a condition is still a condition
    ("approve? why X?", "why X?"),                           # the approval itself is asked
    ("approve, but why X?", "why does X happen?"),           # a paraphrase is no note
])
def test_doubt_outside_the_question_still_holds_the_approval_for_a_yes(text, question):
    reading = reply.parse(json.dumps(said("approve", question=question)), text, PLACE)
    assert reading.action == "approve" and reading.needs_confirmation()


def test_an_approval_with_a_question_goes_ahead_and_notes_the_question(tmp_path, monkeypatch, capsys,
                                                                        judge, answerer):
    from refactory_dsh.steering import Ledger

    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("approve", question="why X?")]
    done = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"], text="Approve, but why X?")
    assert done["verdict"] == "proceed"
    assert done["echo"] == 'Understood: approve, with a note ("why X?"). Going ahead.'
    assert answerer.prompts == []  # an approval is not held up by an answer
    notes = [entry["text"] for entry in Ledger(run).entries() if entry["kind"] == "info"]
    assert notes == ["The person approved gate_strategy and asked: why X?"]


# ── at the gate, through the bridge the spine calls ────────────────────────


def _ask(run: Path, monkeypatch, capsys, begun: dict, text: str) -> dict:
    return _bridge(run, monkeypatch, capsys, action="read", review=begun["review"], text=text)


def _still_due(run: Path, monkeypatch, capsys, begun: dict) -> None:
    polled = _bridge(run, monkeypatch, capsys, action="poll", review=begun["review"])
    assert not polled["verdict"]


def test_a_question_gets_one_answer_from_the_design_and_the_question_again(
        tmp_path, monkeypatch, capsys, judge, answerer):
    from refactory_dsh.steering import Ledger

    run = _gate_run(tmp_path)
    (run / "brief.json").write_text(json.dumps({"brief": "PROBE-BRIEF"}))
    (run / "strategy-review.txt").write_text("PROBE-REVIEW ok\n")
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("question", question=Q1)]
    answerer.answers = [A1]
    done = _ask(run, monkeypatch, capsys, begun, Q1)
    assert done["status"] == "applied" and done["action"] == "question" and "verdict" not in done
    assert done["echo"] == (f'Understood: a question ("{Q1}"). '
                            "Answer: It counts one at a time because the ops step by one.\n"
                            "  See: Changes (design.md).\n"
                            "Nothing was decided. Still waiting: approve / change / ask / stop.")
    [prompt] = answerer.prompts
    assert "# a design" in prompt and "PROBE-BRIEF" in prompt and "PROBE-REVIEW" in prompt and Q1 in prompt
    _still_due(run, monkeypatch, capsys, begun)
    [note] = [entry["text"] for entry in Ledger(run).entries() if entry["kind"] == "info"]
    assert note.startswith(f"The person asked at gate_strategy: {Q1}\n") and A1 in note
    # Put again, the question shows it, and it is not a correction to build.
    again = _bridge(run, monkeypatch, capsys, action="begin")
    assert not again["verdict"] and again["noted"] == []
    assert again["answered"] == [note[len("The person asked at gate_strategy: "):]]


def test_an_answer_that_cites_nothing_says_so(tmp_path, monkeypatch, capsys, judge, answerer):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("question", question=Q1)]
    answerer.answers = ["It just does. " * 300]
    done = _ask(run, monkeypatch, capsys, begun, Q1)
    answer = done["echo"].split("Answer: ", 1)[1].split("\n", 1)[0]
    assert answer.endswith(reply.UNCITED)
    assert len(answer) <= reply.ANSWER_CHARS + len(reply.UNCITED) + 1


@pytest.mark.parametrize("failure, why", [
    (RuntimeError("the proxy refused"), "the answer call failed (RuntimeError: the proxy refused)"),
    ("", "the answer call came back empty"),
])
def test_a_failed_answer_keeps_the_gate_waiting_and_says_why(tmp_path, monkeypatch, capsys, judge,
                                                             answerer, failure, why):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("question", question=Q1)]
    answerer.answers = [failure]
    done = _ask(run, monkeypatch, capsys, begun, Q1)
    assert done["status"] == "applied" and "verdict" not in done
    assert f"Couldn't answer that: {why}." in done["echo"]
    _still_due(run, monkeypatch, capsys, begun)
    assert "verdict" not in (run / "intent-ledger.md").read_text().split("gate-visit")[-1]


def test_a_late_answer_keeps_the_gate_waiting_and_says_why(tmp_path, monkeypatch, capsys, judge):
    class Slow:
        def complete(self, *_args, **_kwargs):
            time.sleep(5)
            return A1

    monkeypatch.setattr(reply, "_answer_client", lambda _root: Slow())
    monkeypatch.setattr(reply, "ANSWER_TIMEOUT_S", 0.5)
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("question", question=Q1)]
    started = time.monotonic()
    done = _ask(run, monkeypatch, capsys, begun, Q1)
    assert time.monotonic() - started < 4
    assert "Couldn't answer that: no answer came within 0 s." in done["echo"]
    assert "verdict" not in done
    _still_due(run, monkeypatch, capsys, begun)


def test_with_no_design_yet_there_is_nothing_to_answer_from(tmp_path, monkeypatch, capsys, judge, answerer):
    run = _gate_run(tmp_path)
    (run / "design.md").unlink()
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("question", question=Q1)]
    done = _ask(run, monkeypatch, capsys, begun, Q1)
    assert "Couldn't answer that: there is no design.md to answer from yet" in done["echo"]
    assert answerer.prompts == []


def test_the_answer_call_is_offered_no_tools(tmp_path, monkeypatch):
    """The run's own route, for the answer's node, with the tool policy that offers none."""
    calls: list[tuple] = []

    class Route:
        def for_node(self, node, role="worker"):
            calls.append(("for_node", node, role))
            return self

        def with_tool_policy(self, policy):
            calls.append(("with_tool_policy", policy))
            return self

        def with_wall(self, seconds):
            calls.append(("with_wall", seconds))
            return self

    monkeypatch.setattr(reply, "_client", lambda _root: Route())
    reply._answer_client(tmp_path)
    assert ("for_node", "answer_question", "judge") in calls
    assert calls[-2:] == [("with_tool_policy", "none"), ("with_wall", reply.ANSWER_TIMEOUT_S)]


def test_the_real_answer_client_has_no_tools(tmp_path):
    from refactory_dsh import tool_policy as tool_policies
    from refactory_dsh.model import DshModelClient

    (tmp_path / ".refactory").mkdir()
    (tmp_path / ".refactory/run-config.json").write_text(json.dumps(
        {"model_context": {"worker_backend": "dsh", "provider": "p", "model": "m"}}))
    client = reply._answer_client(tmp_path)
    assert isinstance(client, DshModelClient)
    assert client._tool_policy == "none" and tool_policies.no_effect(client._tool_policy)
    assert client._node_id == "answer_question" and client._node_wall_s == reply.ANSWER_TIMEOUT_S


# ── the whole run, on each runtime ─────────────────────────────────────────

import test_create_runtimes as pytest_runtimes  # noqa: E402
from test_create_runtimes import BRIEF, NAME, PYTHON, REFACTORY, SCRIPT, World  # noqa: E402
from tests_support import DESIGN_ANSWER  # noqa: E402

#: Skipped where the spine owner cannot run (no Node, workspace or venv), as there.
runtimes = next(mark for mark in pytest_runtimes.pytestmark if mark.name == "skipif")

APPROVE = "approve"
JUDGED = [json.dumps(said("question", question=Q1)), json.dumps(said("question", question=Q2)),
          json.dumps(said("approve"))]


def _flags(world: World) -> list[str]:
    """`test_create_runtimes`'s, with the steering in the agents' prompts, so the reviews
    after the gate show what was asked there."""
    return ["--name", NAME, "--single", "--workdir", str(world.run)]


def _world(base: Path, answers: list) -> World:
    world = World(base)
    (world.dsh / "scenario.json").write_text(json.dumps({
        **SCRIPT, "read_reply": JUDGED, "answer_question": [A1, A2]}))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": answers}))
    return world


def _answered_and_built(world: World) -> None:
    calls = world.calls()
    answered = [call for call in calls if call["node"] == "answer_question"]
    assert [Q1 in answered[0]["prompt"], Q2 in answered[1]["prompt"]] == [True, True] and len(answered) == 2
    for call in answered:
        assert DESIGN_ANSWER.strip().splitlines()[0] in call["prompt"]
    # No tools: DSH is started with the plugin that removes every tool, as for the reply
    # judge, and unlike a builder.
    def no_tools(call: dict) -> bool:
        return any('"id": "refactory-no-tools"' in patch for patch in call["route"]["patches"].values())

    [emit] = [call for call in calls if call["node"] == "emit"][:1]
    assert all(no_tools(call) for call in answered) and not no_tools(emit)
    # Built after the approval, with the questions in the intent ledger every later step reads.
    ledger = (world.run / "intent-ledger.md").read_text()
    assert f"The person asked at gate_strategy: {Q1}" in ledger and A1 in ledger
    assert f"The person asked at gate_strategy: {Q2}" in ledger and A2 in ledger
    assert any(A1 in call["prompt"] and A2 in call["prompt"] for call in calls if call["node"] == "overwatch")
    readings = [json.loads(line) for line in (world.run / ".refactory/replies.jsonl").read_text().splitlines()]
    assert [(r["action"], r["status"]) for r in readings] == [
        ("question", "applied"), ("question", "applied"), ("approve", "applied")]
    assert "verdict" not in readings[0]["applied"] and "verdict" not in readings[1]["applied"]
    assert json.loads((world.run / "create.json").read_text())["installed"] is True


@runtimes
def test_on_the_spine_two_questions_are_answered_at_the_gate_then_it_is_approved(tmp_path):
    world = _world(tmp_path / "spine", [{"text": Q1}, {"text": Q2}, {"text": APPROVE}])
    done = world.call([REFACTORY, "run", BRIEF, "--mode", "create", "--headless", *_flags(world)])
    assert done.returncode == 0, done.stderr[-5000:]
    asked = [json.loads(line) for line in (world.dsh / "asked.jsonl").read_text().splitlines()]
    # The same question three times: first as it is, then with each answer shown.
    assert [item["id"] for item in asked] == ["gate_strategy"] * 3
    assert len({item["question"] for item in asked}) == 1
    assert A1 not in asked[0]["detail"]
    assert Q1 in asked[1]["detail"] and A1 in asked[1]["detail"] and A2 not in asked[1]["detail"]
    assert A1 in asked[2]["detail"] and Q2 in asked[2]["detail"] and A2 in asked[2]["detail"]
    _answered_and_built(world)


@runtimes
def test_on_the_walker_two_questions_are_answered_at_the_gate_then_it_is_approved(tmp_path):
    world = _world(tmp_path / "walker", [])
    first = world.call([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF, *_flags(world)])
    assert first.returncode == 2 and "gate_strategy" in first.stderr, first.stderr[-3000:]
    printed = []
    for words in (Q1, Q2):
        done = world.call([REFACTORY, "steer", "--run", str(world.run), words])
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
        printed.append(done.stdout)
    assert "Answer:" in printed[0] and "Answer:" in printed[1]
    for out in printed:
        assert "Nothing was decided. Still waiting: approve / change / ask / stop." in out
        assert "Continue the run" not in out  # nothing was decided, so nothing continues
    from refactory_dsh import console

    assert [gate["id"] for gate in console.gates(world.run)] in (["gate_strategy"], [])
    done = world.call([REFACTORY, "steer", "--run", str(world.run), APPROVE, "--json"])
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    resumed = world.call([PYTHON, "-m", "refactory_dsh.create", "--resume", str(world.run)])
    assert resumed.returncode == 0, resumed.stderr[-5000:]
    _answered_and_built(world)


# ── create's real graph on the walker, from the panel (the GUI's steer) ────


def test_from_the_panel_two_questions_then_an_approval_on_creates_walker(tmp_path, monkeypatch, capsys,
                                                                         judge, answerer):
    """The panel's steer is the console's ``steer`` with the person's words: create's own
    graph, stopped at its approval question on the walker, asked twice, then approved."""
    from refactory_dsh import console, create
    from test_create_loop import PASSING_REVIEWS
    from test_reply import _create_stop
    from tests_support import DESIGN_ANSWER, OVERWATCH_PASS, good_files, render

    run, fake = _create_stop(tmp_path, monkeypatch)
    judge.answers = [said("question", question=Q1), said("question", question=Q2), said("approve")]
    answerer.answers = [A1, A2]
    printed = []
    for words in (Q1, Q2):
        capsys.readouterr()
        assert console.main(["steer", "--run", str(run), "--channel", "panel", words]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["reply"]["action"] == "question" and "verdict" not in out["reply"]["applied"]
        printed.append(out["text"])
        assert [gate["id"] for gate in console.gates(run)] in (["gate_strategy"], [])
    assert "Answer:" in printed[0] and "Answer:" in printed[1]
    assert all("Nothing was decided. Still waiting: approve / change / ask / stop." in text for text in printed)
    assert all("Continue the run" not in text for text in printed)
    assert "verdict: proceed" not in (run / "intent-ledger.md").read_text().split("gate-visit")[-1]
    assert console.main(["steer", "--run", str(run), "--channel", "panel", APPROVE]) == 0
    fake.answers = [DESIGN_ANSWER, render(good_files("looped_pkg")), *PASSING_REVIEWS, OVERWATCH_PASS]
    assert create.main(["--resume", str(run)]) == 0
    after = [prompt for prompt in fake.prompts if f"The person asked at gate_strategy: {Q1}" in prompt]
    assert after and all(A1 in prompt and A2 in prompt for prompt in after)


def test_a_note_the_judge_reworded_is_not_kept():
    reading = reply.parse(json.dumps(said("approve", question="why does X happen?")), "approve, but why X?", PLACE)
    assert reading.question == ""
