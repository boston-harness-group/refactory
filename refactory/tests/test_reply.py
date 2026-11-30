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


def test_saying_the_same_thing_again_is_the_confirmation(tmp_path, monkeypatch, capsys, judge):
    run = _gate_run(tmp_path)
    begun = _bridge(run, monkeypatch, capsys, action="begin")
    judge.answers = [said("approve", "use Decimal", confidence="medium"),
                     said("approve", "use Decimal")]
    held = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"],
                   text="I guess fine, use Decimal")
    assert held["status"] == "pending"
    done = _bridge(run, monkeypatch, capsys, action="read", review=begun["review"],
                   text="yes approve it, use Decimal")
    assert done["verdict"] == "proceed"
    statuses = [r.status for r in reply.readings(run)]
    assert statuses == ["replaced", "applied"]
    # The judge saw the reading it was asked to confirm.
    assert "have not confirmed it" in judge.prompts[1]


def test_the_ceos_own_words_are_only_ever_a_note(tmp_path, judge):
    from refactory_dsh.steering import Ledger

    run = _gate_run(tmp_path)
    reading = reply.respond(run, "approve it", source="ceo")
    assert reading.applied == {"note": "ceo"} and judge.prompts == []
    entries = Ledger(run).entries()
    assert entries[-1]["kind"] == "info" and entries[-1]["source"] == "ceo"
    assert "verdict" not in (run / "intent-ledger.md").read_text()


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
    from tests_support import (PERSPECTIVES_ANSWER, RESEARCH_ANSWER, FakeModel, strategy_answer)

    run = tmp_path / "run"
    fake = FakeModel([RESEARCH_ANSWER, PERSPECTIVES_ANSWER, strategy_answer("looped_pkg")])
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
    assert out["text"].startswith('Understood: approve, with 1 correction ("PROBE use Decimal"). Going ahead.')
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
    assert done["text"].startswith('Understood: send it back ("PROBE use a queue"). Redoing it.')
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
