"""A headless run's narration: one short line per phase change, from the status records
both runtimes already journal (`refactory_dsh.narration`).

The records here are written as the spine writes them (``running_nodes`` as
``{id, kind}``) and as the walker does (plain ids, a gate stop as ``refused``), so one
narrator is checked against both shapes. `test_create_runtimes` checks the lines a real
create run prints on each runtime.
"""
from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import pytest

from refactory_dsh import live, narration
from refactory_dsh.invocations import SELF_CHECK_RECORD


def _spine(status: str, *nodes: str, minute: int = 0, **extra) -> dict:
    """A status record as the spine journals it (`recordStatus`)."""
    return {"kind": "graph_state", "status": status, "nodes": list(nodes),
            "running_nodes": [{"id": node, "kind": "agent"} for node in nodes],
            "at": f"2026-11-30T10:{minute:02d}:00.000Z", **extra}


def _run(workdir: Path, mode: str = "default_pack/create", runtime: str = "spine") -> Path:
    """A run folder whose `run-config.json` names its mode and how it resumes."""
    resume = (f"refactory graph-control resume --run {workdir}" if runtime == "spine"
              else f"python -m refactory_dsh.create --resume {workdir}")
    (workdir / ".refactory").mkdir(parents=True, exist_ok=True)
    (workdir / ".refactory" / "run-config.json").write_text(json.dumps(
        {"mode": mode, "runtime": runtime, "resume_command": resume}))
    return workdir


def _walker(status: str, *nodes: str, minute: int = 0, **extra) -> dict:
    """A status record as the walker journals it (`walker._write_status`)."""
    return {"kind": "graph_state", "status": status, "running_nodes": list(nodes),
            "at": f"2026-11-30T10:{minute:02d}:00+00:00", **extra}


def _said(narrator: narration.Narrator, records: list[dict]) -> list[str]:
    lines: list[str] = []
    for record in records:
        said = narrator.feed(record)
        assert len(said) <= 1, said  # never more than one line for one record
        lines.extend(said)
    return lines


@pytest.mark.parametrize("shape", [_spine, _walker], ids=["spine", "walker"])
def test_one_line_per_phase_change_with_how_long_the_last_one_took(tmp_path, shape):
    records = [
        shape("executing", "prepare", minute=0),
        shape("executing", "survey", minute=1),
        shape("executing", "research_director", minute=2),
        shape("executing", "record_findings", minute=5),
        shape("executing", "strategy_director", minute=5),
        shape("executing", "design", minute=9),
        shape("executing", "gate_design_review", minute=12),
        shape("executing", "pick_corrections", minute=14),
        shape("executing", "emit", minute=14),
        shape("executing", "materialise", minute=20),
        shape("executing", "prepare_check", minute=20),
        shape("executing", "check", "health_checker", "code_reviewer", minute=22),
        shape("executing", "qa_judge", minute=30),
        shape("executing", "report", minute=31),
        shape("done", minute=33),
    ]
    assert _said(narration.Narrator(_run(tmp_path)), records) == [
        "refactory: started: setup",
        "refactory: setup done (1 min) · now: research",
        "refactory: research done (4 min) · now: design",
        "refactory: design done (9 min) · now: building, attempt 1",
        "refactory: building done (8 min) · now: reviews, 3 running",
        "refactory: reviews done (9 min) · now: delivery",
    ]


def test_a_self_check_send_back_says_the_attempt_and_what_it_found(tmp_path):
    narrator = narration.Narrator(_run(tmp_path))
    first = _said(narrator, [_spine("executing", "emit", minute=0),
                             _spine("executing", "materialise", minute=4),
                             _spine("executing", "prepare_check", minute=5)])
    assert first == ["refactory: started: building, attempt 1"]
    (tmp_path / SELF_CHECK_RECORD).write_text(json.dumps(
        {"attempt": 1, "outcome": "fixup", "failing_ids": ["t.py::a", "t.py::b"]}) + "\n")
    again = _said(narrator, [_spine("executing", "pick_corrections", minute=6),
                             _spine("executing", "emit", minute=6),
                             _spine("executing", "materialise", minute=8)])
    assert again == ["refactory: building, attempt 2: the self-check found 2 failing tests, fixing"]
    # A package's self-check names the stage that failed.
    (tmp_path / SELF_CHECK_RECORD).write_text(json.dumps(
        {"attempt": 1, "outcome": "fixup", "failing_ids": [], "stage": "smoke"}) + "\n")
    third = _said(narrator, [_spine("executing", "prepare_check", minute=9),
                             _spine("executing", "emit", minute=10)])
    assert third == ["refactory: building, attempt 3: the mode failed when run on the brief's "
                     "samples, fixing"]


def test_reviews_sending_the_build_back_is_a_new_attempt(tmp_path):
    lines = _said(narration.Narrator(_run(tmp_path)), [
        _spine("executing", "emit", minute=0),
        _spine("executing", "fork_qa", minute=5),
        _spine("executing", "check", "health_checker", minute=5),
        _spine("executing", "gate_check", minute=9),
        _spine("executing", "pick_corrections", minute=9),
        _spine("executing", "emit", minute=10),
    ])
    assert lines == [
        "refactory: started: building, attempt 1",
        # The fork opened alone; the line waits for the reviews to run, to say how many.
        "refactory: building done (5 min) · now: reviews, 2 running",
        "refactory: reviews done (4 min) · now: building, attempt 2 (the reviews sent it back)",
    ]


@pytest.mark.parametrize("record, runtime", [
    (_spine("waiting_user", "gate_strategy", minute=12), "spine"),
    (_walker("refused", "gate_strategy", minute=12, error="gate 'gate_strategy' is waiting for a person"),
     "walker"),
], ids=["spine", "walker"])
def test_a_run_waiting_at_a_gate_says_so_once_with_its_runtimes_command(tmp_path, record, runtime):
    """The spine's run is answered and continued by one `steer --resume`; the walker's main
    refuses `--resume` (`console` says to use its own), so it is answered, then continued
    with its own resume command."""
    narrator = narration.Narrator(_run(tmp_path, runtime=runtime))
    _said(narrator, [_spine("executing", "design", minute=3)])
    lines = _said(narrator, [record, record])
    steer = f"refactory steer --run {tmp_path} --verdict gate_strategy=proceed"
    command = (f"`{steer} --resume`" if runtime == "spine"
               else f"`{steer}`, then `python -m refactory_dsh.create --resume {tmp_path}`")
    assert lines == [f"refactory: design done (9 min) · waiting for you at the gate gate_strategy: "
                     f"approve it and continue with {command} (add --note \"...\" to correct it)"]


def test_a_gate_that_was_due_before_it_waited_is_one_change(tmp_path):
    """The spine records the approval gate as due, then as waiting for a person: one move
    into the approval, so the second line only says it waits."""
    lines = _said(narration.Narrator(_run(tmp_path)), [
        _spine("executing", "design", minute=0),
        _spine("ready", "gate_strategy", minute=5),
        _spine("waiting_user", "gate_strategy", minute=5),
    ])
    assert lines == [
        "refactory: started: design",
        "refactory: design done (5 min) · now: approval",
        f"refactory: waiting for you at the gate gate_strategy: approve it and continue with "
        f"`refactory steer --run {tmp_path} --verdict gate_strategy=proceed --resume` (add --note "
        "\"...\" to correct it)",
    ]


@pytest.mark.parametrize("record", [
    _spine("failed", "emit", minute=7, error="emit: the model timed out"),
    _spine("halted", "gate_check", minute=7, error="gate_check halted the run"),
    _walker("refused", "check", minute=7, error="V7: knob x is consumed by no node"),
], ids=["failed", "halted", "refused"])
def test_a_run_that_stops_says_nothing_more_here_its_ending_speaks(tmp_path, record):
    narrator = narration.Narrator(_run(tmp_path))
    _said(narrator, [_spine("executing", "design", minute=0)])
    assert _said(narrator, [record]) == []


def test_a_built_modes_steps_narrate_as_themselves_once_and_its_loop_by_round(tmp_path):
    """A built mode is not grouped into the authoring phases, even where its steps share
    their names (`emit`, `report`): a line the first time each step starts, then one line
    each time its loop goes round, never one per step of a round."""
    lines = _said(narration.Narrator(_run(tmp_path, mode="repro_test/write_test")), [
        _walker("executing", "prepare", minute=0),
        _walker("executing", "emit", minute=1),
        _walker("executing", "judge", minute=3),
        _walker("executing", "emit", minute=4),
        _walker("executing", "judge", minute=5),
        _walker("executing", "emit", minute=6),
        _walker("executing", "judge", minute=7),
        _walker("executing", "report", minute=8),
        _walker("done", minute=9),
    ])
    assert lines == ["refactory: started: prepare", "refactory: prepare done (1 min) · now: emit",
                     "refactory: emit done (2 min) · now: judge", "refactory: round 2: back at emit",
                     "refactory: round 3: back at emit", "refactory: judge done (5 min) · now: report"]


def test_the_runs_mode_is_read_once_the_run_is_prepared(tmp_path):
    """A walker main starts narrating before it prepares its run, so the run's mode is
    read when the first record comes, not when the narrator starts."""
    narrator = narration.Narrator(tmp_path)
    _run(tmp_path)
    assert _said(narrator, [_walker("executing", "survey")]) == ["refactory: started: research"]


def test_the_opening_router_is_setup_not_a_finished_design(tmp_path):
    lines = _said(narration.Narrator(_run(tmp_path, mode="default_pack/design")), [
        _spine("executing", "prepare", minute=0),
        _spine("executing", "route_refine_design", minute=1),
        _spine("executing", "research_director", minute=2),
    ])
    assert lines == ["refactory: started: setup", "refactory: setup done (2 min) · now: research"]


@pytest.mark.parametrize(("seconds", "said"), [
    (10, "under a minute"), (240, "4 min"), (3600, "1 h"), (3900, "1 h 5 min")])
def test_elapsed_reads_as_a_person_says_it(seconds, said):
    assert narration.elapsed(seconds) == said


def test_follow_prints_what_the_run_journals_while_it_runs_and_not_its_history(tmp_path):
    """The thread reads the journal as the run writes it; records from before it started
    (a resumed run's history) are not said again."""
    _run(tmp_path)
    live.emit(tmp_path, "graph_state", status="executing", running_nodes=["old_node"])
    out = io.StringIO()
    with narration.follow(tmp_path, stream=out, interval=0.05):
        live.emit(tmp_path, "graph_state", status="executing", running_nodes=["survey"])
        deadline = time.monotonic() + 10
        while "research" not in out.getvalue() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert out.getvalue() == "refactory: started: research\n"
        live.emit(tmp_path, "graph_state", status="executing", running_nodes=["design"])
    # Leaving reads the journal once more, so the last change is said before the ending.
    assert out.getvalue().splitlines() == ["refactory: started: research",
                                           "refactory: research done (under a minute) · now: design"]
    assert "old_node" not in out.getvalue()
    assert not [thread for thread in threading.enumerate() if thread.name == "refactory-narration"]


def test_follow_never_fails_the_run(tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("the journal is unreadable")

    monkeypatch.setattr(narration.Narrator, "poll", broken)
    out = io.StringIO()
    with narration.follow(Path(tmp_path), stream=out, interval=0.01):
        time.sleep(0.05)
    assert out.getvalue() == ""
