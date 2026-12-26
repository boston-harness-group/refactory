"""A later session of the agentic proposer reads what earlier sessions tried and noted
(`optim.session_memory`): end to end on the combo fixture with scripted agents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.loop.config import opaque_item_key
from refactory_dsh.optim import agentic, session_memory
from refactory_dsh.optim.agentic_workspace import GRAPH_OP, OK, REFUSED, SUBMISSION, SUBMIT, TRY
from refactory_dsh.optim.structure_memory import IN_POPULATION, structural_entries
from refactory_dsh.optim.types import Candidate, Rejection

from combo_mode import TEST, TRAIN, VAL
from test_agentic_proposer import (
    FIX, FIX3, MODE, NEW_STEP, Shell, _journal, _loop, _parts, _session_ok)

NOTES = "what the first session wrote down"
SUMMARY, FOLDER = session_memory.SUMMARY, session_memory.FOLDER


def _knob(shell: Shell, fix: dict[str, Any]) -> None:
    applied = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(fix))
    assert applied.returncode == OK, applied.stderr


def _text(shell: Shell, name: str) -> str:
    return (shell.cwd / name).read_text()


def _tries_then_submits(shell: Shell) -> None:
    """The parent, one change it drops, the change it submits; with its notes."""
    assert shell.run(TRY, "t1", "t2").returncode == OK
    _knob(shell, FIX3)
    assert shell.run(TRY, "t1", "t2").returncode == OK
    _knob(shell, FIX)
    assert shell.run(TRY, "t2", "t1").returncode == OK
    shell.submit(learned=NOTES)


def test_the_second_session_of_a_run_reads_the_firsts_tries_result_and_notes(tmp_path):
    """Two sessions in one run. The second one's workspace holds the first one's tries
    (the dropped one too) with each item's result beside the parent's, the change it
    submitted and what the run made of it, and, apart, its notes; its prompt points
    at the summary, and the first one's (nothing before it) does not."""
    seen: list[dict[str, Any]] = []

    def agent(shell: Shell) -> str:
        seen.append({"summary": (shell.cwd / SUMMARY).exists(),
                     "readme": _text(shell, "README.md")})
        if len(seen) == 1:
            _tries_then_submits(shell)
            return "submitted"
        seen[-1].update(
            text=_text(shell, SUMMARY), facts=shell.json(f"{FOLDER}/run/1/session.json"),
            notes=_text(shell, f"{FOLDER}/run/1/notes.md"),
            record=shell.json(f"{FOLDER}/run/1/tries/3/t2.json"))
        return ""

    loop, model = _loop(tmp_path, agent, epochs=2)
    _session_ok(model)
    first, second = seen
    child = loop.population[1]
    assert not first["summary"] and SUMMARY not in model.sessions[0]["prompt"]
    assert f"`{SUMMARY}`" not in first["readme"] and f"`{SUMMARY}`" in second["readme"]
    assert f"`{SUMMARY}` there is what the\nsessions before this one tried" in (
        model.sessions[1]["prompt"])
    for said in (model.sessions[0]["prompt"], first["readme"]):
        assert "`learned`" in said  # every session may leave its notes
    lines = second["text"].splitlines()
    parent = "(the parent: failed, score 0.0)"
    start = lines.index(f"## Session 1 of this run, on parent `{loop.population[0].id}` "
                        f"(`{FOLDER}/run/1/`)")
    assert lines[start + 2:start + 8] == [
        "From the run's records:",
        f"- try 1: the parent, no edit applied: `t1` failed, score 0.0 {parent}; "
        f"`t2` failed, score 0.0 {parent}",
        f"- try 2: set_knob `solve__system_prompt` (not submitted): `t1` failed, score 0.0 "
        f"{parent}; `t2` failed, score 0.0 {parent}",
        f"- try 3: set_knob `solve__system_prompt` (the change it submitted): `t2` passed, "
        f"score 1.0 {parent}; `t1` failed, score 0.0 {parent}",
        "- it submitted: set_knob `solve__system_prompt`",
        f"- what the run made of it: candidate `{child.id}`: set_knob "
        "`solve__system_prompt`. Status: passed the trial on 1 item(s); in the population. "
        "Against its parent on the 13 items both were scored on (train 13): fixed t2, v2, "
        "x2; broken none; unchanged 10."]
    # The notes: after the records, under their own line, never among them.
    assert lines[start + 9:start + 12] == [
        "That session's own notes (its opinion, not a record; it can be wrong):", "",
        f"> {NOTES}"]
    assert NOTES in second["notes"] and "opinion" in second["notes"]
    assert NOTES not in json.dumps(second["facts"])
    assert [(t["try"], t["submitted"], [e.get("patch", [{}])[0].get("content") for e in t["edits"]])
            for t in second["facts"]["tries"]] == [
                (1, False, []), (2, False, [" fix:c3"]), (3, True, [" fix:c2"])]
    assert second["facts"]["result"]["candidate"] == child.id
    assert second["record"]["id"] == "t2" and second["record"]["passed"] is True
    assert _journal(loop, "agentic_session")[0]["learned"] == NOTES


def test_a_session_that_withdraws_leaves_its_notes(tmp_path):
    """A submission holding notes and no edits proposes nothing, is taken as the
    session's answer (no last turn, though edits were left applied), and its notes
    and tries reach the next session."""
    seen: list[str] = []

    def agent(shell: Shell) -> str:
        if seen:
            seen.append(_text(shell, SUMMARY))
            return ""
        seen.append("")
        _knob(shell, FIX3)
        assert shell.run(TRY, "t1").returncode == OK
        (shell.cwd / SUBMISSION).write_text(json.dumps({"learned": NOTES}))
        checked = shell.run(SUBMIT)
        assert checked.returncode == REFUSED and "nothing to submit" in checked.stderr
        assert "its `learned` is kept" in checked.stderr
        return "withdrawn"

    loop, model = _loop(tmp_path, agent, epochs=2)
    _session_ok(model)
    assert len(model.sessions) == 2, "no last turn for a session that withdrew"
    first = _journal(loop, "agentic_session")[0]
    assert first["outcome"] == "none" and first["learned"] == NOTES
    assert "last_turn" not in first and len(loop.population) == 1
    assert ("- try 1: set_knob `solve__system_prompt`: `t1` failed, score 0.0 "
            "(the parent: failed, score 0.0)") in seen[1]
    assert "- it submitted no change: the session ended and its submission.json holds no change" in seen[1]
    assert f"> {NOTES}" in seen[1]


def test_a_run_given_an_earlier_runs_history_reads_its_sessions(tmp_path):
    """A structure-step run with ``memory_from`` naming an earlier run: its first
    session reads the earlier run's session (tries, submission, what that run made of
    it, notes) beside nothing of its own."""
    def adds(shell: Shell) -> str:
        applied = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
        assert applied.returncode == OK, applied.stderr
        assert shell.run(TRY, "t1", "t2").returncode == OK
        shell.submit(addresses="scripted", flow_change="a check after solve",
                     prediction="no item breaks", learned=NOTES)
        return "one addition"

    options = {"variants": 1, "removals": 0}
    earlier, model = _loop(tmp_path / "a", adds, strategy="structure_step", batch_size=4,
                           strategy_options=options)
    _session_ok(model)
    kept = earlier.population[1]
    seen: list[dict[str, Any]] = []

    def reads(shell: Shell) -> str:
        seen.append({"text": _text(shell, SUMMARY),
                     "names": sorted(str(p.relative_to(shell.cwd))
                                     for p in (shell.cwd / FOLDER).rglob("*") if p.is_file())})
        return ""

    _loop(tmp_path / "b", reads, strategy="structure_step", batch_size=4,
          strategy_options={**options, "memory_from": str(earlier.root)})
    (first,) = seen
    assert first["names"] == [f"{FOLDER}/earlier-1/1/{name}" for name in (
        "notes.md", "session.json", "tries/1/t1.json", "tries/1/t2.json")]
    assert (f"## Session 1 of the earlier run `{earlier.root}`, on parent "
            f"`{earlier.population[0].id}` (`{FOLDER}/earlier-1/1/`)") in first["text"]
    assert ("- try 1: insert `extra_check` after `solve` (the change it submitted): "
            "`t1` failed, score 0.0 (the parent: failed, score 0.0); ") in first["text"]
    assert (f"- what the run made of it: candidate `{kept.id}`: insert `extra_check` after "
            "`solve`. Steps added: `extra_check` (agent), `extra_check_inputs` (op). Status: "
            "passed the trial on 1 item(s); kept by the structure step; not scored (trial "
            "run only).") in first["text"]
    assert first["text"] and f"> {NOTES}" in first["text"]


def test_with_the_switch_off_a_session_is_told_nothing_and_leaves_nothing(tmp_path):
    """``session_memory: false``: no summary, no folder, no word of either in the prompt
    or the README, and a ``learned`` in the submission is not kept. The prompt is the
    instructions with nothing added."""
    seen: list[dict[str, Any]] = []

    def agent(shell: Shell) -> str:
        seen.append({"names": sorted(p.name for p in shell.cwd.iterdir()),
                     "readme": _text(shell, "README.md")})
        _knob(shell, FIX if len(seen) == 1 else FIX3)
        shell.submit(learned=NOTES)
        return ""

    loop, model = _loop(tmp_path, agent, epochs=2, options={"session_memory": False})
    _session_ok(model)
    assert len(seen) == 2
    for look, session in zip(seen, model.sessions):
        assert SUMMARY not in look["names"] and FOLDER not in look["names"]
        for said in (look["readme"], session["prompt"]):
            assert "`learned`" not in said and SUMMARY not in said
    assert not any("learned" in entry for entry in _journal(loop, "agentic_session"))
    assert not list(loop.root.glob(f"proposer/sessions/*/{session_memory.PARENT_ITEMS}"))
    with pytest.raises(ValueError, match="session_memory must be true or false"):
        agentic.AgenticOptimizer(object(), session_memory="no")


def test_val_results_are_shown_under_the_runs_opaque_keys(tmp_path):
    """A run with val and test parts, second epoch: what the run made of the first
    session's change is shown with its val score and effect, each val item under the
    run's opaque key; no val or test id is anywhere in the workspace."""
    held_out = re.compile(r"\b(?:" + "|".join(VAL + TEST) + r")\b")
    seen: list[dict[str, Any]] = []

    def agent(shell: Shell) -> str:
        files = [path for path in shell.cwd.rglob("*") if path.is_file()]
        seen.append({"leaks": [str(path) for path in files
                               if held_out.search(path.read_text(errors="replace"))],
                     "text": _text(shell, SUMMARY) if (shell.cwd / SUMMARY).exists() else ""})
        _knob(shell, FIX if len(seen) == 1 else FIX3)
        shell.submit()
        return ""

    loop, model = _loop(tmp_path, agent, epochs=2, val_gate=True, selection="single",
                        parts_manifest=_parts(tmp_path))
    _session_ok(model)
    v2 = opaque_item_key("v2", loop.item_key_secret)
    assert [look["leaks"] for look in seen] == [[], []]
    assert "scored, val 0.25 (its parent 0)" in seen[1]["text"]
    assert f"(train 6, val 4): fixed t2, {v2}; broken none; unchanged 8." in seen[1]["text"]


# ── the parts, alone ───────────────────────────────────────────────────────


def _kept(run: Path, number: int, record: dict[str, Any],
          tries: list[dict[str, Any]] = ()) -> None:
    folder = run / "proposer" / "sessions" / str(number)
    folder.mkdir(parents=True)
    (folder / "session.json").write_text(json.dumps({"parent": "p", **record}))
    for index, summary in enumerate(tries, 1):
        (folder / "tries" / str(index)).mkdir(parents=True)
        (folder / "tries" / str(index) / "summary.json").write_text(json.dumps(summary))
        for row in summary["items"]:
            (folder / "tries" / str(index) / f"{row['id']}.json").write_text(
                json.dumps({"id": row["id"], "score": row["score"]}))


def test_the_summary_has_a_size_limit_and_says_what_it_left_out(tmp_path):
    """Newest first within `SUMMARY_CHARS`; the sessions that do not fit are counted and
    left to their folders, which hold every one. Notes are cut at `LEARNED_CHARS`."""
    long = "n" * (session_memory.LEARNED_CHARS + 50)
    for number in range(1, 9):
        _kept(tmp_path, number, {"learned": long})
    entries = session_memory.session_entries(tmp_path, [], {"t1"})
    assert all(len(entry["notes"]) == session_memory.LEARNED_CHARS + len(" [cut]")
               for entry in entries)
    written: dict[str, str] = {}
    assert session_memory.write(entries, written.__setitem__, {"t1"}) == 8
    text = written[SUMMARY]
    assert len(text) <= session_memory.SUMMARY_CHARS
    shown = re.findall(r"^## Session (\d+) ", text, re.M)
    assert shown == ["8", "7", "6", "5"][:len(shown)] and 0 < len(shown) < 8
    assert (f"{8 - len(shown)} older session(s) are not summarised here (this file holds at "
            f"most {session_memory.SUMMARY_CHARS} characters)") in text
    assert all(f"{FOLDER}/run/{number}/notes.md" in written for number in range(1, 9))


def test_a_try_row_is_shown_for_this_runs_train_items_only(tmp_path):
    """An earlier run's try may name an item that is not a train item of the run
    reading it: its row and its record are left out, and counted."""
    rows = [{"id": "t1", "score": 1.0, "passed": True}, {"id": "zz", "score": 0.0, "passed": False}]
    _kept(tmp_path, 1, {}, [{"edits": [{"op": "set_knob", "name": "k"}], "items": rows}])
    entries = session_memory.session_entries(tmp_path, [], {"t1"}, label="/runs/old")
    written: dict[str, str] = {}
    session_memory.write(entries, written.__setitem__, {"t1"})
    assert not [name for name, text in written.items() if "zz" in name or "zz" in text]
    assert "`t1` passed, score 1.0; 1 item(s) outside this run's training part not shown" in (
        written[SUMMARY])
    assert f"{FOLDER}/earlier-1/1/tries/1/t1.json" in written


def test_a_submission_is_matched_to_the_change_with_its_edits_once(tmp_path):
    """Two sessions that submitted the same edits: the first refused, the second not.
    Each gets its own result, in the run's order; one with other edits gets none."""
    edit = {"op": "set_knob", "name": "k", "patch": []}
    for number, submitted in enumerate(([edit], [edit], [{"op": "set_knob", "name": "other"}]), 1):
        _kept(tmp_path, number, {"submitted": submitted})
    results = [{"edits": [edit], "refused": True, "refusal_text": "E-x"},
               {"edits": [edit], "refused": False, "candidate": "c9"}]
    one, two, three = session_memory.session_entries(tmp_path, results, set())
    assert (one["result"], two["result"], three["result"]) == (results[0], results[1], None)


def test_changes_that_are_not_structural_are_listed_only_when_asked():
    """`structural_entries` as the one-call request reads it lists structural changes
    only; ``every`` adds the knob-only candidate and refusal."""
    knob = {"op": "set_knob", "name": "k", "patch": []}
    population = [Candidate(id="seed", parent=None, state={}, edits=[]),
                  Candidate(id="c1", parent="seed", state={}, edits=[knob])]
    refused = [Rejection(attempt=1, edit=knob, reasons=["E-x"])]
    args = (population, refused, {}, {}, {})
    assert structural_entries(*args, kept=IN_POPULATION) == []
    listed = structural_entries(*args, kept=IN_POPULATION, every=True)
    assert [(e["refused"], e.get("candidate")) for e in listed] == [(True, None), (False, "c1")]
