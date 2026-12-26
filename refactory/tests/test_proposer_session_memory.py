"""A later session of the agentic proposer reads what earlier sessions tried and noted
(`optim.session_memory`): end to end on the combo fixture with scripted agents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.loop.config import opaque_item_key
from refactory_dsh.loop.workbench import Workbench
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


def test_the_second_session_of_a_run_reads_the_firsts_tries_result_and_notes(
        tmp_path, monkeypatch):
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

    # The parent has no result on one train item: the workspace still names it.
    results = Workbench.results
    monkeypatch.setattr(Workbench, "results", lambda self, candidate: (
        [r for r in results(self, candidate)[0] if r.get("id") != "t6"],
        results(self, candidate)[1]))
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
    parent = "(parent failed 0)"
    start = lines.index(f"## Session 1 of this run, on parent `{loop.population[0].id}` "
                        f"(`{FOLDER}/run/1/`)")
    assert lines[start + 2:start + 6] == [
        f"- try 1: the parent, no edit applied: `t1` failed 0 {parent}; "
        f"`t2` failed 0 {parent}",
        f"- try 2: set_knob `solve__system_prompt`: `t1` failed 0 "
        f"{parent}; `t2` failed 0 {parent}",
        f"- try 3: the change it submitted: `t2` passed 1 (parent failed 0); "
        f"`t1` failed 0 {parent}",
        f"- it submitted, and the run made of it: candidate `{child.id}`: set_knob "
        "`solve__system_prompt`. Status: passed the trial on 1 item(s); in the population. "
        "Against its parent on the 13 items both were scored on (train 13): fixed t2, v2, "
        "x2; broken none; unchanged 10."]
    # The notes: after the records, under their own line, never among them.
    assert lines[start + 7:start + 10] == [
        "That session's own notes, quoted (its opinion, not a record; it can be wrong):", "",
        f'> "{NOTES}"']
    assert NOTES in second["notes"] and "opinion" in second["notes"]
    assert NOTES not in json.dumps(second["facts"])
    assert [(t["try"], t["submitted"], [e.get("patch", [{}])[0].get("content") for e in t["edits"]])
            for t in second["facts"]["tries"]] == [
                (1, False, []), (2, False, [" fix:c3"]), (3, True, [" fix:c2"])]
    assert second["facts"]["result"]["candidate"] == child.id
    assert second["record"]["id"] == "t2" and second["record"]["passed"] is True
    assert _journal(loop, "agentic_session")[0]["learned"] == NOTES
    # What the run keeps of a session lists every item its workspace named.
    held = json.loads((loop.root / "proposer/sessions/1" / session_memory.PARENT_ITEMS).read_text())
    assert sorted(held) == sorted(loop._train_ids())
    assert (held["t1"], held["t6"]) == ({"score": 0.0, "passed": False},
                                        {"score": None, "passed": None})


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
    assert ("- try 1: set_knob `solve__system_prompt`: `t1` failed 0 "
            "(parent failed 0)") in seen[1]
    assert "- it submitted no change: the session ended and its submission.json holds no change" in seen[1]
    assert f'> "{NOTES}"' in seen[1]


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
    # Its kept list names every item its workspace named, with a parent result or not.
    held = json.loads((earlier.root / "proposer/sessions/1"
                       / session_memory.PARENT_ITEMS).read_text())
    assert sorted(held) == sorted(earlier._train_ids())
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
    assert f"\n`earlier-1` is the earlier run `{earlier.root}`.\n" in first["text"]
    assert (f"## Session 1 of `earlier-1`, on parent "
            f"`{earlier.population[0].id}` (`{FOLDER}/earlier-1/1/`)") in first["text"]
    assert ("- try 1: the change it submitted: "
            "`t1` failed 0 (parent failed 0)") in first["text"]
    assert (f"- it submitted, and the run made of it: candidate `{kept.id}`: insert `extra_check` after "
            "`solve`. Steps added: `extra_check` (agent), `extra_check_inputs` (op). Status: "
            "passed the trial on 1 item(s); kept by the structure step; not scored (trial "
            "run only).") in first["text"]
    assert first["text"] and f'> "{NOTES}"' in first["text"]


def test_an_earlier_run_that_saw_items_held_out_here_is_not_carried_at_all(tmp_path, capsys):
    """The earlier run trained on every item; this run holds some of them out. Nothing
    of the earlier run's sessions reaches a session here: no fact, no note (free text
    that names a held-out item), no file. The summary says so, and the run says so once,
    in its output and its journal, however many sessions it has."""
    def notes(shell: Shell) -> str:
        _knob(shell, FIX)
        assert shell.run(TRY, "v2", "t1").returncode == OK
        shell.submit(learned="the answer of v2 is OK:v2")
        return ""

    earlier, model = _loop(tmp_path / "a", notes)
    _session_ok(model)
    assert session_memory.seen_items(earlier.root) >= {"v2", "x1", "t1"}
    held_out = re.compile(r"\b(?:" + "|".join(VAL + TEST) + r")\b")
    seen: list[dict[str, Any]] = []

    def reads(shell: Shell) -> str:
        files = [path for path in shell.cwd.rglob("*") if path.is_file()]
        seen.append({"leaks": [str(path) for path in files
                               if held_out.search(path.read_text(errors="replace"))],
                     "folders": sorted(p.name for p in (shell.cwd / FOLDER).iterdir())
                     if (shell.cwd / FOLDER).exists() else [],
                     "text": _text(shell, SUMMARY)})
        if len(seen) == 1:
            applied = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
            assert applied.returncode == OK, applied.stderr
            shell.submit(addresses="scripted", flow_change="a check", prediction="none breaks")
        return ""

    capsys.readouterr()
    loop, model = _loop(tmp_path / "b", reads, strategy="structure_step", batch_size=4,
                        parts_manifest=_parts(tmp_path),
                        strategy_options={"variants": 2, "removals": 0,
                                          "memory_from": str(earlier.root)})
    _session_ok(model)
    assert len(seen) == 2
    why = "7 of the 13 item(s) its sessions could see are not training items of this run"
    said = (f"Nothing of the sessions of the earlier run `{earlier.root}` is here: {why}.")
    for look in seen:
        assert look["leaks"] == [] and said in look["text"]
        assert "earlier-1" not in look["folders"] and "the answer of" not in look["text"]
    assert seen[0]["folders"] == [] and seen[1]["folders"] == ["run"]
    assert [(e["run"], e["why"]) for e in _journal(loop, "sessions_not_carried")] == [
        (str(earlier.root), why)]
    assert capsys.readouterr().err.count("are not shown to this run's proposer") == 1


def test_an_earlier_run_whose_items_cannot_be_read_is_not_carried(tmp_path):
    """What an earlier run's sessions could see is established by its split
    (``parts.json``) or by every session's own list of its workspace's items; tries and
    train records alone name some of them only, so they establish nothing, and nothing
    is carried. One whose items are all train items here is carried."""
    unknown = "which items its sessions could see cannot be read from its folder"
    stripped = tmp_path / "stripped"
    _kept(stripped, 1, {"learned": "the answer of v2 is OK:v2"},
          [{"edits": [], "items": [{"id": "t1", "score": 0.0, "passed": False}]}])
    (stripped / "journal.jsonl").write_text(
        json.dumps({"event": "try", "items": ["t1"]}) + "\n"
        + json.dumps({"event": "train_records", "id": "c", "records": [{"id": "t1"}]}) + "\n")
    assert session_memory.seen_items(stripped) is None
    assert session_memory.not_carried(stripped, {"t1", "t2"}) == unknown
    # Each session's own list establishes it: all of them, or none.
    _kept(stripped, 2, {})
    held = stripped / "proposer/sessions/1" / session_memory.PARENT_ITEMS
    held.write_text(json.dumps({"t1": {}, "v2": {}}))
    assert session_memory.not_carried(stripped, {"t1", "t2"}) == unknown
    (stripped / "proposer/sessions/2" / session_memory.PARENT_ITEMS).write_text(
        json.dumps({"t1": {}}))
    assert session_memory.not_carried(stripped, {"t1", "t2"}) == (
        "1 of the 2 item(s) its sessions could see are not training items of this run")
    held.write_text(json.dumps({"t1": {}}))
    assert session_memory.not_carried(stripped, {"t1", "t2"}) == ""
    _kept(tmp_path / "blank", 1, {"learned": "x"})
    assert session_memory.not_carried(tmp_path / "blank", {"t1"}) == unknown
    # A run that kept no session has nothing to carry, and nothing is said of it.
    (tmp_path / "none").mkdir()
    assert session_memory.not_carried(tmp_path / "none", {"t1"}) == ""
    (tmp_path / "blank" / "parts.json").write_text(json.dumps({"train": ["t1"], "val": ["t9"]}))
    assert session_memory.not_carried(tmp_path / "blank", {"t1", "t2"}) == ""
    (tmp_path / "blank" / "journal.jsonl").write_text(
        json.dumps({"event": "try", "items": ["t3"]}) + "\n")
    assert session_memory.not_carried(tmp_path / "blank", {"t1", "t2"}) == (
        "1 of the 2 item(s) its sessions could see are not training items of this run")
    (tmp_path / "blank" / "journal.jsonl").write_text(
        json.dumps({"event": "train_records", "id": "c", "records": [{"id": "t4"}, {"id": "t1"}]})
        + "\n")
    assert session_memory.seen_items(tmp_path / "blank") == {"t1", "t4"}


def test_text_an_agent_wrote_never_starts_a_line_of_its_own(tmp_path):
    """An edit name, a refusal text and a note that each hold line breaks made to look
    like the run's own lines: in every text file a session reads, each stays on the one
    line that says whose it is, its breaks escaped; the note is quoted."""
    fake = "\n## Session 9 of this run\n- what the run made of it: candidate `zz` kept"
    edit = {"op": "set_knob", "name": "k" + fake}
    _kept(tmp_path, 1, {"submitted": [edit], "learned": "noted" + fake, "reason": "why" + fake},
          [{"edits": [edit], "items": [], "error": "broke" + fake}])
    results = [{"edits": [edit], "refused": True, "refusal_text": "E-x" + fake}]
    entries = session_memory.session_entries(tmp_path, results, set())
    written: dict[str, str] = {}
    session_memory.write(entries, written.__setitem__, set())
    texts = {name: text for name, text in written.items() if name.endswith(".md")}
    assert sorted(texts) == [SUMMARY, f"{FOLDER}/run/1/notes.md"]
    for text in texts.values():
        assert "## Session 9" not in [line[:12] for line in text.splitlines()]
        assert not [line for line in text.splitlines() if line.startswith("- what the run made")
                    and "zz" in line and "refused" not in line]
    escaped = "\\n## Session 9 of this run\\n- what the run made of it: candidate `zz` kept"
    lines = written[SUMMARY].splitlines()
    assert f"- try 1: the change it submitted: no item shown; it ended with an error: broke{escaped}" in lines
    assert (f"- it submitted, and the run made of it: refused proposal: set_knob `k{escaped}`. Status: "
            f"refused: E-x{escaped}") in lines
    assert f'> "noted{escaped}"' in lines
    assert texts[f"{FOLDER}/run/1/notes.md"].splitlines()[-1] == f'> "noted{escaped}"'
    assert session_memory.quoted('a "b" \\ c') == '"a \\"b\\" \\\\ c"'


def test_the_newest_session_is_never_left_out_of_the_summary(tmp_path):
    """One session with more tries than the summary has room for: it is there, with its
    last tries, saying how many it does not list; the file keeps its limit."""
    rows = [{"id": f"t{n}", "score": 0.0, "passed": False} for n in range(1, 5)]
    edit = {"op": "set_knob", "name": "solve__system_prompt_" + "x" * 300}
    _kept(tmp_path, 1, {"learned": NOTES}, [{"edits": [edit], "items": rows}] * 14)
    train = {row["id"] for row in rows}
    entries = session_memory.session_entries(tmp_path, [], train)
    written: dict[str, str] = {}
    session_memory.write(entries, written.__setitem__, train)
    text = written[SUMMARY]
    assert len(text) <= session_memory.SUMMARY_CHARS
    assert "## Session 1 of this run" in text and f'> "{NOTES}"' in text
    listed = [int(n) for n in re.findall(r"^- try (\d+):", text, re.M)]
    assert listed and listed == list(range(15 - len(listed), 15)), "its last tries"
    assert (f"- its first {14 - len(listed)} of 14 tries are not listed: see "
            f"`{FOLDER}/run/1/session.json`") in text
    assert "older session(s)" not in text
    # Notes alone over the room: cut, and said.
    session_memory_chars = session_memory.SUMMARY_CHARS
    try:
        session_memory.SUMMARY_CHARS = 1000
        short = session_memory.summary(entries, {"": "run"})
    finally:
        session_memory.SUMMARY_CHARS = session_memory_chars
    assert len(short) <= 1000 and short.rstrip().endswith(
        f"[cut here to keep this file short: the rest is in `{FOLDER}/run/1/`]")


def test_copied_try_records_have_a_cap_and_what_is_left_out_is_named(tmp_path, monkeypatch):
    """A record over `RECORD_BYTES`, and the ones past `RECORDS_BYTES` in all, are not
    copied: `omitted.json` names each with its size. The newest session's come first."""
    rows = [{"id": "t1", "score": 0.0, "passed": False}, {"id": "t2", "score": 0.0, "passed": False}]
    for number in (1, 2):
        _kept(tmp_path, number, {}, [{"edits": [], "items": rows}])
    big = tmp_path / "proposer/sessions/2/tries/1/t2.json"
    big.write_text(json.dumps({"id": "t2", "pad": "x" * 500}))
    monkeypatch.setattr(session_memory, "RECORD_BYTES", 300)
    monkeypatch.setattr(session_memory, "RECORDS_BYTES", 70)
    written: dict[str, str] = {}
    session_memory.write(session_memory.session_entries(tmp_path, [], {"t1", "t2"}),
                         written.__setitem__, {"t1", "t2"})
    copied = [name for name in written if "/tries/" in name]
    assert copied == [f"{FOLDER}/run/2/tries/1/t1.json", f"{FOLDER}/run/1/tries/1/t1.json"]
    omitted = json.loads(written[f"{FOLDER}/{session_memory.OMITTED}"])
    assert [entry["file"] for entry in omitted] == [
        f"{FOLDER}/run/2/tries/1/t2.json", f"{FOLDER}/run/1/tries/1/t2.json"]
    assert omitted[0]["bytes"] > 300
    assert "300 bytes, or past 70 bytes in all" in written[SUMMARY]
    # With room in all, the one record over its own cap is still left out.
    monkeypatch.setattr(session_memory, "RECORDS_BYTES", 10_000)
    written.clear()
    session_memory.write(session_memory.session_entries(tmp_path, [], {"t1", "t2"}),
                         written.__setitem__, {"t1", "t2"})
    assert [entry["file"] for entry in json.loads(
        written[f"{FOLDER}/{session_memory.OMITTED}"])] == [f"{FOLDER}/run/2/tries/1/t2.json"]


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
    assert "`t1` passed 1 (parent not recorded); 1 item(s) outside this run's training part not shown" in (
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


def test_a_no_change_answer_is_shown_as_that_answer_with_its_reason_quoted(tmp_path):
    """A session that answered that no change is worth judging is shown as having
    answered so, its reason quoted on one line; not as one that failed to submit."""
    _kept(tmp_path, 1, {"outcome": "no_change", "no_change": 'none "helped"'})
    _kept(tmp_path, 2, {"outcome": "none", "reason": "it wrote no submission.json"})
    written: dict[str, str] = {}
    session_memory.write(session_memory.session_entries(tmp_path, [], set()),
                         written.__setitem__, set())
    lines = written[SUMMARY].splitlines()
    assert ('- it answered that no change it tried is worth judging, and gave as its '
            'reason: "none \\"helped\\""') in lines
    assert "- it submitted no change: it wrote no submission.json" in lines


# ── a try's row: the Task's components, and the parent beside them ─────────


def _old_run(run: Path, *, journal: bool = True, record: bool = True) -> None:
    """A session kept before a try's row held components or the parent's result: its
    summary has score and pass flag only, its item record has the components, and the
    parent's train records are in the run's journal."""
    _kept(run, 1, {"parent": "seed", "submitted": [{"op": "set_knob", "name": "k"}]}, [
        {"edits": [{"op": "set_knob", "name": "k"}],
         "items": [{"id": "t1", "score": 0.0, "passed": False}]}])
    item = run / "proposer" / "sessions" / "1" / "tries" / "1" / "t1.json"
    if record:
        item.write_text(json.dumps({"id": "t1", "score": 0.0, "passed": False,
                                    "metrics": {"accuracy": 0.0},
                                    "components": {"shape": 0.9714, "values": 0.25}}))
    else:
        item.unlink()
    if journal:
        (run / "journal.jsonl").write_text(
            "not json\n" + json.dumps({"event": "train_records", "id": "other", "records": [
                {"id": "t1", "score": 1.0, "passed": True}]}) + "\n"
            + json.dumps({"event": "train_records", "id": "seed", "records": [
                {"id": "t1", "score": 0.0, "passed": False,
                 "components": {"shape": 0.5, "values": 0.25}},
                {"id": "t1", "score": 1.0, "passed": True}]}) + "\n")


def _summary_of(run: Path) -> tuple[dict[str, Any], str]:
    entries = session_memory.session_entries(run, [], {"t1"})
    written: dict[str, str] = {}
    session_memory.write(entries, written.__setitem__, {"t1"})
    return entries[0]["tries"][0]["items"][0], written[SUMMARY]


def test_an_earlier_sessions_try_shows_components_and_the_parent_from_the_runs_records(tmp_path):
    row, text = _summary_of((_old_run(tmp_path), tmp_path)[1])
    assert row == {"id": "t1", "score": 0.0, "passed": False, "metrics": {"accuracy": 0.0},
                   "components": {"shape": 0.9714, "values": 0.25},
                   "parent": {"recorded": True, "score": 0.0, "passed": False,
                              "components": {"shape": 0.5, "values": 0.25}}}
    assert ("- try 1: the change it submitted: `t1` failed 0 (parent failed 0): "
            "shape 0.9714 (0.5), values 0.25 (0.25)\n") in text


@pytest.mark.parametrize("journal, record, said", [
    (False, True, "`t1` failed 0 (parent not recorded): shape 0.9714, values 0.25"),
    (True, False, "`t1` failed 0 (parent failed 0): shape not recorded (0.5), "
                  "values not recorded (0.25)"),
    (False, False, "`t1` failed 0 (parent not recorded): components not recorded"),
])
def test_what_the_records_do_not_hold_is_said_as_not_recorded(tmp_path, journal, record, said):
    _old_run(tmp_path, journal=journal, record=record)
    row, text = _summary_of(tmp_path)
    assert f"- try 1: the change it submitted: {said}\n" in text
    assert row["parent"]["recorded"] is journal and ("parts_recorded" in row) is not record


def test_a_try_row_that_holds_the_parent_and_the_components_is_shown_as_it_is(tmp_path):
    """As a session's `summary.json` has them now: nothing is read from elsewhere, and a
    parent it says has no record is said so. A Task without components shows its metrics."""
    rows = [{"id": "t1", "score": 0.5, "passed": False, "metrics": {"accuracy": 0.5},
             "parent": {"recorded": True, "score": 1.0, "passed": True,
                        "metrics": {"accuracy": 1.0}}},
            {"id": "t2", "score": 0.0, "passed": False, "components": {"shape": 0.3},
             "parent": {"recorded": False}}]
    _kept(tmp_path, 1, {"parent": "seed"}, [{"edits": [], "items": rows}])
    (tmp_path / "journal.jsonl").write_text(json.dumps({
        "event": "train_records", "id": "seed",
        "records": [{"id": "t2", "score": 1.0, "passed": True}]}) + "\n")
    entries = session_memory.session_entries(tmp_path, [], {"t1", "t2"})
    assert [row["parent"] for row in entries[0]["tries"][0]["items"]] == [
        rows[0]["parent"], {"recorded": False}]
    text = session_memory.summary(entries, {"": "run"})
    assert ("- try 1: the parent, no edit applied: `t1` failed 0.5 (parent passed 1): "
            "accuracy 0.5 (1); `t2` failed 0 (parent not recorded): shape 0.3\n") in text


def test_what_a_session_kept_of_the_parent_is_used_when_the_journal_has_none(tmp_path):
    _old_run(tmp_path, journal=False)
    (tmp_path / "proposer/sessions/1" / session_memory.PARENT_ITEMS).write_text(
        json.dumps({"t1": {"score": 1.0, "passed": True}, "t2": {"score": None, "passed": None}}))
    row, text = _summary_of(tmp_path)
    assert row["parent"] == {"recorded": True, "score": 1.0, "passed": True}
    # An item its workspace only named, with no result of the parent's: not recorded.
    (tmp_path / "proposer/sessions/1" / session_memory.PARENT_ITEMS).write_text(
        json.dumps({"t1": {"score": None, "passed": None}}))
    assert _summary_of(tmp_path)[0]["parent"] == {"recorded": False}
    assert "`t1` failed 0 (parent passed 1): shape 0.9714 (not recorded), values 0.25 (not recorded)" in text


def test_sessions_that_do_not_all_fit_whole_list_fewer_tries_and_none_is_dropped(tmp_path):
    """Six sessions whose tries do not all fit: every session is in the summary with what
    it submitted; the one listing the most tries gives its earliest up first, the oldest
    of those, and each says how many it does not list."""
    edit = {"op": "set_knob", "name": "solve__system_prompt_" + "x" * 60}
    rows = [{"id": f"t{n}", "score": 0.0, "passed": False, "components": {"shape": 0.5},
             "parent": {"recorded": True, "score": 0.0, "passed": False,
                        "components": {"shape": 0.25}}} for n in (1, 2, 3, 4)]
    train = {row["id"] for row in rows}
    for number, tries in enumerate((3, 3, 4, 2, 3, 3), 1):
        _kept(tmp_path, number, {"submitted": [edit]}, [{"edits": [edit], "items": rows}] * tries)
    entries = session_memory.session_entries(tmp_path, [], train)
    text = session_memory.summary(entries, {"": "run"})
    assert len(text) <= session_memory.SUMMARY_CHARS and "older session(s)" not in text
    assert re.findall(r"^## Session (\d+) ", text, re.M) == ["6", "5", "4", "3", "2", "1"]
    assert text.count("- it submitted: set_knob") == 6
    listed = {int(number): len(re.findall(r"^- try \d+:", block, re.M))
              for number, block in re.findall(r"^## Session (\d+) (.*?)(?=^## |\Z)", text,
                                              re.M | re.S)}
    assert sum(listed.values()) < 18 and max(listed.values()) - min(listed.values()) <= 1
    assert listed[1] <= listed[6] and listed[3] <= listed[6]
    for number, total in zip(range(1, 7), (3, 3, 4, 2, 3, 3)):
        assert (f"- its first {total - listed[number]} of {total} tries are not listed: see "
                f"`{FOLDER}/run/{number}/session.json`" in text) is (listed[number] < total)
        assert f"- try {total}: the change it submitted: `t1` failed 0 (parent failed 0): shape 0.5 (0.25)" in text or not listed[number]


def test_with_many_sessions_the_newest_keep_their_last_try_and_the_oldest_are_counted(tmp_path):
    """Thirty sessions of three tries: they cannot all be in the summary even with no try
    listed. The newest ones are, each with its last try; the oldest are counted and left
    to their folders. None is shown stripped of every try to make room for an older one."""
    edit = {"op": "set_knob", "name": "solve__system_prompt"}
    rows = [{"id": "t1", "score": 0.0, "passed": False, "components": {"shape": 0.5},
             "parent": {"recorded": True, "score": 0.0, "passed": False,
                        "components": {"shape": 0.25}}}]
    for number in range(1, 31):
        _kept(tmp_path, number, {"submitted": [edit]}, [{"edits": [edit], "items": rows}] * 3)
    entries = session_memory.session_entries(tmp_path, [], {"t1"})
    text = session_memory.summary(entries, {"": "run"})
    assert len(text) <= session_memory.SUMMARY_CHARS
    shown = [int(number) for number in re.findall(r"^## Session (\d+) ", text, re.M)]
    assert 5 < len(shown) < 30 and shown == list(range(30, 30 - len(shown), -1))
    assert f"\n{30 - len(shown)} older session(s) are not summarised here" in text
    assert text.count("- try 3: the change it submitted: `t1` failed 0 (parent failed 0): "
                      "shape 0.5 (0.25)\n") == len(shown)
    assert text.count("- its first 2 of 3 tries are not listed") == len(shown)
    assert "3 of 3 tries are not listed" not in text


def test_a_last_try_is_given_up_only_where_that_lets_every_session_in(tmp_path, monkeypatch):
    """As the room shrinks: first fewer tries each, down to the last one; then the oldest
    sessions give that one up too, while every session still fits; only then is a session
    left out. The newest alone, too long with its last try, is shown without it, not cut."""
    edit = {"op": "set_knob", "name": "solve__system_prompt"}
    rows = [{"id": "t1", "score": 0.0, "passed": False, "components": {"shape": 0.5},
             "parent": {"recorded": False}}]
    for number in (1, 2, 3):
        _kept(tmp_path, number, {"submitted": [edit]}, [{"edits": [edit], "items": rows}] * 2)
    entries = session_memory.session_entries(tmp_path, [], {"t1"})
    states = []
    for limit in range(2600, 1200, -10):
        monkeypatch.setattr(session_memory, "SUMMARY_CHARS", limit)
        text = session_memory.summary(entries, {"": "run"})
        assert len(text) <= limit
        state = tuple(len(re.findall(r"^- try \d+:", block, re.M)) for block in
                      re.findall(r"^## Session \d+ .*?(?=^## |\Z)", text, re.M | re.S))
        if not states or states[-1] != state:
            states.append(state)
    # Newest first: the oldest gives a try up first, its last one too while all three
    # are still there; once they cannot all be, each one shown keeps its last try.
    assert states == [(2, 2, 2), (2, 2, 1), (2, 1, 1), (1, 1, 0), (1, 0, 0), (0, 0, 0),
                      (1, 1), (1,), (0,)]
    # One session whose one try does not fit: there without the try, whole.
    big = [{"id": "t1", "score": 0.0, "passed": False,
            "components": {"c" * 40 + str(n): 0.5 for n in range(40)}, "parent": {"recorded": False}}]
    _kept(tmp_path / "one", 1, {"submitted": [edit]}, [{"edits": [edit], "items": big}])
    monkeypatch.setattr(session_memory, "SUMMARY_CHARS", 2000)
    text = session_memory.summary(session_memory.session_entries(tmp_path / "one", [], {"t1"}),
                                  {"": "run"})
    assert "- its first 1 of 1 tries are not listed" in text and "[cut here" not in text
    assert "- it submitted: set_knob `solve__system_prompt`" in text
