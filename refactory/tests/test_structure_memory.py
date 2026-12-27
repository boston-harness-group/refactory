"""The structural memory (what a run's proposer is shown of the structural changes
already tried), the detail of a step that ran out of time, and `build_by_group`.

Each test fails when the behaviour it covers is reverted."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from test_search_combo import AGENT, ComboModel, _run, _section
from test_structure_check import AGENT_INSERT, CODE_INSERT, StructureModel, _combo_loop

FIXTURE = Path(__file__).parent / "fixtures" / "structure_journal.jsonl"
SECTION = "Structural changes tried"


def _fixture_run(tmp_path: Path, name: str = "cycle-1") -> Path:
    """A run folder holding the fixture: lines of a real structure-step journal
    (sb2-topology pc-2), trimmed to the events and fields the memory reads."""
    run = tmp_path / name
    run.mkdir()
    shutil.copy(FIXTURE, run / "journal.jsonl")
    return run


# ── per-item effect ────────────────────────────────────────────────────────


def test_per_item_effect_compares_shared_items_only():
    """Items only one side was scored on (another train minibatch) are not compared,
    and the count compared is said, by part."""
    from refactory_dsh.optim.structure_memory import per_item_effect

    def item(passed: bool, part: str = "train") -> dict[str, Any]:
        return {"passed": passed, "score": float(passed), "part": part}

    effect = per_item_effect(
        {"a": item(True), "b": item(False), "c": item(True), "only-parent": item(True),
         "v": item(False, "val")},
        {"a": item(True), "b": item(True), "c": item(False), "only-child": item(True),
         "v": item(True, "val")})
    assert effect == {"compared": 4, "parts": {"train": 3, "val": 1},
                      "fixed": ["b", "v"], "broken": ["c"], "unchanged": ["a"],
                      "val_items": ["v"]}
    # No item scored on both: nothing is compared, which is said, with the parent's own
    # mean when its records hold a score; it is not a count of items that stayed as they were.
    from refactory_dsh.optim.request.context import _effect_text

    apart = per_item_effect({"p1": item(True), "p2": item(False)}, {"c1": item(True, "val")})
    assert apart == {"compared": 0, "parts": {}, "fixed": [], "broken": [], "unchanged": [],
                     "val_items": [], "parent": {"items": 2, "mean": 0.5}}
    assert _effect_text(apart) == (
        "It cannot be compared with its parent: no item was scored on both (its parent's "
        "mean score on the 2 item(s) it was scored on: 0.5).")
    unknown = per_item_effect({}, {"c1": item(True, "val")})
    assert "parent" not in unknown and _effect_text(unknown) == (
        "It cannot be compared with its parent: no item was scored on both.")


def test_val_pass_is_the_tasks_flag_never_a_rule_on_the_score():
    """A val item's pass is the Task's flag (``item_passed``): a partial score that did
    not pass is not a pass. A val result with no flags is compared by score, said so."""
    from refactory_dsh.optim.structure_memory import per_item_effect, scored_items

    def val(score: float, passed: bool | None) -> list[dict[str, Any]]:
        return [{"part": "val", "score": score, "item_scores": [["v1", score, 1]],
                 **({"item_passed": [["v1", passed, 1]]} if passed is not None else {})}]

    assert scored_items([], val(0.4, False)) == {
        "v1": {"passed": False, "score": 0.4, "part": "val"}}
    assert per_item_effect(scored_items([], val(0.0, False)),
                           scored_items([], val(0.4, False)))["fixed"] == []
    assert scored_items([], val(0.4, None))["v1"]["passed"] is None
    unflagged = per_item_effect(scored_items([], val(0.0, None)), scored_items([], val(0.4, None)))
    assert unflagged["fixed"] == [] and unflagged["by_score"] == {
        "up": ["v1"], "down": [], "same": []}


def test_in_run_effect_from_train_records_and_val_flags(tmp_path):
    """Driven through the default loop with a val gate: the request after a structural
    candidate was scored shows its status and its effect by item against its parent,
    over train and val, from the Task's own pass flags. Train items are named; a val
    item is shown only under the run's opaque key, never by its id."""
    from refactory_dsh.loop.config import opaque_item_key

    def script(model: ComboModel, request: Any) -> list[dict[str, Any]]:
        if request.index:
            return []
        return [{"edits": [AGENT, {"op": "set_knob", "name": "solve__system_prompt",
                                   "patch": [{"kind": "append", "content": " fix:c2"}]}],
                 "rationale": "a new step"}]

    model = ComboModel(script)
    loop = _run("default", tmp_path, model, val_gate=True, epochs=2, batch_size=1)
    child = next(c for c in loop.population if c.parent)
    assert _section(model.requests[0].text, SECTION) == ""
    line = _section(model.requests[1].text, SECTION).strip()
    v2 = opaque_item_key("v2", loop.item_key_secret)
    assert not re.search(r"\bv[1-4]\b", line)
    assert line == (
        f"- candidate `{child.id}`: insert_before `extra_check` (agent) target `solve`; "
        "set_knob `solve__system_prompt`. Steps added: `extra_check` (agent). Status: "
        "passed the trial on 1 item(s); applied by the val gate; scored, val 0.25 (its "
        "parent 0). Against its parent on the 10 items both were scored on (train 6, val "
        f"4): fixed t2, {v2}; broken none; unchanged 8.")
    # The flag journaled with the val result is the Task's.
    assert loop._part_results[child.id]["val"][0]["item_passed"] == [  # noqa: SLF001
        ["v1", False, 1], ["v2", True, 1], ["v3", False, 1], ["v4", False, 1]]


# ── the section, through a structure step ──────────────────────────────────


def _structure_run(tmp_path: Path, **options: Any) -> tuple[Any, StructureModel]:
    """A structure step whose proposer is first refused (a real refusal: its insert
    names no step of the graph), then adds an agent step, then a code step."""
    refused = {"edit": {**AGENT_INSERT["edit"], "target": "nowhere"}, "rationale": "x"}
    model = StructureModel([[refused], [AGENT_INSERT], [CODE_INSERT]])
    return _combo_loop(tmp_path, variants=2, removals=0, model=model, **options), model


REFUSED_LINE = ("- refused proposal: insert_after `extra_check` (agent) target `nowhere`. "
                "Status: refused: E-precondition: no node 'nowhere' to insert after")


def test_second_structure_slot_sees_the_first(tmp_path):
    """Within one run, the second slot's request shows the first slot's refusal, whole,
    and its candidate: the step it added, that it passed the trial and was kept, and
    that it was not scored (a structure step only trial-runs its candidates)."""
    loop, model = _structure_run(tmp_path)
    first, second = [c for c in loop.population if c.parent]
    assert SECTION not in model.requests[0]
    assert _section(model.requests[1], SECTION).strip() == REFUSED_LINE
    assert _section(model.requests[2], SECTION).strip().splitlines() == [
        REFUSED_LINE,
        f"- candidate `{first.id}`: insert_after `extra_check` (agent) target `solve`. "
        "Steps added: `extra_check` (agent). Status: passed the trial on 1 item(s); "
        "kept by the structure step; not scored (trial run only)."]


def test_journal_gives_what_the_run_itself_showed(tmp_path):
    """``memory_from`` reads a run's journal with the function the run itself used: the
    entries are the same (the refusal here is a real one, journaled by the run)."""
    from refactory_dsh.history import structural_history_from_paths

    loop, _model = _structure_run(tmp_path)
    run = tmp_path / "run"
    in_run = loop._structural_memory()  # noqa: SLF001
    assert [e["refused"] for e in in_run] == [True, False, False]
    assert structural_history_from_paths([run]) == [{**e, "run": str(run)} for e in in_run]


def test_fresh_run_shows_no_history_of_sibling_runs(tmp_path):
    """A run beside real run folders holding structural candidates shows none of them:
    its first request has no memory section and no request names their steps."""
    sibling, _model = _structure_run(tmp_path / "sibling-a")
    _fixture_run(tmp_path, "sibling-b")
    model = StructureModel([[CODE_INSERT]])
    loop = _combo_loop(tmp_path, variants=1, removals=0, model=model)
    assert loop.config.prior_runs == 0
    assert len(loop.population) == 2 and model.requests
    theirs = [c.id for c in sibling.population if c.parent and c.id not in
              {own.id for own in loop.population}] + ["5c232cf5f13e", "sibling-"]
    assert len(theirs) == 3
    for request in model.requests:
        assert SECTION not in request
        assert not [name for name in theirs if name in request]


def _memory_run(tmp_path: Path, memory_from: str) -> tuple[Any, StructureModel]:
    from combo_mode import Combo
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig
    from test_loop import _patch_mode

    model = StructureModel([[CODE_INSERT]])
    with _patch_mode(Combo):
        loop = strategies.create(
            "structure_step", "fake/combo",
            LoopConfig(epochs=1, batch_size=4, optimizer="autoresearch", seed=1,
                       runs_root=tmp_path / "run", holdout=0.0, max_evaluations=20,
                       strategy="structure_step"),
            strategy_options={"variants": 1, "removals": 0, "memory_from": memory_from},
            project=".", model=model)
        loop.run()
    return loop, model


def test_memory_from_shows_the_real_cycle(tmp_path):
    """With ``memory_from`` naming a real structure-step run, the first request shows
    that run's candidate as it was: the step added (from the graphs), the real anchor,
    the knob set, the trial, its val beside its parent's, and the items compared. The
    journal predates pass flags, so the items are compared by score, and said so. Its
    val items are shown under this run's opaque keys, never by id."""
    from refactory_dsh.loop.config import opaque_item_key

    cycle = _fixture_run(tmp_path)
    loop, model = _memory_run(tmp_path, str(cycle))
    section = _section(model.requests[0], SECTION).strip()
    assert "sb2-" not in section
    up, *down = (opaque_item_key(item, loop.item_key_secret) for item in (
        "sb2-cfb8758aaca1", "sb2-2341d098a5ce", "sb2-2afa12b91d06", "sb2-cd2dc3f70a86"))
    assert section.splitlines() == [
        f"From the earlier run `{cycle}`:",
        "- candidate `5c232cf5f13e`: insert `compare` (code) before `verify`; "
        "set_knob `verify__task`. Steps added: `compare` (code). Status: passed the "
        "trial on 2 item(s); kept by the structure step; scored, val 0.3158 (its parent "
        "0.3684). Against its parent on the 38 items both were scored on (val 38): 38 "
        f"with no pass flag recorded, compared by score: score up {up}; score down "
        f"{', '.join(down)}; same score 34."]


def _earlier_scored_run(tmp_path: Path) -> Any:
    """A default run with a val gate whose one structural candidate was scored on its
    train part (t1..t6) and its val part: it fixed ``t2`` and one val item."""
    def script(model: ComboModel, request: Any) -> list[dict[str, Any]]:
        if request.index:
            return []
        return [{"edits": [AGENT, {"op": "set_knob", "name": "solve__system_prompt",
                                   "patch": [{"kind": "append", "content": " fix:c2"}]}],
                 "rationale": "a new step"}]

    return _run("default", tmp_path / "earlier", ComboModel(script), val_gate=True,
                epochs=2, batch_size=1)


def _reading_run(tmp_path: Path, earlier: Any, parts: dict[str, list[str]] | None) -> tuple[Any, str]:
    """A structure step given ``earlier`` as ``memory_from``, under the split ``parts``
    (the Task's own when ``None``); the run and its first request's memory section."""
    from combo_mode import Combo
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig
    from test_loop import _patch_mode

    manifest = {}
    if parts is not None:
        (tmp_path / "parts.json").write_text(json.dumps(parts))
        manifest = {"parts_manifest": str(tmp_path / "parts.json")}
    model = StructureModel([[CODE_INSERT]])
    with _patch_mode(Combo):
        loop = strategies.create(
            "structure_step", "fake/combo",
            LoopConfig(epochs=1, batch_size=4, optimizer="autoresearch", seed=1,
                       runs_root=tmp_path / "run", holdout=0.0, max_evaluations=20,
                       strategy="structure_step", **manifest),
            strategy_options={"variants": 1, "removals": 0, "memory_from": str(earlier.root)},
            project=".", model=model)
        loop.run()
    return loop, _section(model.requests[0], SECTION).strip()


def test_memory_from_never_names_an_item_that_is_not_a_train_item_here(tmp_path):
    """The earlier run trained on t1..t6 and its entry says ``fixed t2``. A run that
    holds t1..t6 out as its val part is shown that item under its opaque key, as its
    own val items are: the id is in no request. (Before this rule the request read
    ``fixed t2, <key>``: an earlier run's train ids were shown as they were.)"""
    from combo_mode import TEST, TRAIN, VAL
    from refactory_dsh.loop.config import opaque_item_key

    earlier = _earlier_scored_run(tmp_path)
    child = next(c for c in earlier.population if c.parent)
    loop, section = _reading_run(tmp_path, earlier, {"train": VAL + TEST, "val": TRAIN, "test": []})
    t2, v2 = (opaque_item_key(item, loop.item_key_secret) for item in ("t2", "v2"))
    assert not re.search(r"\bt[1-6]\b", section)
    assert section.splitlines() == [
        f"From the earlier run `{earlier.root}`:",
        f"- candidate `{child.id}`: insert_before `extra_check` (agent) target `solve`; "
        "set_knob `solve__system_prompt`. Steps added: `extra_check` (agent). Status: "
        "passed the trial on 1 item(s); in the population; scored, val 0.25 (its parent "
        "0). Against its parent on the 10 items both were scored on (train 6, val 4): "
        f"fixed {t2}, {v2}; broken none; unchanged 8."]


def test_memory_from_with_the_same_split_names_train_items_as_before(tmp_path):
    """With the earlier run's split (the Task's own, in both), its train ids stay as
    they were and only its val item is keyed: the request is what it always was."""
    from refactory_dsh.loop.config import opaque_item_key

    earlier = _earlier_scored_run(tmp_path)
    loop, section = _reading_run(tmp_path, earlier, None)
    v2 = opaque_item_key("v2", loop.item_key_secret)
    assert section.splitlines()[1].endswith(
        f"(train 6, val 4): fixed t2, {v2}; broken none; unchanged 8.")


def test_fixture_is_real_journal_lines():
    """The fixture holds only what the real run journaled: no rejection (it had none)."""
    events = [json.loads(line)["event"] for line in FIXTURE.read_text().splitlines()]
    assert events == ["start", "candidate", "train_records", "smoke", "candidate", "strategy_state",
                      "part_result", "part_result"]


@pytest.mark.parametrize("make", ["missing", "no_journal", "torn"])
def test_memory_from_is_checked_when_the_strategy_is_configured(tmp_path, make):
    """A ``memory_from`` folder that is missing, has no journal, or whose journal has a
    torn line stops the run when the strategy is built, before any proposal: the error
    names the path (and the line)."""
    from combo_mode import Combo
    from refactory_dsh import strategies
    from refactory_dsh.loop import LoopConfig
    from test_loop import _patch_mode

    path = tmp_path / "cycle"
    error: type[Exception] = FileNotFoundError
    match = str(path)
    if make == "no_journal":
        path.mkdir()
    elif make == "torn":
        _fixture_run(tmp_path, "cycle")
        with open(path / "journal.jsonl", "a") as journal:
            journal.write('{"event": "part_result", "id": "5c2')
        error, match = ValueError, r"journal\.jsonl: line 9 is not readable JSON"
    with _patch_mode(Combo), pytest.raises(error, match=match):
        strategies.create(
            "structure_step", "fake/combo",
            LoopConfig(epochs=1, batch_size=4, optimizer="autoresearch", seed=1,
                       runs_root=tmp_path / "run", holdout=0.0, strategy="structure_step"),
            strategy_options={"memory_from": str(path)}, project=".",
            model=StructureModel([]))


# ── the section's wording ──────────────────────────────────────────────────


def test_lines_say_steps_anchor_knob_and_status():
    """Each anchor under its own name, the knob a ``set_knob`` names, a removal's step
    and kind, the refusal whole, and the status that is true of each entry."""
    from refactory_dsh.optim.request.context import _structural_memory_lines

    refusal = "E-smoke: " + "x" * 300
    lines = _structural_memory_lines([
        {"edits": [{"op": "remove", "step": "plan"}], "refused": True,
         "refusal_text": refusal, "removed": [("plan", "agent")], "repaired": ""},
        {"candidate": "c1", "refused": False, "kept": "kept by the structure step",
         "edits": [{"op": "insert", "before": "verify", "kind": "agent", "id": "restate"},
                   {"op": "set_knob", "name": "verify__task"}],
         "added": [("restate", "agent"), ("restate_inputs", "op")], "removed": [],
         "trial": {"outcome": "inconclusive", "items": 2}, "val": None, "parent_val": None,
         "per_item_effect": None},
        {"candidate": "c2", "refused": False, "kept": "in the population",
         "edits": [{"op": "remove", "step": "plan"}], "added": [],
         "removed": [("plan", "agent")], "trial": None, "val": 0.5, "parent_val": None,
         "per_item_effect": {"compared": 3, "parts": {"val": 3}, "fixed": ["i7"],
                             "broken": ["i3"], "unchanged": ["i1"]}},
    ])
    assert lines == [
        "- refused proposal: remove step `plan`. Steps named for removal: `plan` (agent). "
        f"Status: refused: {refusal}",
        "- candidate `c1`: insert `restate` (agent) before `verify`; set_knob "
        "`verify__task`. Steps added: `restate` (agent), `restate_inputs` (op). Status: "
        "trial inconclusive on 2 item(s); kept by the structure step; not scored (trial "
        "run only).",
        "- candidate `c2`: remove step `plan`. Steps removed: `plan` (agent). Status: in "
        "the population; scored, val 0.5. Against its parent on the 3 items both were scored "
        "on (val 3): fixed i7; broken i3; unchanged 1."]
    assert _structural_memory_lines([]) == []


def test_removed_step_and_refused_compound_proposal_from_the_run_records():
    """A candidate's removed step and its kind come from the two graphs; a refused
    compound proposal (``{"edits": [...]}``) is an entry, with the kind of the step it
    would remove from the run's graphs."""
    from refactory_dsh.optim.structure_memory import structural_entries
    from refactory_dsh.optim.types import Candidate, Rejection

    def state(*nodes: str) -> dict[str, Any]:
        return {"graph": {"nodes": {n: {"id": n, "kind": "agent"} for n in nodes}}}

    seed = Candidate(id="seed", parent=None, state=state("plan", "solve"), step_edits=0)
    child = Candidate(id="c1", parent="seed", state=state("solve"),
                      edits=[{"op": "remove", "step": "plan"}])
    refused = Rejection(1, {"edits": [{"op": "remove", "step": "solve"},
                                      {"op": "set_knob", "name": "k", "value": 1}]},
                        ["E-structure: protected"])
    first, second = structural_entries([seed, child], [refused], {}, {}, {},
                                       kept="in the population")
    assert first["refused"] and first["removed"] == [("solve", "agent")]
    assert first["refusal_text"] == "E-structure: protected" and len(first["edits"]) == 2
    assert (second["added"], second["removed"]) == ([], [("plan", "agent")])
    assert second["trial"] is None and second["per_item_effect"] is None
    assert second["kept"] == "in the population"


def test_a_graph_that_cannot_be_read_is_said_not_crashed_on():
    """A candidate whose state holds no readable graph (one that could not be built)
    never breaks the request: its steps are said to be not known, and a refused
    removal's kind is not known when no graph of the run has the step."""
    from refactory_dsh.optim.request.context import _structural_memory_lines
    from refactory_dsh.optim.structure_memory import structural_entries
    from refactory_dsh.optim.types import Candidate, Rejection

    seed = Candidate(id="seed", parent=None, state={"graph": {"nodes": "not a graph"}},
                     step_edits=0)
    child = Candidate(id="c1", parent="seed", state={"graph": "broken"},
                      edits=[{"op": "remove", "step": "plan"}])
    entries = structural_entries(
        [seed, child], [Rejection(1, {"op": "remove", "step": "plan"}, ["E-x: no"])],
        {}, {}, {}, kept="in the population")
    assert entries[0]["removed"] == [("plan", "")]
    assert (entries[1]["added"], entries[1]["removed"]) == (None, None)
    assert _structural_memory_lines(entries) == [
        "- refused proposal: remove step `plan`. Steps named for removal: `plan` (kind "
        "not known: in no graph of this run). Status: refused: E-x: no",
        "- candidate `c1`: remove step `plan`. Steps added or removed: not known (its "
        "graph or its parent's could not be read). Status: in the population; not scored."]


def test_kept_says_what_the_journal_says(tmp_path):
    """What keeping means is read from the journal: a structure step's candidates are
    kept by the structure step; a default-loop candidate is in the population, and
    applied by the val gate when a ``checkpoint`` event says so."""
    from refactory_dsh.history import structural_history_from_paths

    def script(model: ComboModel, request: Any) -> list[dict[str, Any]]:
        return [] if request.index else [{"edits": [AGENT, model.fix()["edit"]],
                                          "rationale": "a new step"}]

    _structure_run(tmp_path / "s")
    assert {e["kept"] for e in structural_history_from_paths([tmp_path / "s" / "run"])
            if not e["refused"]} == {"kept by the structure step"}
    _run("default", tmp_path / "c", ComboModel(script), val_gate=True, epochs=2,
         batch_size=1, selection="checkpoint")
    journal = tmp_path / "c" / "run" / "journal.jsonl"
    [entry] = structural_history_from_paths([journal.parent])
    assert entry["kept"] == "applied by the val gate"
    lines = [line for line in journal.read_text().splitlines()
             if json.loads(line)["event"] != "checkpoint"]
    journal.write_text("\n".join(lines) + "\n")
    [entry] = structural_history_from_paths([journal.parent])
    assert entry["kept"] == "in the population"


# ── a step that ran out of time ────────────────────────────────────────────


def _timeout_errors() -> dict[str, BaseException]:
    """One real error per cause `node_retry.missing_cause` records, as the code raises it."""
    from refactory_dsh import model

    return {
        "declared_timeout": model.declared_timeout(120, 115),
        "backstop": model.HarnessBackstop(f"model session {model.HARNESS_BACKSTOP_TEXT}"),
        "timeout": model.CompletionTimeout("model completion timed out after 900s"),
        "step_timeout": subprocess.TimeoutExpired(["tool"], 30),
    }


def _worker(pass_dir: Path, step: str, name: str, *, started: str, finished: str | None,
            tools: list[str] | None) -> Path:
    """A worker receipt and its plain transcript, laid out and shaped as a run's are
    (``.refactory/workers/worker-<id>.json`` and ``.transcript.jsonl``)."""
    workers = pass_dir / ".refactory" / "workers"
    workers.mkdir(parents=True, exist_ok=True)
    record = {"schema_version": 1, "worker_id": f"worker-{name}", "node_id": step,
              "role": "solver", "started": started, "state": "failed",
              **({"finished": finished} if finished else {})}
    path = workers / f"worker-{name}.json"
    path.write_text(json.dumps(record, indent=2))
    if tools is not None:
        events: list[dict[str, Any]] = [{"type": "system", "subtype": "init"}]
        for tool in tools:
            events += [
                {"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": f"toolu_{tool}", "name": "Bash",
                     "input": {"command": tool}}]}},
                {"type": "user", "message": {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": f"toolu_{tool}", "content": "ok"}]}}]
        (workers / f"worker-{name}.transcript.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events))
    return path


def _missing(pass_dir: Path, step: str, error: BaseException) -> None:
    """What a run leaves for a step with no answer: ``reviews/<step>-missing.txt``
    (`agent_delivery`) and the spent record (`node_retry.record_spent`)."""
    from refactory_dsh.node_retry import record_spent

    (pass_dir / "reviews").mkdir(parents=True, exist_ok=True)
    (pass_dir / "reviews" / f"{step}-missing.txt").write_text(
        f"{type(error).__name__}: {error}\n")
    record_spent(pass_dir, step, error)


def _render(pass_dir: Path, exchanges: list[dict[str, Any]] | None = None) -> str:
    from refactory_dsh.items import missing_steps
    from refactory_dsh.optim.evidence import render_item

    record = {"id": "item-1", "passed": False, "score": 0.0, "prediction": None,
              "label": "right", "fail_reason": "no answer", "error_text": None,
              "metadata": {"question": "What?"}, "exchanges": exchanges or [],
              "missing_steps": missing_steps(pass_dir)}
    return render_item(record, input_keys=["question"], outcome="fail", expected="right",
                       metadata="", choices=[])


T0, T1, T2, T3 = (f"2026-12-21T00:{minute}:00+00:00" for minute in ("10", "12", "20", "21"))


def test_declared_timeout_detail_from_the_real_message_and_latest_session(tmp_path):
    """The wall is read from the message `model.declared_timeout` writes (the one the
    session raises); the run time and the tool calls are the step's latest session's,
    never an earlier session's or another step's; shown beside the item's exchanges."""
    from refactory_dsh.items import missing_steps

    pass_dir = tmp_path / "pass"
    _missing(pass_dir, "solve", _timeout_errors()["declared_timeout"])
    _worker(pass_dir, "check", "aaa", started=T0, finished=T3, tools=["other-step"])
    _worker(pass_dir, "solve", "zzz", started=T0, finished=T1, tools=["first-session"])
    _worker(pass_dir, "solve", "bbb", started=T2, finished=T3,
            tools=[f"call-{n}" for n in range(7)])
    info = missing_steps(pass_dir)["solve"]
    assert info["cause"] == "declared_timeout"
    assert (info["timeout_s"], info["elapsed_s"]) == (120.0, 60.0)
    assert [call["args"] for call in info["last_tool_calls"]] == [
        json.dumps({"command": f"call-{n}"}) for n in range(2, 7)]
    shown = _render(pass_dir, [{"node": "check", "prompt": "Do it", "response": "Done"}])
    assert ("Step `solve` ran past its own declared timeout_s (cause `declared_timeout`): "
            "declared timeout_s 120; last session ran 60.0s.") in shown
    assert 'Its last 5 tool call(s):\n  - Bash({"command": "call-2"})' in shown
    assert "first-session" not in shown and "other-step" not in shown


@pytest.mark.parametrize("cause", ["backstop", "timeout", "step_timeout"])
def test_every_timeout_cause_is_detailed(tmp_path, cause):
    """Every cause a step can run out of time by is detailed; one with no declared
    wall says so, and still has its run time and last tool calls."""
    from refactory_dsh.items import missing_steps
    from refactory_dsh.node_retry import MISSING_CAUSES

    assert set(_timeout_errors()) == set(MISSING_CAUSES)
    pass_dir = tmp_path / "pass"
    _missing(pass_dir, "solve", _timeout_errors()[cause])
    _worker(pass_dir, "solve", "bbb", started=T2, finished=T3, tools=["look"])
    info = missing_steps(pass_dir)["solve"]
    assert info["cause"] == cause and info["elapsed_s"] == 60.0
    assert info["timeout_s"] == f"unavailable: a {cause} stop is not at a declared timeout_s"
    shown = _render(pass_dir)
    assert (f"(cause `{cause}`): declared timeout_s unavailable: a {cause} stop is not at "
            "a declared timeout_s; last session ran 60.0s.") in shown
    assert 'Its last 1 tool call(s):\n  - Bash({"command": "look"})' in shown


def _unreadable_record(pass_dir: Path) -> str:
    _worker(pass_dir, "solve", "bbb", started=T2, finished=T3, tools=["look"]).write_text("{")
    return "unavailable: worker record unreadable (worker-bbb.json: "


def _bad_timestamp(pass_dir: Path) -> str:
    _worker(pass_dir, "solve", "bbb", started="yesterday", finished=T3, tools=["look"])
    return "unavailable: worker record unreadable (worker-bbb.json: Invalid isoformat"


def _other_step_only(pass_dir: Path) -> str:
    _worker(pass_dir, "check", "aaa", started=T2, finished=T3, tools=["other-step"])
    return "unavailable: no worker record names step solve in "


@pytest.mark.parametrize("damage", [_unreadable_record, _bad_timestamp, _other_step_only])
def test_unreadable_worker_record_is_said_not_guessed(tmp_path, damage):
    """With no readable worker record of the step, the run time and the tool calls say
    why they are unavailable; another step's transcript is never shown for it."""
    from refactory_dsh.items import missing_steps

    pass_dir = tmp_path / "pass"
    _missing(pass_dir, "solve", _timeout_errors()["declared_timeout"])
    why = damage(pass_dir)
    info = missing_steps(pass_dir)["solve"]
    assert info["timeout_s"] == 120.0
    assert info["elapsed_s"].startswith(why) and info["last_tool_calls"].startswith(why)
    shown = _render(pass_dir)
    assert f"last session ran {why}" in shown and f"Its last tool calls: {why}" in shown
    assert "other-step" not in shown and "Bash(" not in shown


def test_each_unreadable_field_says_why(tmp_path):
    """No number in the message, no finished time, no transcript, a transcript with no
    tool call, and a torn transcript line: each is said, none silently left out."""
    from refactory_dsh.items import missing_steps
    from refactory_dsh.model import DeclaredTimeout

    pass_dir = tmp_path / "pass"
    for step in ("a", "b", "c"):
        _missing(pass_dir, step, DeclaredTimeout("stopped at its wall"))
    _worker(pass_dir, "a", "a", started=T2, finished=None, tools=None)
    _worker(pass_dir, "b", "b", started=T2, finished=T3, tools=[])
    record = _worker(pass_dir, "c", "c", started=T2, finished=T3, tools=["look"])
    with open(record.with_name("worker-c.transcript.jsonl"), "a") as transcript:
        transcript.write('{"type": "assistant", "mess')
    found = missing_steps(pass_dir)
    assert {info["timeout_s"] for info in found.values()} == {
        "unavailable: no declared timeout_s in the recorded message"}
    assert found["a"]["elapsed_s"].startswith(
        "unavailable: no readable finished time in worker-a.json (KeyError")
    assert found["a"]["last_tool_calls"] == (
        "unavailable: no transcript worker-a.transcript.jsonl beside the worker record")
    assert found["b"]["last_tool_calls"] == (
        "unavailable: transcript worker-b.transcript.jsonl holds no tool call")
    assert [call["name"] for call in found["c"]["last_tool_calls"]] == ["Bash"]
    assert found["c"]["tool_calls_note"] == "1 transcript line(s) unreadable and left out"
    shown = _render(pass_dir)
    assert "(1 transcript line(s) unreadable and left out)" in shown
    assert "declared timeout_s unavailable: no declared timeout_s in the recorded message" in shown


def test_a_step_missing_for_another_reason_has_no_timeout_detail(tmp_path):
    """Only a step that ran out of time is detailed: another cause adds no line beside
    the item's exchanges, and without exchanges is named with its cause, as before."""
    from refactory_dsh.model import CompletionFailed

    pass_dir = tmp_path / "pass"
    _missing(pass_dir, "solve", CompletionFailed("model completion failed (exit 1)"))
    _worker(pass_dir, "solve", "bbb", started=T2, finished=T3, tools=["look"])
    assert "Step `solve`" not in _render(
        pass_dir, [{"node": "check", "prompt": "Do it", "response": "Done"}])
    assert "Step `solve` missing (cause: failed)" in _render(pass_dir)


# ── build_by_group ─────────────────────────────────────────────────────────


def test_build_by_group_always_returns_list():
    """One table per categorical field, in a list even when there is one field; the
    grouping covers every field, not only the first."""
    from refactory_dsh.optim import request_summary

    def record(item: str, passed: bool, **meta: str) -> dict[str, Any]:
        return {"id": item, "passed": passed, "score": float(passed), "item_meta": meta}

    one = request_summary.build_by_group(
        [record("t1", True, topic="math"), record("t2", False, topic="science")], None)
    assert isinstance(one, list) and [table["field"] for table in one] == ["topic"]
    two = request_summary.build_by_group(
        [record("t1", True, topic="math", level="easy"),
         record("t2", False, topic="science", level="hard")], None)
    assert isinstance(two, list) and sorted(table["field"] for table in two) == ["level", "topic"]


# ── a candidate scored on val more than once ───────────────────────────────


def _scoring(passed: dict[str, bool], **more: Any) -> dict[str, Any]:
    """One val result as the loop journals it (``part_result``)."""
    return {"part": "val", "score": sum(passed.values()) / len(passed), "exit_ok": True,
            "error": None, "item_scores": [[item, float(ok), 1] for item, ok in passed.items()],
            "item_passed": [[item, ok, 1] for item, ok in passed.items()], **more}


def _scored_run(tmp_path: Path, parent: list[dict[str, Any]], child: list[dict[str, Any]]) -> Path:
    """A run folder whose journal holds a seed and one structural candidate of it, each
    with these val results."""
    run = tmp_path / "scored"
    run.mkdir(exist_ok=True)
    graph = {"graph": {"nodes": {"solve": {"kind": "agent"}}}}
    events = [{"event": "start", "config": {"strategy": "structure_step"}},
              {"event": "candidate", "id": "seed", "parent": None, "state": graph, "edits": []},
              {"event": "candidate", "id": "child", "parent": "seed", "state": graph,
               "edits": [{"op": "insert", "after": "solve", "id": "check", "kind": "agent"}]}]
    events += [{"event": "part_result", "id": cid, "part": "val", "result": result}
               for cid, results in (("seed", parent), ("child", child)) for result in results]
    (run / "journal.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return run


def _entry_and_line(run: Path) -> tuple[dict[str, Any], str]:
    from refactory_dsh.history import structural_history_from_paths
    from refactory_dsh.optim.request.context import _structural_memory_lines

    (entry,) = structural_history_from_paths([run])
    return entry, _structural_memory_lines([entry])[1]


def test_every_full_scoring_counts_and_a_partial_or_failed_one_does_not(tmp_path):
    """The parent scored three times in full (and once stopped by the budget, once failed:
    neither counts), the change once. Val is the mean over the full scorings and says how
    many; an item is compared by the share of scorings it passed, never by one of them."""
    from refactory_dsh.optim.structure_memory import key_val_items

    parent = [_scoring({"a": False, "b": True, "c": False, "d": True}),
              _scoring({"a": True, "b": True, "c": False, "d": True}, budget_stopped=True),
              _scoring({"a": True, "b": True, "c": False, "d": False}),
              _scoring({"a": True, "b": True, "c": True, "d": True}, error="the run broke"),
              _scoring({"a": True, "b": True, "c": True, "d": True}, exit_ok=False),
              _scoring({"a": True, "b": True, "c": True, "d": False})]
    child = [_scoring({"a": True, "b": True, "c": False, "d": False})]
    entry, line = _entry_and_line(_scored_run(tmp_path, parent, child))
    assert (entry["val"], entry["val_scorings"]) == (0.5, 1)
    assert (round(entry["parent_val"], 4), entry["parent_val_scorings"]) == (0.5833, 3)
    # One scoring of the parent alone (its first) would read: fixed a, broken d.
    assert entry["per_item_effect"] == {
        "compared": 4, "parts": {"val": 4}, "fixed": [], "broken": [], "unchanged": [],
        "val_items": ["a", "b", "c", "d"],
        "by_mean": {"up": ["a"], "down": ["c", "d"], "same": ["b"]}}
    assert ("scored, val 0.5, scored once (its parent mean 0.5833 of 3 scorings). Against its "
            "parent on the 4 items both were scored on (val 4): 4 scored more than once on a "
            "side, compared by the mean over the scorings: higher a; lower c, d; same 1.") in line
    # A val item stays under the run's opaque key on this path too.
    (keyed,) = key_val_items([entry], lambda item: "key-" + item, train={"t1"})
    assert keyed["per_item_effect"]["by_mean"] == {
        "up": ["key-a"], "down": ["key-c", "key-d"], "same": ["key-b"]}
    assert "val_items" not in keyed["per_item_effect"]
    # It is the share of scorings passed that is compared, not the score, where every
    # scoring has the Task's flag: a partial score that never passed is no change.
    never = _scoring({"a": False})
    closer = {**never, "score": 0.9, "item_scores": [["a", 0.9, 1]]}
    partial, _line = _entry_and_line(_scored_run(tmp_path, [never, never], [closer]))
    assert partial["per_item_effect"]["by_mean"] == {"up": [], "down": [], "same": ["a"]}
    # Both scored more than once: each says its mean and how many.
    entry, line = _entry_and_line(_scored_run(tmp_path, parent, child * 2))
    assert "scored, val mean 0.5 of 2 scorings (its parent mean 0.5833 of 3 scorings)." in line
    assert entry["per_item_effect"]["by_mean"]["up"] == ["a"]


def test_one_full_scoring_on_both_sides_reads_as_it_always_did(tmp_path):
    """Nothing of means or counts: the same entry text as before, and the comparison by
    the Task's pass flag. A scoring that does not count leaves it so."""
    parent = [_scoring({"a": False, "b": True}, budget_stopped=True),
              _scoring({"a": False, "b": True})]
    child = [_scoring({"a": True, "b": False})]
    entry, line = _entry_and_line(_scored_run(tmp_path, parent, child))
    assert line == ("- candidate `child`: insert `check` (agent) after `solve`. Status: kept by "
                    "the structure step; scored, val 0.5 (its parent 0.5). Against its parent on "
                    "the 2 items both were scored on (val 2): fixed a; broken b; unchanged 0.")
    assert "by_mean" not in entry["per_item_effect"]


def test_an_item_without_a_pass_flag_in_a_scoring_is_compared_by_its_mean_score(tmp_path):
    unflagged = _scoring({"a": False})
    del unflagged["item_passed"]
    unflagged["item_scores"] = [["a", 0.9, 1]]
    entry, _line = _entry_and_line(_scored_run(
        tmp_path, [_scoring({"a": True}), unflagged], [_scoring({"a": True})]))
    # By pass flags it could not be said; by score the parent's mean is 0.95, below 1.
    assert entry["per_item_effect"]["by_mean"] == {"up": ["a"], "down": [], "same": []}
