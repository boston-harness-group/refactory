"""A file an added step with tools leaves without declaring it is handed on.

The step the outer loop's proposer adds often writes its work to a file it never
declares. The platform hands such a file to the steps that receive that step's reply
(`workspace.hand_on`), says so in their prompt, and records it; a step of the mode keeps
what it leaves, as before.

Runtimes: every run here is the SpreadsheetBench 2 steps mode on the walker and on the TS
spine, with the real DSH command line, bridge, patched Claude Code adapter and seal; only
the Agent SDK's ``query`` is a stand-in that runs each step's scripted commands.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import test_spreadsheetbench_v2_steps as steps
from conftest import seed_candidate
from refactory_dsh import task as task_module
from refactory_dsh import workspace as workspaces
from refactory_dsh.evaluators import WalkerEvaluator
from refactory_dsh.nn.graph import Graph
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_packages.spreadsheetbench_v2 import steps_mode
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_agent import AGENT_ROUTE, _claude, needs_adapter, needs_spine
from test_spreadsheetbench_v2 import PARTS, fake_lo, sb2_data, sb2_env  # noqa: F401 - fixtures
from test_spreadsheetbench_v2_steps import needs_linux
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture

#: The proposal agr15's third session submitted, as it was submitted.
SUBMITTED = json.loads((Path(__file__).parent / "fixtures" / "hand_on_submission.json").read_text())

_SDK = r"""
import { execSync } from 'node:child_process'
import { appendFileSync, existsSync, readFileSync } from 'node:fs'
export function query({ prompt, options }) {
  const child = options.spawnClaudeCodeProcess({
    command: process.execPath, args: ['-e', 'setTimeout(() => {}, 60000)'],
    cwd: options.cwd, env: options.env, signal: options.abortController.signal })
  const hook = options.hooks?.PreToolUse?.[0]?.hooks?.[0]
  return {
    close() { child.kill?.() },
    async *[Symbol.asyncIterator]() {
      const input = prompt[Symbol.asyncIterator]()
      const sent = (await input.next()).value?.message?.content
      // The step is the one whose marker comes first in what it was sent.
      const markers = JSON.parse(process.env.FAKE_STEP_MARKERS)
      const step = Object.keys(markers).filter(s => sent.includes(markers[s]))
        .sort((a, b) => sent.indexOf(markers[a]) - sent.indexOf(markers[b]))[0]
      const before = existsSync(process.env.FAKE_SDK_RECORD)
        ? readFileSync(process.env.FAKE_SDK_RECORD, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : []
      const visit = before.filter(r => r.step === step).length + 1
      yield { type: 'system', subtype: 'init', model: 'fake-claude', session_id: 'fake-session',
              tools: options.tools ?? [] }
      const given = JSON.parse(process.env.FAKE_STEP_COMMANDS)[step] ?? []
      const commands = Array.isArray(given) ? given : (given[String(visit)] ?? given.later ?? [])
      const outputs = []
      for (const [i, command] of commands.entries()) {
        yield { type: 'assistant', message: { role: 'assistant', content: [
          { type: 'tool_use', id: `toolu_${i}`, name: 'Bash', input: { command, description: `step ${i}` } }] } }
        const out = (await hook({ hook_event_name: 'PreToolUse', tool_name: 'Bash',
                                  tool_input: { command } }, `toolu_${i}`, {}))?.hookSpecificOutput
        const text = out?.updatedInput?.command
          ? execSync(out.updatedInput.command, { cwd: options.cwd, shell: '/bin/bash', encoding: 'utf8' })
          : ''
        outputs.push(text)
        yield { type: 'user', message: { role: 'user', content: [
          { type: 'tool_result', tool_use_id: `toolu_${i}`, is_error: false, content: [{ type: 'text', text }] }] } }
      }
      appendFileSync(process.env.FAKE_SDK_RECORD, JSON.stringify({ step, visit, prompt: sent, outputs }) + '\n')
      const usage = { 'fake-claude': { inputTokens: 3, outputTokens: 1, cacheReadInputTokens: 0, cacheCreationInputTokens: 0 } }
      yield { type: 'result', subtype: 'success', is_error: false, result: `${step} done (visit ${visit}).`, num_turns: 2, modelUsage: usage }
    },
  }
}
"""

#: What tells each step of the mode apart in what it is sent.
MARKERS = {step: f"This is step {n} of 4" for n, step in enumerate(steps.STEPS, 1)}
#: Each file of its workspace as a line ``name sha256``, for what a step was given.
LISTING = ("find . -type f -not -path './.*' | sort | while read f; do "
           "echo \"HAS ${f#./} $(sha256sum < \"$f\" | cut -d' ' -f1)\"; done")


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _edited(edits: list[dict[str, Any]]) -> dict[str, Any]:
    """The steps mode after ``edits``, each applied as the outer loop applies a proposal."""
    from refactory_dsh.nn.edits import configure

    mode = steps_mode.Steps()
    candidate = seed_candidate(mode)
    for edit in edits:
        optimizer = Optimizer()
        optimizer.sealed_tools = (True, "")
        candidate = optimizer.attempt(Proposal(edits=[edit]), candidate, mode.invariants(), True,
                                      (), protected=mode.edit_protected(), record=False)
        assert isinstance(candidate, Candidate), candidate
    return configure(candidate.state, "data_parallelism", 1)


@pytest.fixture
def sdk(tmp_path, monkeypatch, sb2_env, office):  # noqa: F811
    """Every Node process DSH starts resolves the Agent SDK to the stand-in above. Returns
    ``script(commands, markers)``, which sets what each step runs."""
    from test_claude_code_route import _HOOKS, _REGISTER

    hooks = tmp_path / "sdk-hooks"
    hooks.mkdir()
    (hooks / "fake-sdk.mjs").write_text(_SDK)
    (hooks / "hooks.mjs").write_text(_HOOKS)
    (hooks / "register.mjs").write_text(_REGISTER)
    record = tmp_path / "sdk-query.jsonl"
    monkeypatch.setenv("NODE_OPTIONS", f"--import {(hooks / 'register.mjs').as_uri()}")
    monkeypatch.setenv("FAKE_SDK_RECORD", str(record))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)

    def script(commands: dict[str, Any], markers: dict[str, str] | None = None) -> Path:
        base = steps._commands(implement=8, verify=7)
        monkeypatch.setenv("FAKE_STEP_COMMANDS", json.dumps({**base, **commands}))
        monkeypatch.setenv("FAKE_STEP_MARKERS", json.dumps({**MARKERS, **(markers or {})}))
        return record

    return script


@pytest.fixture(params=["walker", pytest.param("spine", marks=needs_spine)])
def run(request, tmp_path, monkeypatch):
    """``run(state)``: the val item through ``state`` on one runtime; its pass folder."""
    def walker(state: dict[str, Any]) -> Path:
        work = tmp_path / "walk"
        task_module.make_manifest(work, **{f"{p}_ids": ids for p, ids in PARTS.items()})
        task_module.write_subset(work, "val", 0.0)
        result = WalkerEvaluator(model=_claude(tmp_path), project=Path("."), max_steps=400) \
            .evaluate(steps_mode.Steps(state=state), state, work)
        assert result.exit_ok, result.error
        return work

    def spine(state: dict[str, Any]) -> Path:
        from refactory_dsh.model import DshModelClient

        monkeypatch.setattr(steps, "_state", lambda **knobs: state)
        client = DshModelClient(**AGENT_ROUTE, runtime_root=steps.REPO_ROOT,
                                dsh_home=tmp_path / "dsh-home", routes_resolved=True,
                                timeout_s=120)
        steps._drain(tmp_path, client)
        return tmp_path / "spine"

    def ran(state: dict[str, Any]) -> Path:
        work = (walker if request.param == "walker" else spine)(state)
        (pass_dir,) = {path.parent for path in work.rglob("final.json")}
        return pass_dir

    return ran


def _sent(record: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """What the stand-in recorded of each session, by step and visit."""
    rows = [json.loads(line) for line in record.read_text().splitlines()]
    return {(row["step"], row["visit"]): row for row in rows}


def _had(row: dict[str, Any]) -> dict[str, str]:
    """The files a step's workspace held when it listed them (`LISTING`), by digest."""
    return dict(line.split(" ", 2)[1:] for out in row["outputs"] for line in out.splitlines()
                if line.startswith("HAS "))


REVIEW = b"REVIEW \x00\xff\r\n of the plan, no newline at its end"
_REVIEW_WRITE = "printf 'REVIEW \\x00\\xff\\r\\n of the plan, no newline at its end' > plan_review.md"
_REVIEWER = {"plan_review": "You must verify every detail in plan.md"}


@needs_adapter
@needs_linux
def test_the_plan_reviewers_undeclared_file_reaches_the_step_that_gets_its_reply(run, sdk):
    """The proposal as it was submitted: ``plan_review`` declares no file and writes
    ``plan_review.md``. ``implement``, which receives its reply, finds the file in its
    workspace byte for byte and is told so in one sentence; ``verify`` is not handed it;
    it is no file of the pass; and the step's visit records what was handed to whom."""
    state = _edited(SUBMITTED["edits"])
    review = state["graph"]["nodes"]["plan_review"]
    assert review["added"] is True and review["writes"] == ["plan_review.txt"]
    record = sdk({"plan_review": [_REVIEW_WRITE],
                  "implement": [LISTING, *steps._commands(8, 7)["implement"]],
                  "verify": [LISTING, *steps._commands(8, 7)["verify"]]}, _REVIEWER)
    pass_dir = run(state)
    sent = _sent(record)
    said = "The step `plan_review` also wrote `plan_review.md`; it is in your workspace."
    assert sent[("implement", 1)]["prompt"].endswith(said), sent[("implement", 1)]["prompt"][-300:]
    assert _had(sent[("implement", 1)])["plan_review.md"] == _sha(REVIEW)
    assert "plan_review.md" not in _had(sent[("verify", 1)])
    assert "also wrote" not in sent[("verify", 1)]["prompt"]
    assert not (pass_dir / "plan_review.md").exists()
    kept = pass_dir / workspaces.HANDED / "plan_review" / "files" / "plan_review.md"
    assert kept.read_bytes() == REVIEW
    report = {"step": "plan_review", "wrote": ["plan_review.md"], "not_handed": [],
              "handed": [{"name": "plan_review.md", "to": "implement", "as": "plan_review.md"}]}
    assert workspaces.handed_report(pass_dir) == [report]
    visits = json.loads((pass_dir / "step_visits.json").read_text())
    assert [v.get("handed") for v in visits if v["step"] == "plan_review"] == [report]
    assert all("handed" not in v for v in visits if v["step"] != "plan_review")


_ONCE_MORE = ("def main(inp):\n"
              "    again = 'visit 1' in ' '.join(str(v) for v in inp['files'].values())\n"
              "    return {'verdict': 'reloop' if again else 'proceed', 'reason': 'once more'}\n")


@needs_adapter
@needs_linux
def test_a_later_visits_files_replace_the_earlier_visits(run, sdk):
    """The added step is sent back once. What its second visit leaves is what the next
    step is handed: the file both visits wrote as the second left it, and nothing of a
    file only the first visit wrote."""
    state = _edited([*SUBMITTED["edits"], {"op": "loop", "step": "plan_review", "judge": "code",
                                           "text": _ONCE_MORE}])
    record = sdk({"plan_review": {"1": ["printf first > plan_review.md; printf gone > only_first.md"],
                                  "later": ["printf second > plan_review.md"]},
                  "implement": [LISTING, *steps._commands(8, 7)["implement"]]}, _REVIEWER)
    pass_dir = run(state)
    sent = _sent(record)
    assert ("plan_review", 2) in sent and ("implement", 2) not in sent
    last = max(visit for step, visit in sent if step == "plan_review")
    had = _had(sent[("implement", 1)])
    assert had["plan_review.md"] == _sha(b"second") and "only_first.md" not in had
    assert sent[("implement", 1)]["prompt"].endswith(
        "The step `plan_review` also wrote `plan_review.md`; it is in your workspace.")
    visits = [v for v in json.loads((pass_dir / "step_visits.json").read_text())
              if v["step"] == "plan_review"]
    assert [sorted(v["handed"]["wrote"]) for v in visits] == [
        ["only_first.md", "plan_review.md"], *[["plan_review.md"]] * (last - 1)]


_PAIR = {"op": "parallelize", "after": "plan", "new": [
    {"kind": "agent", "id": "risks", "text": "List the risks of the plan.", "tools": ["bash"]},
    {"kind": "agent", "id": "checks", "text": "List the checks the plan needs.",
     "tools": ["bash"]}]}


@needs_adapter
@needs_linux
def test_two_branches_that_leave_one_name_each_reach_the_step_after_the_join(run, sdk):
    """Two added steps run side by side and both leave ``notes.md``. The step after the
    join gets each under its writer's name, neither in the other's place, and a file
    only one left under its own name; its prompt names the paths as they are. Neither
    branch is handed the other's."""
    state = _edited([_PAIR])
    record = sdk({"risks": [LISTING, "printf 'RISKS' > notes.md; printf 'ONLY' > only_risks.md"],
                  "checks": [LISTING, "printf 'CHECKS' > notes.md"],
                  "implement": [LISTING, *steps._commands(8, 7)["implement"]]},
                 {"risks": "List the risks of the plan.",
                  "checks": "List the checks the plan needs."})
    pass_dir = run(state)
    sent = _sent(record)
    had = _had(sent[("implement", 1)])
    assert had["risks/notes.md"] == _sha(b"RISKS") and had["checks/notes.md"] == _sha(b"CHECKS")
    assert had["only_risks.md"] == _sha(b"ONLY") and "notes.md" not in had
    prompt = sent[("implement", 1)]["prompt"]
    assert prompt.endswith(
        "The step `checks` also wrote `checks/notes.md`; it is in your workspace.\n"
        "The step `risks` also wrote `risks/notes.md`, `only_risks.md`; they are in your "
        "workspace."), prompt[-400:]
    for branch in ("risks", "checks"):
        assert not {"notes.md", "only_risks.md"} & set(_had(sent[(branch, 1)]))
        assert "also wrote" not in sent[(branch, 1)]["prompt"]
    assert {(entry["name"], entry["to"], entry["as"])
            for report in workspaces.handed_report(pass_dir) for entry in report["handed"]} == {
        ("notes.md", "implement", "risks/notes.md"), ("notes.md", "implement", "checks/notes.md"),
        ("only_risks.md", "implement", "only_risks.md")}


@needs_adapter
@needs_linux
def test_nothing_is_replaced_and_what_is_not_handed_on_is_recorded_with_why(run, sdk):
    """The added step changes a file it received, writes names the pass and the
    receiving step already have, a file over the size limit, a hidden file, a cache and a
    link. None is handed on: the next step has its own files as they were and is told
    nothing; the record says each name with why, and nothing of the hidden ones."""
    state = _edited(SUBMITTED["edits"])
    record = sdk({"plan_review": [
        "echo changed >> plan.md; printf mine > output.xlsx; printf mine > inspect_reply.txt; "
        f"head -c {workspaces.HANDED_FILE_MAX_BYTES + 1} /dev/zero > big.bin; "
        "printf h > .hidden; mkdir -p __pycache__ .cache; printf c > __pycache__/x.pyc; "
        "printf c > .cache/y; ln -s plan.md link.md; true"],
        "implement": [LISTING, *steps._commands(8, 7)["implement"]]}, _REVIEWER)
    pass_dir = run(state)
    sent = _sent(record)
    had = _had(sent[("implement", 1)])
    assert had["plan.md"] == _sha(b"set B1\n")
    assert not {"big.bin", "inspect_reply.txt", "link.md", "output.xlsx"} & set(had)
    assert "also wrote" not in sent[("implement", 1)]["prompt"]
    (report,) = workspaces.handed_report(pass_dir)
    assert report["handed"] == [] and report["wrote"] == [
        "big.bin", "inspect_reply.txt", "output.xlsx", "plan.md"]
    assert {(e["name"], e["why"]) for e in report["not_handed"]} == {
        ("big.bin", workspaces.TOO_LARGE), ("inspect_reply.txt", workspaces.NAME_TAKEN),
        ("output.xlsx", workspaces.NAME_TAKEN), ("plan.md", workspaces.RECEIVED_CHANGED)}
    assert not (pass_dir / workspaces.HANDED / "plan_review" / "files").exists()


@needs_adapter
@needs_linux
def test_the_mode_alone_runs_as_before(run, sdk):
    """No step of the mode is marked, and none hands anything on: ``inspect`` leaves an
    ``output.xlsx`` it does not declare, and ``plan`` does not get it; every prompt is the
    step's own, to the byte; the run leaves no record of anything handed on."""
    from refactory_packages.spreadsheetbench_v2 import steps_port

    state = steps._state()
    assert not any("added" in node for node in state["graph"]["nodes"].values())
    record = sdk({"plan": [LISTING, *steps._commands(8, 7)["plan"]]})
    pass_dir = run(state)
    sent = _sent(record)
    assert sorted(sent) == [(step, 1) for step in sorted(steps.STEPS)]
    for (step, _visit), row in sent.items():
        assert row["prompt"] == steps_port.render(step, "Put 7 in B1.")
    assert "output.xlsx" not in _had(sent[("plan", 1)])
    assert not list(pass_dir.parent.parent.parent.rglob("handed*"))
    assert all("handed" not in v for v in json.loads((pass_dir / "step_visits.json").read_text()))


# ── the mark, who receives, and the record: no model, no seal ──────────────────

def _nodes(state: dict[str, Any]) -> dict[str, Any]:
    return state["graph"]["nodes"]


def test_only_a_step_with_tools_and_a_prompt_of_its_own_that_an_edit_added_is_marked():
    """The mark is in the saved graph. A step of the mode has none, nor has a copy of one
    or an added step without tools; an added step with tools has it, as have a copy of
    it and the pieces of a split. It survives the state's round trip."""
    reviewed = _edited(SUBMITTED["edits"])
    assert [name for name, node in _nodes(reviewed).items() if node.get("added")] == ["plan_review"]
    graph = Graph.from_state(reviewed["graph"])
    assert graph.nodes["plan_review"].added and not graph.nodes["plan"].added
    assert graph.to_state()["nodes"]["plan_review"]["added"] is True
    plain = _edited([{"op": "insert", "after": "plan", "id": "n1", "kind": "agent",
                      "text": "Review the plan."}])
    assert "added" not in _nodes(plain)["n1"]
    copies = _edited([{"op": "parallelize", "steps": ["implement"], "copies": 2}])
    assert not [name for name, node in _nodes(copies).items() if node.get("added")]
    both = _edited([*SUBMITTED["edits"], {"op": "parallelize", "steps": ["plan_review"], "copies": 2}])
    marked = sorted(name for name, node in _nodes(both).items() if node.get("added"))
    assert marked == ["plan_review", "plan_review_copy1", "plan_review_copy2"], marked
    # A step put in with no text of its own copies the step beside it, and is as it is.
    assert "added" not in _nodes(_edited([{"op": "insert", "after": "implement", "id": "c1"}]))["c1"]
    beside = _edited([*SUBMITTED["edits"], {"op": "insert", "after": "plan_review", "id": "c2"}])
    assert _nodes(beside)["c2"]["added"] is True
    split = _edited([{"op": "split", "step": "plan", "into": [
        {"kind": "agent", "id": "first", "text": "Read the notes."},
        {"kind": "agent", "id": "second", "text": "Write the plan."}]}])
    assert _nodes(split)["first"].get("added") and _nodes(split)["second"].get("added")


def test_the_receivers_are_the_steps_that_take_in_the_reply_on_both_runtimes():
    """Who receives an added step's reply is read from the graph, the same for the
    walker (`workspace.hand_on`) and the spine (the lowering's declarations): the steps
    with a sealed workspace, each with the names it has; a step of the mode has none. A
    judge's reply goes to its gate alone, which has no workspace."""
    from refactory_dsh import lowering
    from refactory_dsh.nn.graph import knob_values

    state = _edited(SUBMITTED["edits"])
    graph, values = Graph.from_state(state["graph"]), knob_values(state)
    spec = workspaces.hand_on(graph, "plan_review", values)
    assert list(spec["receivers"]) == ["implement"] and spec["without"] == []
    assert {"plan.md", "output.xlsx"} <= set(spec["receivers"]["implement"])
    assert workspaces.hand_on(graph, "plan", values) is None
    declared = lowering.node_declarations(state)
    assert declared["plan_review"]["hand_on"] == spec
    assert not [name for name, entry in declared.items()
                if name != "plan_review" and "hand_on" in entry]
    assert not [name for name, entry in lowering.node_declarations(steps._state()).items()
                if "hand_on" in entry]
    judged = _edited([{"op": "loop", "step": "plan", "judge": "agent", "text": "Check it.",
                       "tools": ["bash"]}])
    judge = workspaces.hand_on(Graph.from_state(judged["graph"]), "plan_check_judge",
                               knob_values(judged))
    assert judge["receivers"] == {} and judge["without"], judge


def _workspace(tmp_path: Path, node: str, spec: dict[str, Any], files: dict[str, bytes],
               laid: dict[str, bytes] | None = None) -> Any:
    root = tmp_path / "workspaces" / node
    path = root / f"scratch-{len(list(root.glob('scratch-*'))) + 1 if root.exists() else 1}"
    path.mkdir(parents=True)
    for name, data in {**(laid or {}), **files}.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_bytes(data)
    return workspaces.Workspace(node=node, kind="scratch", collect="files", root=root, path=path,
                                hand_on=spec, laid={n: _sha(d) for n, d in (laid or {}).items()})


def _collect(place: Any, workdir: Path, declared: tuple[str, ...] = ()) -> None:
    import os

    fd = os.open(place.path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        workspaces._collect_undeclared(place, workdir, fd, [f"{place.node}.txt", *declared])
    finally:
        os.close(fd)


_TO = {"receivers": {"next": ["next.txt"]}, "without": []}


def test_only_a_delivered_visit_hands_on_and_a_later_one_takes_its_place(tmp_path):
    """A visit's files are handed on once its reply is delivered: one that failed or is
    retried hands on nothing and leaves an earlier visit's as they were. A delivered
    visit that left none leaves the receiver none, and no sentence."""
    work = tmp_path / "pass"
    work.mkdir()
    _collect(_workspace(tmp_path, "look", _TO, {"notes.md": b"one"}), work)
    assert workspaces.handed_for(work, "next") == {"laid": [], "not": []}
    assert workspaces.with_handed("Do it.", work, "next") == "Do it."
    first = workspaces.deliver_handed(work, "look")
    assert first["handed"] == [{"name": "notes.md", "to": "next", "as": "notes.md"}]
    assert workspaces.handed_for(work, "next")["laid"] == [("look", "notes.md", "notes.md")]
    assert workspaces.with_handed("Do it.", work, "next") == (
        "Do it.\n\nThe step `look` also wrote `notes.md`; it is in your workspace.")
    assert workspaces.with_handed("Do it.", work, "other") == "Do it."
    # A second visit that is not delivered: the first visit's file stands.
    _collect(_workspace(tmp_path, "look", _TO, {"notes.md": b"two", "more.md": b"m"}), work)
    assert (work / workspaces.HANDED / "look" / "files" / "notes.md").read_bytes() == b"one"
    assert [name for _s, name, _t in workspaces.handed_for(work, "next")["laid"]] == ["notes.md"]
    # Its retry is delivered: what the retry left, and only that.
    _collect(_workspace(tmp_path, "look", _TO, {"other.md": b"three"}), work)
    workspaces.deliver_handed(work, "look")
    assert workspaces.handed_for(work, "next")["laid"] == [("look", "other.md", "other.md")]
    # A delivered visit that left nothing: nothing is handed on, and no trace is left.
    _collect(_workspace(tmp_path, "look", _TO, {}), work)
    assert workspaces.deliver_handed(work, "look") is None
    assert workspaces.handed_for(work, "next") == {"laid": [], "not": []}
    assert not (work / workspaces.HANDED / "look").exists()
    assert not (work / workspaces.HANDED_STAGED / "look").exists()
    # A step that is no added step leaves nothing at all.
    assert workspaces.deliver_handed(work, "plain") is None


def test_what_is_not_handed_on_says_why(tmp_path, monkeypatch):
    """A received file that changed, a name the pass or the receiver has, a file over
    the limit for one file or for the visit, a receiver without a workspace and a reply
    no step receives: each is recorded with its reason; a received file left as it was,
    a declared file and a hidden one are not spoken of."""
    monkeypatch.setattr(workspaces, "HANDED_FILE_MAX_BYTES", 10)
    monkeypatch.setattr(workspaces, "HANDED_VISIT_MAX_BYTES", 15)
    work = tmp_path / "pass"
    work.mkdir()
    (work / "taken.md").write_text("the pass has it")
    place = _workspace(
        tmp_path, "look", {"receivers": {"next": ["next.txt", "theirs.md"]}, "without": []},
        {"a.md": b"12345678", "b.md": b"12345678", "0big.md": b"12345678901", "taken.md": b"x",
         "theirs.md": b"x", "declared.md": b"x", ".hidden": b"x", "out/deep.md": b"d"},
        laid={"same.md": b"same", "changed.md": b"was"})
    (place.path / "changed.md").write_bytes(b"now")
    _collect(place, work, ("declared.md",))
    report = workspaces.deliver_handed(work, "look")
    assert report["handed"] == [{"name": "a.md", "to": "next", "as": "a.md"},
                                {"name": "out/deep.md", "to": "next", "as": "out/deep.md"}]
    assert {(e["name"], e["why"]) for e in report["not_handed"]} == {
        ("b.md", workspaces.TOO_LARGE), ("0big.md", workspaces.TOO_LARGE), ("changed.md", workspaces.RECEIVED_CHANGED),
        ("taken.md", workspaces.NAME_TAKEN), ("theirs.md", workspaces.NAME_TAKEN)}
    assert workspaces.handed_lines(report) == [
        "look wrote without declaring: `0big.md`, `a.md`, `b.md`, `changed.md`, `out/deep.md`, "
        "`taken.md`, `theirs.md`",
        "  `a.md` was handed to next",
        "  `out/deep.md` was handed to next",
        "  `0big.md` was not handed on: too large",
        "  `b.md` was not handed on: too large",
        "  `changed.md` was not handed on: received file changed",
        "  `taken.md` was not handed on: name taken",
        "  `theirs.md` was not handed on: name taken"]
    for node, spec, why in (("judge", {"receivers": {}, "without": ["gate"]}, workspaces.NO_WORKSPACE),
                            ("last", {"receivers": {}, "without": []}, workspaces.NO_RECEIVER)):
        _collect(_workspace(tmp_path, node, spec, {"notes.md": b"n"}), work)
        assert workspaces.deliver_handed(work, node)["not_handed"] == [{"name": "notes.md", "why": why}]


def test_one_name_from_two_steps_is_laid_under_each_steps_name_unless_that_is_taken(tmp_path):
    work = tmp_path / "pass"
    work.mkdir()
    spec = {"receivers": {"next": ["next.txt", "risks/old.md"]}, "without": []}
    for node, data in (("risks", b"r"), ("checks", b"c")):
        _collect(_workspace(tmp_path, node, spec, {"notes.md": data}), work)
        workspaces.deliver_handed(work, node)
    assert workspaces.handed_for(work, "next") == {
        "laid": [("checks", "notes.md", "checks/notes.md")],
        "not": [("risks", "notes.md", workspaces.NAME_TAKEN)]}
    assert workspaces.handed_report(work, "risks")["not_handed"] == [
        {"name": "notes.md", "why": workspaces.NAME_TAKEN, "to": "next"}]
    assert workspaces.handed_lines(workspaces.handed_report(work, "checks")) == [
        "checks wrote without declaring: `notes.md`",
        "  `notes.md` was handed to next as `checks/notes.md`"]


def test_a_trys_result_says_what_each_added_step_left_and_who_got_it(tmp_path):
    """The try's record of an item and the text the proposer reads hold each added
    step's report as plain facts; an item whose steps left nothing undeclared says
    nothing."""
    from types import SimpleNamespace

    from test_agentic_proposer import OK, _bare_session

    work = tmp_path / "pass"
    work.mkdir()
    (tmp_path / "plain").mkdir()
    (work / "taken.md").write_text("the pass has it")
    _collect(_workspace(tmp_path, "look", _TO, {"notes.md": b"one", "taken.md": b"x"}), work)
    workspaces.deliver_handed(work, "look")
    session = _bare_session(tmp_path / "session")
    session.bench = SimpleNamespace(
        try_items=lambda candidate, parent, items, until=None: {
            "records": [{"id": item, "score": 1.0, "passed": True} for item in items],
            "folders": {"t1": work, "t2": tmp_path / "plain"}, "seed": 3, "exit_ok": True,
            "error": None, "workdir": tmp_path},
        relative=lambda path: "runs/x")
    code, out, _err = session._try(["t1", "t2"])
    assert code == OK
    one, two = json.loads((session.path / "tries/1/summary.json").read_text())["items"]
    assert one["handed"] == [{
        "step": "look", "wrote": ["notes.md", "taken.md"],
        "handed": [{"name": "notes.md", "to": "next", "as": "notes.md"}],
        "not_handed": [{"name": "taken.md", "why": workspaces.NAME_TAKEN}]}]
    assert "handed" not in two
    lines = out.splitlines()
    at = lines.index("    look wrote without declaring: `notes.md`, `taken.md`")
    assert lines[at + 1:at + 3] == ["      `notes.md` was handed to next",
                                    "      `taken.md` was not handed on: name taken"]
    assert lines[at + 3].startswith("  t2: ") and out.count("without declaring") == 1


@pytest.mark.parametrize("name", ["notes.md", "table.parquet", "NOTES", "archive.tar.gz",
                                  "my notes.md"])
def test_a_file_of_any_name_a_generated_line_names_is_handed_to_the_step_that_quotes_it(name):
    """A generated line carries a file's exact name, so the step that quotes the prompt
    gets the file whatever the name's shape: an unusual extension, none, two, a space."""
    import sys

    validate = sys.modules["refactory_dsh.nn.validate"]
    from refactory_dsh.nn.graph import knob_values

    tools = {"kind": "agent", "tools": ["bash"]}
    state = _edited([
        {"op": "loop", "step": "implement", "judge": "agent", "text": "Check it.", "tools": ["bash"]},
        {"op": "insert", "after": "plan", "id": "n1", **tools, "text": "Write your notes.",
         "writes": [name]}])
    assert validate.FILE_LINE.format(name=name, who="the step `n1`") in \
        knob_values(state)["implement__task"]
    assert name in _nodes(state)["implement_check_judge"]["reads"]
    # Without the file, the step is found to be shown a name it does not have.
    graph = Graph.from_state(state["graph"])
    judge = graph.nodes["implement_check_judge"]
    graph.nodes[judge.id] = judge.with_fields(reads=tuple(r for r in judge.reads if r != name))
    assert ("implement", "implement__task", name, True) in validate.quoted_files(
        graph, knob_values(state), judge.id)
