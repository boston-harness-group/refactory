"""A ``loop`` or ``route`` judge may have tools, as a step ``insert`` adds may.

The SpreadsheetBench V2 shakedown (2026-11-23): the loop's judge had no tools
(``tool_policy: none``), its files pasted in as text, so it could not open the output
workbook or run the solution; its answers began "Let me inspect the input spreadsheet...",
and it passed 33 of 51 failures. Now an agent judge takes 'tools' through the same path as
an inserted step (`core_ops._step_nodes`): sealed, in a fresh workspace with the files it
sees -- without 'sees', in the per-item part, the item's input files too -- under the
attempt's tool rules (``E-new-node-tools``) and the Task's tool environment; its reply is
still the verdict its gate reads.
"""
from __future__ import annotations

import sys

import pytest

import item_files_ops as ifo
from refactory_dsh import lowering, workers
from refactory_dsh.nn import core_ops
from refactory_dsh.nn.graph import Graph
from refactory_dsh.optim import Candidate, Optimizer, Proposal
from refactory_dsh.workspace import is_sealed
from conftest import seed_candidate
from test_livemath_blocks import _spine, needs_spine

RUNTIMES = ["walker", pytest.param("spine", marks=needs_spine)]
LOOP = {"op": "loop", "step": "solve", "judge": "agent", "text": "Check the answer.",
        "tools": ["bash"]}
ROUTE = {"op": "route", "after": "solve", "judge": "agent", "text": "Choose.",
         "tools": ["bash"]}
#: A step after solve in the pass, so a route after solve has a next step to go on to.
POLISH = {"op": "insert", "after": "solve", "id": "polish", "kind": "agent",
          "text": "Polish the answer.", "takes_over": "solve"}


def _attempt(edits: list[dict], *, sealed: bool = True, mode=None):
    mode = mode or ifo.AgentPass()
    optimizer = Optimizer()
    optimizer.sealed_tools = (sealed, "" if sealed else "no sandbox here")
    seed = seed_candidate(mode)
    return optimizer.attempt(Proposal(edits=edits), seed, mode.invariants(), True, (),
                             protected=mode.edit_protected(), record=False)


def _nodes(out) -> dict:
    assert isinstance(out, Candidate), out
    return out.state["graph"]["nodes"]


def _code_mode(out, mode):
    """The mode an accepted candidate's code builds once written back into ``mode``'s
    code, as adopt writes it, checked to build the candidate's state."""
    from refactory_dsh.code_edits import load_mode_from_source
    from refactory_dsh.writeback import verify_round_trip, write_back

    seed = seed_candidate(mode)
    source = write_back(seed.source, seed.class_name, seed.state, out.state,
                        package=seed.package).source
    mismatch = verify_round_trip(source, seed.class_name, out.state, package=seed.package)
    assert mismatch is None, mismatch
    written, _built = load_mode_from_source(source, seed.class_name, package=seed.package,
                                            source_file=seed.source_file)
    return written


def test_a_loop_judge_with_tools_is_a_sealed_step_with_the_item_input_and_the_step_s_output():
    out = _attempt([LOOP])
    judge = _nodes(out)["solve_check_judge"]
    assert judge["tools"] == ["bash"] and is_sealed(judge)
    assert judge["workspace"]["kind"] == "scratch" and judge.get("tool_policy") is None
    # What the step wrote and the item's input file, in its sealed workspace: no collect
    # step pastes them in as text.
    assert set(judge["reads"]) == {ifo.ANSWER, ifo.INPUT}, judge["reads"]
    assert "solve_check_judge_inputs" not in _nodes(out)
    # Its reply is the verdict its gate reads, and it is told so.
    gate = _nodes(out)["solve_check"]
    assert gate["required_reads"] == ["solve_check_judge.txt"]
    assert judge["writes"] == ["solve_check_judge.txt"]
    text = out.state["knobs"][dict(judge["field_bindings"])["prompt_template"]]["value"]
    assert "first line is one word alone: proceed or reloop" in text


def test_without_tools_a_loop_judge_is_as_before():
    nodes = _nodes(_attempt([{k: v for k, v in LOOP.items() if k != "tools"}]))
    judge = nodes["solve_check_judge"]
    assert judge["tool_policy"] == "none" and not judge.get("tools")
    assert not is_sealed(judge)
    assert nodes["solve_check_judge_inputs"]["reads"] == [ifo.ANSWER]


def test_a_judge_whose_sees_names_its_files_gets_exactly_those():
    judge = _nodes(_attempt([{**LOOP, "sees": [ifo.ANSWER]}]))["solve_check_judge"]
    assert judge["reads"] == [ifo.ANSWER]


def test_a_route_judge_takes_tools_as_well():
    nodes = _nodes(_attempt([POLISH, ROUTE]))
    judge = next(n for i, n in nodes.items() if i.endswith("_judge"))
    assert judge["tools"] == ["bash"] and is_sealed(judge)
    # The item's input, and what solve wrote (renamed by polish's take-over).
    assert set(judge["reads"]) == {ifo.INPUT, *nodes["solve"]["writes"]}, judge["reads"]
    plain = _nodes(_attempt([POLISH, {k: v for k, v in ROUTE.items() if k != "tools"}]))
    judge = next(n for i, n in plain.items() if i.endswith("_judge"))
    assert judge["tool_policy"] == "none" and not judge.get("tools")


def test_judge_tools_are_checked_as_insert_s_are():
    """The same list check, the same refusal where the machine cannot seal a step, and no
    tools for a code judge."""
    refused = _attempt([{**LOOP, "tools": ["python"]}])
    assert isinstance(refused, list) and "'tools' lists the tools a new step uses" in refused[0]
    refused = _attempt([{**LOOP, "judge": "code", "text": None}])
    assert isinstance(refused, list) and "a 'code' judge runs no tools" in refused[0], refused
    refused = _attempt([LOOP], sealed=False)
    assert isinstance(refused, list) and refused[0].startswith("E-new-node-tools"), refused


def test_the_catalogue_offers_judge_tools_only_where_tools_are_offered():
    for name in ("loop", "route"):
        entry = core_ops.OPERATORS[name]
        assert "tools" in entry["fields"] and "'tools'" in entry["line"]
        line, fields = core_ops.without_tools(entry["line"], entry["fields"])
        assert "tools" not in fields and "'tools'" not in line


# ── on both runtimes: the sealed judge reads the item and the answer, then decides ──


#: A stand-in DSH CLI. The judge (sealed: its patch names the sandbox) reads the item's
#: input and the step's answer with bash, in its workspace, and decides; any other step
#: answers with the item's input it was handed nothing of.
JUDGE_AGENT = """\
import json, pathlib, subprocess, sys
patch = []
if '--patch' in sys.argv:
    last = max(i for i, arg in enumerate(sys.argv) if arg == '--patch')
    patch = json.loads(pathlib.Path(sys.argv[last + 1]).read_text())
runner = next((row['config']['runnerCommand'] for row in patch if row.get('id') == 'sandbox'),
              None)
if runner is None:
    print('my answer')
    raise SystemExit(0)
def bash(script):
    done = subprocess.run([*runner, '--ro-bind', '/', '/', '--', 'bash', '-c', script],
                          cwd=pathlib.Path.cwd(), capture_output=True, text=True, timeout=120)
    return done.stdout.strip() or 'DENIED: ' + done.stderr.strip()[-300:]
print('proceed')
print('input=' + bash('cat item/input.bin'))
print('answer=' + bash('cat answer.txt'))
"""


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_sealed_loop_judge_reads_the_item_and_the_answer_and_its_verdict_routes(
        tmp_path, runtime):
    """[walker; spine, the judge dispatched through `worker_node`]"""
    from test_sealed_tools import _sealable

    from refactory_dsh.model import DshModelClient

    _sealable()
    seed_mode = ifo.AgentPass()
    out = _attempt([LOOP], mode=seed_mode)
    assert isinstance(out, Candidate), out
    mode = _code_mode(out, seed_mode)
    script = tmp_path / "agent-cli"
    script.write_text(f"#!{sys.executable}\n" + JUDGE_AGENT)
    script.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", dsh_cli=str(script), attempts=1)
    if runtime == "walker":
        result = mode.run(tmp_path / "walker", model=client)
        assert result.exit_ok, result.error
    else:
        state = mode.state_dict()
        rc = _spine(Graph.from_state(state["graph"]), tmp_path / "spine", tmp_path,
                    mode_state=state, agent_responses={},
                    transform=lambda wf: workers.lower_workflow(
                        wf, tmp_path / "specs", client.context(),
                        lowering.node_declarations(state)))
        assert rc == 0
    judged = sorted(tmp_path.glob(f"{runtime}/passes/*/*/solve_check_judge.txt"))
    assert len(judged) == 2, judged
    for path in judged:
        text = path.read_text()
        assert text.startswith("proceed\n"), text
        assert "input=INPUT-" in text and "answer=my answer" in text, text
        # Proceeded once: the judge was not sent back, nor asked again.
        assert "[refactory:" not in text


def test_a_default_view_never_hands_on_a_sealed_session_log():
    """SpreadsheetBench V2's solve writes `.refactory-session.json` (its tool-call log,
    which nothing reads): a judge or step seeing solve by default does not get it."""
    from refactory_packages.spreadsheetbench_v2.swe_mode import Swe

    from refactory_dsh.workspace import SEALED_SESSION

    for edit in ({"op": "loop", "step": "solve", "judge": "agent"},
                 {"op": "loop", "step": "solve", "judge": "agent", "tools": ["bash"]}):
        nodes = _nodes(_attempt([edit], mode=Swe()))
        seed = Swe().state_dict()["graph"]["nodes"]
        reads = [r for k, n in nodes.items() if k not in seed for r in (n.get("reads") or ())]
        assert "output.xlsx" in reads and SEALED_SESSION not in reads, (edit, reads)


# ── a new step runs the way the step it is attached to does ───────────────


def _steps():
    from refactory_packages.spreadsheetbench_v2 import steps_mode

    return steps_mode.Steps()


#: The limits a step of the SpreadsheetBench V2 steps mode binds to the mode's knobs.
_LIMITS = [["route.max_turns", "max_turns"], ["route.bash_timeout_ms", "bash_timeout_ms"],
           ["route.bash_output_chars", "bash_output_chars"]]


@pytest.mark.parametrize("named", [["bash"], ["Bash"]])
@pytest.mark.parametrize("edit, added, neighbour", [
    ({"op": "loop", "step": "implement", "judge": "agent", "text": "Check it."},
     "implement_check_judge", "implement"),
    ({"op": "route", "after": "verify", "judge": "agent", "text": "Choose."},
     "verify_route_judge", "verify"),
    ({"op": "insert", "after": "plan", "kind": "agent", "text": "Review the plan.",
      "id": "review"}, "review", "plan"),
    ({"op": "fallback", "step": "implement", "kind": "agent", "text": "Do it simply."},
     "implement_fallback", "implement"),
])
def test_a_new_step_with_tools_runs_as_the_step_it_is_attached_to(edit, added, neighbour, named):
    """Beside a step that runs Claude Code's tools sealed, a new step's tool is that
    backend's, however the change spelled it, with the neighbour's timeout, retry and
    route limits, bound to the same knobs: one value for both, as they are tuned."""
    from refactory_dsh.workspace import sealed_backend

    out = _attempt([{**edit, "tools": named}], mode=_steps())
    nodes = _nodes(out)
    new, old = nodes[added], nodes[neighbour]
    assert new["tools"] == old["tools"] == ["Bash"]
    assert sealed_backend(new["tools"]) == sealed_backend(old["tools"]) == "claude_code"
    assert is_sealed(new)
    assert new["timeout_s"] == old["timeout_s"] and new["retry"] == old["retry"]
    assert new["role"] == old["role"]
    bound = [list(pair) for pair in new["field_bindings"]]
    assert all(pair in bound for pair in _LIMITS) and set(k for _f, k in _LIMITS) <= set(new["knobs"])
    graph = Graph.from_state(out.state["graph"])
    values = {"max_turns": 7, "bash_timeout_ms": 1234, "bash_output_chars": 99}
    assert graph.nodes[added].bound_route(values) == graph.nodes[neighbour].bound_route(values) \
        == {"max_turns": "7", "bash_timeout_ms": "1234", "bash_output_chars": "99"}


def test_a_new_step_without_tools_takes_the_limits_too_and_stays_without_tools():
    nodes = _nodes(_attempt([{"op": "loop", "step": "implement", "judge": "agent",
                              "text": "Check it."}], mode=_steps()))
    judge = nodes["implement_check_judge"]
    assert judge["tool_policy"] == "none" and not judge.get("tools")
    assert judge["retry"] == nodes["implement"]["retry"]
    assert all(pair in [list(p) for p in judge["field_bindings"]] for pair in _LIMITS)


def test_beside_a_step_on_the_shell_backend_a_new_steps_tool_is_the_shells():
    """The neighbour runs DSH's shell sealed: ``Bash`` becomes ``bash``, and a tool that
    backend does not have is refused, saying what is allowed."""
    first = _attempt([POLISH, {"op": "insert", "after": "solve", "kind": "agent", "id": "pre",
                               "text": "Prepare.", "tools": ["bash"]}])
    assert _nodes(first)["pre"]["tools"] == ["bash"]
    beside = {"op": "loop", "step": "pre", "judge": "agent", "text": "Check it."}
    assert _nodes(_attempt([*first.edits, {**beside, "tools": ["Bash"]}])
                  )["pre_check_judge"]["tools"] == ["bash"]
    refused = _attempt([*first.edits, {**beside, "tools": ["Read"]}])
    assert isinstance(refused, list)
    said = " ".join(refused)
    assert "'pre'" in said and "allowed: ['bash']" in said and "['Read']" in said


def test_beside_a_step_without_sealed_tools_a_tool_list_is_as_before():
    nodes = _nodes(_attempt([LOOP]))
    assert nodes["solve_check_judge"]["tools"] == ["bash"]
    assert "retry" not in nodes["solve_check_judge"]


def test_the_steps_the_change_did_not_add_are_as_they_were():
    mode = _steps()
    seed = seed_candidate(mode)
    out = _attempt([{"op": "loop", "step": "implement", "judge": "agent", "text": "Check it.",
                     "tools": ["bash"]}], mode=mode)
    for step, before in seed.state["graph"]["nodes"].items():
        assert _nodes(out)[step] == before, step
    for name, before in seed.state["knobs"].items():
        assert out.state["knobs"][name] == before, name


def test_a_maps_runs_take_their_neighbours_way_of_running_too():
    out = _attempt([{"op": "map", "after": "plan", "over": "plan.md", "text": "Check this line.",
                     "tools": ["bash"], "max": 2,
                     "combine": {"kind": "agent", "text": "Combine.", "tools": ["bash"]}}],
                   mode=_steps())
    nodes = _nodes(out)
    plan = nodes["plan"]
    runs = [node for name, node in nodes.items()
            if name not in seed_candidate(_steps()).state["graph"]["nodes"]
            and node["kind"] == "agent"]
    assert len(runs) == 3
    for node in runs:
        assert node["tools"] == ["Bash"] and node["retry"] == plan["retry"], node["id"]
        assert all(pair in [list(p) for p in node["field_bindings"]] for pair in _LIMITS)


# ── a sealed step a gate sends back finds the files it wrote before ───────


#: A stand-in DSH CLI. The sealed step (its patch names the sandbox) says what its
#: workspace holds of ``notes.md`` and whether its prompt names the file, then adds a
#: line to it; any other step answers.
REDO_AGENT = """\
import json, pathlib, subprocess, sys
prompt = sys.stdin.read()
patch = []
if '--patch' in sys.argv:
    last = max(i for i, arg in enumerate(sys.argv) if arg == '--patch')
    patch = json.loads(pathlib.Path(sys.argv[last + 1]).read_text())
runner = next((row['config']['runnerCommand'] for row in patch if row.get('id') == 'sandbox'),
              None)
if runner is None:
    print('my answer')
    raise SystemExit(0)
def bash(script):
    done = subprocess.run([*runner, '--ro-bind', '/', '/', '--', 'bash', '-c', script],
                          cwd=pathlib.Path.cwd(), capture_output=True, text=True, timeout=120)
    return done.stdout.strip() or 'DENIED: ' + done.stderr.strip()[-300:]
found = bash('cat notes.md 2>/dev/null || echo NOTHING')
visit = 1 if found == 'NOTHING' else 2
bash('echo "line of visit %d" >> notes.md' % visit)
print('visit %d found=[%s] told=%s' % (
    visit, found.replace(chr(10), ' / '),
    'only these files are in your working directory again: `notes.md`. Nothing else '
    'from that visit is there.' in prompt))
"""
#: Sends the step back once: until its reply says it is on its second visit.
_ONCE = ("def main(inp):\n"
         "    seen = ' '.join(str(v) for v in {**inp['facts'], **inp['files']}.values())\n"
         "    return {'verdict': 'proceed' if 'visit 2' in seen else 'reloop',\n"
         "            'reason': 'MARK-REASON'}\n")
REDO = [POLISH,
        {"op": "insert", "after": "solve", "kind": "agent", "id": "work", "text": "Work.",
         "tools": ["bash"], "writes": ["work.txt", "notes.md"]},
        {"op": "loop", "step": "work", "judge": "code", "text": _ONCE}]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_sealed_step_sent_back_finds_the_files_it_wrote_before_and_is_told(tmp_path, runtime):
    """[walker; spine, through `worker_node`] The first visit starts with no file of its
    own and is told nothing; the visit a gate sends it back to finds ``notes.md`` as it
    left it, in a fresh workspace, and its prompt says so in one line."""
    from test_sealed_tools import _sealable

    from refactory_dsh.model import DshModelClient

    _sealable()
    seed_mode = ifo.AgentPass()
    out = _attempt(REDO, mode=seed_mode)
    assert isinstance(out, Candidate), out
    mode = _code_mode(out, seed_mode)
    script = tmp_path / "agent-cli"
    script.write_text(f"#!{sys.executable}\n" + REDO_AGENT)
    script.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", dsh_cli=str(script), attempts=1)
    if runtime == "walker":
        result = mode.run(tmp_path / "walker", model=client)
        assert result.exit_ok, result.error
    else:
        state = mode.state_dict()
        rc = _spine(Graph.from_state(state["graph"]), tmp_path / "spine", tmp_path,
                    mode_state=state, agent_responses={},
                    transform=lambda wf: workers.lower_workflow(
                        wf, tmp_path / "specs", client.context(),
                        lowering.node_declarations(state)))
        assert rc == 0
    items = sorted(tmp_path.glob(f"{runtime}/passes/*/*/"))
    assert len(items) == 2, items
    for item in items:
        # The second visit's reply: what it found, and that it was told.
        assert (item / "work.txt").read_text().strip() == (
            "visit 2 found=[line of visit 1] told=True"), (item / "work.txt").read_text()
        # What it left: its earlier line, then this visit's.
        assert (item / "notes.md").read_text() == "line of visit 1\nline of visit 2\n"
        # The first visit's reply was set aside, not lost: it found nothing, told nothing.
        [first] = item.glob(".refactory/agent-delivery/*/previous/*/work.txt")
        assert first.read_text().strip() == "visit 1 found=[NOTHING] told=False"


def _receipt(run, name: str, node: str, started: str) -> None:
    from refactory_dsh.agent_delivery import ROOT

    folder = run / ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "receipt.json").write_text(
        '{"id": "%s", "node": "%s", "status": "delivered", "started": "%s"}' % (name, node, started))


def test_the_files_of_a_previous_visit_are_the_steps_own_and_only_on_a_redo(tmp_path):
    from refactory_dsh.agent_delivery import ROOT, earlier_file, earlier_outputs

    writes = ["reply.txt", "notes.md", "out.bin", "work/.refactory-session.json", "never.md"]
    for name in ("reply.txt", "notes.md", "out.bin", "work/.refactory-session.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    # No visit of its own before: a file under its write's name is another step's.
    assert earlier_outputs(tmp_path, "work", writes, [], "redo this") == []
    _receipt(tmp_path, "a1", "other", "2026-01-01")
    assert earlier_outputs(tmp_path, "work", writes, [], "redo this") == []
    _receipt(tmp_path, "b1", "work", "2026-01-02")
    # Sent back by no gate: nothing.
    assert earlier_outputs(tmp_path, "work", writes, [], "  ") == []
    # Not its reply (the prompt quotes it), not what it reads anyway, not its session log,
    # not a file it never wrote.
    assert earlier_outputs(tmp_path, "work", writes, ["out.bin"], "redo this") == ["notes.md"]
    assert earlier_file(tmp_path, "work", "notes.md") == tmp_path / "notes.md"
    # Set aside when this visit's bracket opened: found beside its latest receipt.
    _receipt(tmp_path, "b2", "work", "2026-01-03")
    for folder, index, text in (("b1", "0", "older"), ("b2", "0", "old"), ("b2", "1", "newest"),
                                ("a1", "5", "another step's")):
        kept = tmp_path / ROOT / folder / "previous" / index / "notes.md"
        kept.parent.mkdir(parents=True)
        kept.write_text(text)
    (tmp_path / "notes.md").unlink()
    assert earlier_outputs(tmp_path, "work", writes, ["out.bin"], "redo this") == ["notes.md"]
    found = earlier_file(tmp_path, "work", "notes.md")
    assert found == tmp_path / ROOT / "b2" / "previous" / "1" / "notes.md"
    assert found.read_text() == "newest"
    # A name that leaves the run directory is no file of the step's.
    assert earlier_file(tmp_path, "work", "../notes.md") is None


def test_the_line_about_earlier_files_is_said_once_and_only_with_them():
    from refactory_dsh.agent_delivery import EARLIER_FILES, FEEDBACK_HEADING, with_feedback

    line = EARLIER_FILES.format(names="`notes.md`, `out.bin`")
    # It names the files that are back, and says nothing else of that visit is.
    assert line == ("Of what you made on your previous visit, only these files are in your "
                    "working directory again: `notes.md`, `out.bin`. Nothing else from that "
                    "visit is there.")
    assert with_feedback("Do it.", "", "", ["notes.md"]) == "Do it."
    assert with_feedback("Do it.", "why", "before") == with_feedback("Do it.", "why", "before", [])
    said = with_feedback("Do it.", "why", "before", ["notes.md", "out.bin"])
    assert said.count(line) == 1 and said.startswith(FEEDBACK_HEADING) and said.endswith("\n\nDo it.")
    assert said.index("before") < said.index(line)
    # A prompt that already says the feedback gets the line alone, ahead of it.
    assert with_feedback("Do it.\nwhy\n", "why", "", ["notes.md", "out.bin"]) == f"{line}\n\nDo it.\nwhy\n"


def test_an_earlier_file_never_replaces_a_read_and_one_that_is_gone_is_left_out(tmp_path):
    from refactory_dsh import workspace as workspaces
    from refactory_dsh.agent_delivery import ROOT
    from test_sealed_tools import _sealable

    _sealable()
    (tmp_path / "in.txt").write_text("read")
    _receipt(tmp_path, "w1", "work", "2026-01-02")
    for name, text in (("notes.md", "earlier"), ("in.txt", "an older copy")):
        kept = tmp_path / ROOT / "w1" / "previous" / "0" / name
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(text)
    with workspaces.dispatched(tmp_path, "work", {"kind": "scratch"}, tools=("bash",),
                               reads=["in.txt"],
                               earlier=["in.txt", "notes.md", "gone.md", "../outside.txt"]) as place:
        assert (place.path / "in.txt").read_text() == "read"
        assert (place.path / "notes.md").read_text() == "earlier"
        assert sorted(p.name for p in place.path.iterdir() if not p.name.startswith(".")) == [
            "in.txt", "notes.md"]
        assert not (place.path.parent / "outside.txt").exists()
    # Another step's set-aside file of that name is not this step's.
    with workspaces.dispatched(tmp_path, "other", {"kind": "scratch"}, tools=("bash",),
                               earlier=["notes.md"]) as place:
        assert not (place.path / "notes.md").exists()


# ── what every step said, on every visit, is beside the item's files ──────


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_the_reply_of_a_visit_a_later_one_replaces_is_kept_beside_the_item(tmp_path, runtime):
    """[walker; spine] The step is sent back once: its second visit's reply is where its
    reply always is, and its first visit's is in ``work/visit-1/``, in the pass folder a
    proposer session is shown, not only under ``.refactory``."""
    from test_sealed_tools import _sealable

    from refactory_dsh.model import DshModelClient

    _sealable()
    seed_mode = ifo.AgentPass()
    mode = _code_mode(_attempt(REDO, mode=seed_mode), seed_mode)
    script = tmp_path / "agent-cli"
    script.write_text(f"#!{sys.executable}\n" + REDO_AGENT)
    script.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", dsh_cli=str(script), attempts=1)
    if runtime == "walker":
        assert mode.run(tmp_path / "walker", model=client).exit_ok
    else:
        state = mode.state_dict()
        assert _spine(Graph.from_state(state["graph"]), tmp_path / "spine", tmp_path,
                      mode_state=state, agent_responses={},
                      transform=lambda wf: workers.lower_workflow(
                          wf, tmp_path / "specs", client.context(),
                          lowering.node_declarations(state))) == 0
    items = sorted(tmp_path.glob(f"{runtime}/passes/*/*/"))
    assert len(items) == 2
    for item in items:
        assert (item / "work.txt").read_text().startswith("visit 2 ")
        assert sorted(p.name for p in (item / "work").iterdir()) == ["visit-1"]
        assert (item / "work" / "visit-1" / "work.txt").read_text().startswith("visit 1 ")
        # A step that ran once has no earlier visit to keep.
        assert not (item / "solve").exists() and not (item / "polish").exists()


def test_an_earlier_visits_reply_and_session_log_are_kept_by_visit(tmp_path):
    from refactory_dsh.agent_delivery import ROOT, _keep_earlier_visit
    from refactory_dsh.items import PASS_MARKER
    from refactory_dsh.workspace import own_session_log

    def aside(name: str, text: str) -> str:
        path = tmp_path / ROOT / "r1" / "previous" / "0" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return str(path)

    declared = ["reply.txt", "out.bin", "judge/.refactory-session.json"]
    moved = {name: aside(name, f"was {name}") for name in declared}
    # Outside a data pass nothing is kept.
    assert _keep_earlier_visit(tmp_path, "judge", declared, moved) is None
    (tmp_path / PASS_MARKER).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / PASS_MARKER).write_text("{}")
    assert _keep_earlier_visit(tmp_path, "judge", declared, moved) == "judge/visit-1"
    kept = tmp_path / "judge" / "visit-1"
    # Its reply and its session log; never its other outputs.
    assert sorted(p.name for p in kept.iterdir()) == [".refactory-session.json", "reply.txt"]
    assert (kept / "reply.txt").read_text() == "was reply.txt"
    assert _keep_earlier_visit(tmp_path, "judge", declared, moved) == "judge/visit-2"
    # A step that declares no session log: the one the platform kept for it is moved.
    assert own_session_log("judge", declared) is None
    assert own_session_log("added", ["added.txt"]) == "added/.refactory-session.json"
    assert own_session_log("../x", ["x.txt"]) is None
    own = tmp_path / "added" / ".refactory-session.json"
    own.parent.mkdir()
    own.write_text('{"tool_calls": []}')
    assert _keep_earlier_visit(tmp_path, "added", ["added.txt"], None) == "added/visit-1"
    assert not own.exists()
    assert (tmp_path / "added" / "visit-1" / ".refactory-session.json").read_text() == '{"tool_calls": []}'
    # Nothing to keep: no folder.
    assert _keep_earlier_visit(tmp_path, "other", ["other.txt"], None) is None
    assert not (tmp_path / "other").exists()


def test_a_sealed_claude_code_step_that_declares_no_session_log_leaves_one_in_its_pass(tmp_path):
    from types import SimpleNamespace

    from refactory_dsh import workspace as workspaces
    from refactory_dsh.items import PASS_MARKER

    place = tmp_path / "ws" / "scratch-1"
    place.mkdir(parents=True)
    workspaces.session_path(place).write_text('{"tool_calls": [{"tool": "Bash"}]}')
    run = tmp_path / "run"
    run.mkdir()

    def step(node="judge", backend="claude_code", runner=("r",)):
        return SimpleNamespace(node=node, path=place, runner=runner, backend=backend)

    log = run / "judge" / ".refactory-session.json"
    # Outside a data pass: nothing.
    workspaces._keep_own_session(step(), run, ["judge.txt"])
    assert not log.exists()
    (run / PASS_MARKER).parent.mkdir(parents=True)
    (run / PASS_MARKER).write_text("{}")
    # Another backend, or a step that declares its log: nothing of the platform's.
    workspaces._keep_own_session(step(backend="dsh"), run, ["judge.txt"])
    workspaces._keep_own_session(step(), run, ["judge.txt", "j/.refactory-session.json"])
    assert not log.exists()
    workspaces._keep_own_session(step(), run, ["judge.txt"])
    assert log.read_text() == '{"tool_calls": [{"tool": "Bash"}]}'
    # A failed dispatch keeps it too.
    log.unlink()
    workspaces.salvage_session(step(), run, ["judge.txt"])
    assert log.exists()


def test_a_reloop_the_cap_refuses_reads_the_same_in_the_record_and_the_event_log(tmp_path):
    """The gate answers ``reloop`` once more than its cap: the item's record and the
    event log both say the verdict it answered, that the cap refused it, and what the
    run took instead."""
    import json

    from refactory_dsh import items
    from test_strict_wiring import _run
    from test_platform_wiring import BASE, KnobPolished, _applied

    always = ("def main(inp):\n    return {'verdict': 'reloop', 'reason': 'MARK-REASON'}\n")
    state = _applied([{"op": "loop", "step": "solve", "judge": "code", "text": always}],
                     KnobPolished)
    _dsh, item, error = _run("walker", state, tmp_path, BASE)
    assert error is None, error
    events = [json.loads(line) for line in (item / ".refactory/events.jsonl").read_text().splitlines()]
    said = [{k: e[k] for k in ("verdict", "exhausted", "cap", "took") if k in e}
            for e in events if e.get("kind") == "node_completed" and e.get("node_id") == "solve_check"]
    cap = said[-1]["cap"]
    assert said == [*([{"verdict": "reloop"}] * cap),
                    {"verdict": "reloop", "exhausted": True, "cap": cap, "took": "proceed"}]
    record = json.loads((item / ".item_record.json").read_text())
    kept = [{k: s[k] for k in ("verdict", "exhausted", "cap", "took") if k in s}
            for s in record["steps"] if s.get("node") == "solve_check"]
    assert kept == said
    # The spine's runner marks its record the same way, from the gate's declaration.
    visit = items.mark_refused(items.gate_visit("g", "reloop"), 2, "fail_item")
    assert (visit["verdict"], visit["exhausted"], visit["cap"], visit["took"]) == (
        "reloop", True, 2, "fail_item")
    assert "took" not in items.mark_refused(items.gate_visit("g", "reloop"), 2)
    from refactory_dsh import lowering as lower
    declared = lower.node_declarations(state)["solve_check"]["reloop"]
    assert declared["on_exhausted"] == "continue" and items.TOOK["continue"] == "proceed"
    # ... and its record of a visit carries what the declaration says the run takes.
    (tmp_path / "pass" / ".refactory").mkdir(parents=True)
    items.record_visit(tmp_path / "pass", items.gate_visit("g", "reloop"),
                       {"verdicts": ["reloop"], "max_iterations": 0, **{"on_exhausted": "continue"}})
    [visit] = json.loads((tmp_path / "pass" / items.EXCHANGES_SIDECAR).read_text())
    assert (visit["verdict"], visit["exhausted"], visit["cap"], visit["took"]) == (
        "reloop", True, 0, "proceed")


def test_collecting_a_sealed_claude_code_step_keeps_the_session_log_it_did_not_declare(tmp_path):
    from refactory_dsh import workspace as workspaces
    from refactory_dsh.items import PASS_MARKER
    from test_sealed_tools import _sealable

    _sealable()
    (tmp_path / PASS_MARKER).parent.mkdir(parents=True)
    (tmp_path / PASS_MARKER).write_text("{}")
    with workspaces.dispatched(tmp_path, "judge", {"kind": "scratch"}, tools=("Bash",)) as place:
        assert place.backend == "claude_code"
        workspaces.session_path(place.path).write_text('{"tool_calls": [{"tool": "Bash"}]}')
        workspaces.collect(place, tmp_path, ["judge.txt"], final_response="ok")
    assert (tmp_path / "judge" / ".refactory-session.json").read_text() == (
        '{"tool_calls": [{"tool": "Bash"}]}')


# ── a code step's record says whether it changed its files ────────────────


def test_an_op_visit_says_what_it_did_to_each_declared_file(tmp_path):
    from refactory_dsh import items

    (tmp_path / "same.bin").write_bytes(b"\xff\x00one")
    (tmp_path / "other.bin").write_bytes(b"\xff\x00one")
    (tmp_path / "gone.txt").write_text("x")
    names = ["same.bin", "other.bin", "fresh.txt", "gone.txt", "never.txt"]
    before = items.files_before(tmp_path, names)
    assert before["fresh.txt"] is None and before["same.bin"] == before["other.bin"]
    (tmp_path / "same.bin").write_bytes(b"\xff\x00one")       # rewritten with the same bytes
    (tmp_path / "other.bin").write_bytes(b"\xff\x00two")
    (tmp_path / "fresh.txt").write_text("new")
    (tmp_path / "gone.txt").unlink()
    visit = items.op_visit(tmp_path, "fix", {}, names, before)
    assert visit["files"] == {"same.bin": "unchanged", "other.bin": "changed",
                              "fresh.txt": "new", "gone.txt": "missing", "never.txt": "missing"}
    assert set(visit["files"].values()) <= set(items.FILE_STATES)
    # Without the state before the visit, or with no declared file, the visit is as it was.
    assert "files" not in items.op_visit(tmp_path, "fix", {}, names)
    assert "files" not in items.op_visit(tmp_path, "fix", {"a": 1}, [], {})


#: A code step that writes again the file it is given: as it was, or with more.
_REWRITE = ("def main(inp):\n"
            "    return {'files': {'answer.txt': inp['files']['answer.txt'] + '%s'}}\n")


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_code_step_that_rewrites_a_file_is_recorded_as_having_changed_it_or_not(tmp_path, runtime):
    """[walker; spine] The step writes again a file it was given. Its visit says
    ``changed`` or ``unchanged`` by the file's bytes."""
    import json

    from refactory_dsh.model import DshModelClient

    script = tmp_path / "agent-cli"
    script.write_text(f"#!{sys.executable}\n" + REDO_AGENT)
    script.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", dsh_cli=str(script), attempts=1)
    for keep, said in ((False, "changed"), (True, "unchanged")):
        seed_mode = ifo.AgentPass()
        out = _attempt([{"op": "insert", "after": "solve", "kind": "code", "id": "fix",
                         "text": _REWRITE.replace("answer.txt", ifo.ANSWER)
                         % ("" if keep else " (fixed)"),
                         "writes": [ifo.ANSWER], "produces": []}], mode=seed_mode)
        assert isinstance(out, Candidate), out
        mode = _code_mode(out, seed_mode)
        if runtime == "walker":
            assert mode.run(tmp_path / said / "walker", model=client).exit_ok
        else:
            state = mode.state_dict()
            assert _spine(Graph.from_state(state["graph"]), tmp_path / said / "spine",
                          tmp_path / said, mode_state=state, agent_responses={},
                          transform=lambda wf: workers.lower_workflow(
                              wf, tmp_path / said / "specs", client.context(),
                              lowering.node_declarations(state))) == 0
        items = sorted((tmp_path / said).glob(f"{runtime}/passes/*/*/"))
        assert len(items) == 2
        for item in items:
            record = json.loads((item / ".item_record.json").read_text())
            [visit] = [s for s in record["steps"] if s.get("node") == "fix"]
            assert visit["files"] == {ifo.ANSWER: said}, visit


# ── every operator's added agent step runs the way its source does ────────


def _seed_with(tools: list[str]):
    """The steps mode's seed, its ``plan``, ``implement`` and ``verify`` given ``tools``."""
    import copy

    state = copy.deepcopy(seed_candidate(_steps()).state)
    for name in ("plan", "implement", "verify"):
        state["graph"]["nodes"][name]["tools"] = list(tools)
    return Candidate.from_state(state)


_FORK = {"op": "parallelize", "after": "plan", "new": [
    {"kind": "agent", "text": "One way.", "tools": ["bash"]},
    {"kind": "agent", "text": "Another.", "tools": ["bash"]}]}

#: Every core operator: the edit, the step its new steps take their way of running
#: from, and the steps it adds that run tools.
_ADDING = {
    "loop": ({"op": "loop", "step": "implement", "judge": "agent", "text": "Check it.",
              "tools": ["bash"]},
             "implement", ["implement_check_judge"]),
    "route": ({"op": "route", "after": "verify", "judge": "agent", "text": "Choose.",
               "tools": ["bash"]},
              "verify", ["verify_revise", "verify_route_judge"]),
    "insert": ({"op": "insert", "after": "plan", "kind": "agent", "text": "Review.",
                "id": "review", "tools": ["bash"]}, "plan", ["review"]),
    "fallback": ({"op": "fallback", "step": "implement", "kind": "agent", "text": "Simply.",
                  "tools": ["bash"]},
                 "implement", ["implement_fallback"]),
    "parallelize": ({"op": "parallelize", "after": "plan", "new": [
        {"kind": "agent", "text": "One way.", "tools": ["bash"]},
        {"kind": "agent", "text": "Another.", "tools": ["bash"]}]},
        "plan", ["plan_branch1", "plan_branch2"]),
    "split": ({"op": "split", "step": "implement", "into": [
        {"kind": "agent", "text": "First half.", "tools": ["bash"]},
        {"kind": "agent", "text": "Second half.", "tools": ["bash"]}]},
        "implement", ["implement_a", "implement_b"]),
    # A branch beside two others: a copy of one, and one with its own text.
    "branch copy": ([_FORK, {"op": "branch", "fork": "plan_fork"}],
                    "plan", ["plan_branch1", "plan_branch2", "plan_fork_branch"]),
    "branch own text": ([_FORK, {"op": "branch", "fork": "plan_fork", "kind": "agent",
                                 "text": "A third way.", "tools": ["bash"]}],
                        "plan", ["plan_branch1", "plan_branch2", "plan_fork_branch"]),
    # A step made from two: with the tools they share, and with tools the edit names.
    "merge": ({"op": "merge", "steps": ["implement", "verify"]},
              "implement", ["implement_verify"]),
    "merge own tools": ({"op": "merge", "steps": ["implement", "verify"], "text": "Both.",
                         "tools": ["bash"]}, "implement", ["implement_verify"]),
    # The operators that add no step: what is there afterwards still runs as it did.
    "remove": ([_FORK, {"op": "remove", "step": "plan_branch2"}], "plan", ["plan_branch1"]),
    "rewire": ({"op": "rewire", "step": "verify", "sees": ["task", "prepare", "inspect", "plan"]},
               "plan", []),
    "serialize": ([_FORK, {"op": "serialize", "fork": "plan_fork"}],
                  "plan", ["plan_branch1", "plan_branch2"]),
    "map": ({"op": "map", "after": "plan", "over": "plan.md", "text": "Check this line.",
             "tools": ["bash"], "max": 2, "combine": {"kind": "agent", "text": "Combine.", "tools": ["bash"]}},
            "plan", ["plan_map_1", "plan_map_2", "plan_map_combine"]),
}


def test_the_table_names_every_core_operator():
    from refactory_dsh.nn.core_ops import CORE_OPS

    assert {name.split()[0] for name in _ADDING} == set(CORE_OPS)


@pytest.mark.parametrize("theirs", [["Bash"], ["Read", "Bash"]])
@pytest.mark.parametrize("operator", sorted(_ADDING))
def test_every_operators_added_agent_step_runs_as_its_source_does(operator, theirs):
    """Whatever operator adds it, and whether it is new or a copy: the source's backend
    and whole tool list, its timeout, its retry, and its limits on the same knobs."""
    from refactory_dsh.workspace import sealed_backend

    edit, source, expected = _ADDING[operator]
    mode, seed_cand = _steps(), _seed_with(theirs)
    optimizer = Optimizer()
    optimizer.sealed_tools = (True, "")
    out = optimizer.attempt(Proposal(edits=edit if isinstance(edit, list) else [edit]), seed_cand, mode.invariants(), True, (),
                            protected=mode.edit_protected(), record=False)
    nodes = _nodes(out)
    seed = seed_cand.state["graph"]["nodes"]
    old = nodes.get(source) or seed[source]
    added = sorted(name for name, node in nodes.items()
                   if name not in seed and node["kind"] == "agent" and node.get("tools"))
    assert added == sorted(expected)
    for name in added:
        new = nodes[name]
        assert new["tools"] == old["tools"] == theirs, name
        assert sealed_backend(new["tools"]) == sealed_backend(old["tools"]), name
        assert new["timeout_s"] == old["timeout_s"] and new["retry"] == old["retry"], name
        bound = [list(pair) for pair in new["field_bindings"]]
        assert [pair for pair in bound if pair[0].startswith("route.")] == _LIMITS, name
        assert {knob for _field, knob in _LIMITS} <= set(new["knobs"]), name


def test_a_new_branch_runs_as_a_branch_beside_it_rather_than_the_step_before_the_fork():
    import copy

    mode, optimizer = _steps(), Optimizer()
    optimizer.sealed_tools = (True, "")

    def attempt(edits, parent):
        return optimizer.attempt(Proposal(edits=edits), parent, mode.invariants(), True, (),
                                 protected=mode.edit_protected(), record=False)

    state = copy.deepcopy(attempt([_FORK], _seed_with(["Bash"])).state)
    state["graph"]["nodes"]["plan_branch1"]["timeout_s"] = 77
    out = attempt([{"op": "branch", "fork": "plan_fork", "kind": "agent",
                    "text": "A third way.", "tools": ["bash"]}], Candidate.from_state(state))
    assert _nodes(out)["plan_fork_branch"]["timeout_s"] == 77



def test_an_item_file_the_step_already_reads_a_copy_of_is_not_given_twice():
    """The steps mode's steps read ``input.xlsx``, the working copy of the item's
    ``item/input.xlsx``. A new tool step beside them reads what they read, so the item
    file of the same name is not added; one it reads no file named like is."""
    nodes = _nodes(_attempt([{"op": "loop", "step": "implement", "judge": "agent",
                              "text": "Check it.", "tools": ["bash"]}], mode=_steps()))
    reads = nodes["implement_check_judge"]["reads"]
    assert "input.xlsx" in reads and "item/input.xlsx" not in reads
    assert len(reads) == len(set(reads))
    # A step that reads no file of that name still gets the item's.
    added = _nodes(_attempt([POLISH, {"op": "insert", "after": "solve", "kind": "agent",
                                      "id": "pre", "text": "Prepare.", "tools": ["bash"]}]))
    assert ifo.INPUT in added["pre"]["reads"]


# ── a redo that leaves its earlier file as it was is recorded as that ─────


#: `REDO_AGENT`, but its second visit writes nothing: the file it was given again stays.
REDO_NOTHING = REDO_AGENT.replace(
    """bash('echo "line of visit %d" >> notes.md' % visit)""",
    """if visit == 1:
    bash('echo "line of visit 1" >> notes.md')""")


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("writes_again", [False, True])
def test_a_redo_that_leaves_its_earlier_file_is_delivered_and_said_to_be_unchanged(
        tmp_path, runtime, writes_again):
    """[walker; spine] The step is sent back and writes nothing. Its file is the one it
    was given again: the visit is delivered and the item goes on, and its receipt, the
    item's record and the visits beside the item's files say the file is unchanged since
    visit 1. A redo that does write it says nothing of the kind."""
    import json

    from test_sealed_tools import _sealable

    from refactory_dsh import items
    from refactory_dsh.agent_delivery import ROOT
    from refactory_dsh.model import DshModelClient

    assert REDO_NOTHING != REDO_AGENT
    _sealable()
    seed_mode = ifo.AgentPass()
    mode = _code_mode(_attempt(REDO, mode=seed_mode), seed_mode)
    script = tmp_path / "agent-cli"
    script.write_text(f"#!{sys.executable}\n" + (REDO_AGENT if writes_again else REDO_NOTHING))
    script.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", dsh_cli=str(script), attempts=1)
    if runtime == "walker":
        assert mode.run(tmp_path / "walker", model=client).exit_ok
    else:
        state = mode.state_dict()
        assert _spine(Graph.from_state(state["graph"]), tmp_path / "spine", tmp_path,
                      mode_state=state, agent_responses={},
                      transform=lambda wf: workers.lower_workflow(
                          wf, tmp_path / "specs", client.context(),
                          lowering.node_declarations(state))) == 0
    passes = sorted(tmp_path.glob(f"{runtime}/passes/*/*/"))
    assert len(passes) == 2
    same = {} if writes_again else {"notes.md": 1}
    for item in passes:
        assert (item / "notes.md").read_text() == (
            "line of visit 1\nline of visit 2\n" if writes_again else "line of visit 1\n")
        receipts = sorted((json.loads(path.read_text())
                           for path in (item / ROOT).glob("*/receipt.json")),
                          key=lambda receipt: receipt["started"])
        work = [receipt for receipt in receipts if receipt["node"] == "work"]
        assert [receipt["status"] for receipt in work] == ["delivered", "delivered"]
        assert [receipt["missing_or_unchanged"] for receipt in work] == [[], []]
        assert [receipt.get("unchanged_since", {}) for receipt in work] == [{}, same]
        # Where the first visit's reply was kept is said on its receipt.
        assert [receipt.get("kept_at") for receipt in work] == ["work/visit-1", None]
        assert (item / "work/visit-1/work.txt").read_text().startswith("visit 1 ")
        # The item's record, and what a reader of the item's files is given.
        record = json.loads((item / items.PASS_RECORD).read_text())
        assert record.get("unchanged", []) == (
            [] if writes_again else [{"step": "work", "visit": 2, "files": same}])
        listed = json.loads((item / "step_visits.json").read_text())
        visits = items.agent_visits(item)
        # The file holds every visit, less the replies the record's exchanges hold.
        assert listed == [{k: v for k, v in visit.items() if k != "reply"} for visit in visits]
        assert [e["response"] for e in record["exchanges"]] == [v["reply"] for v in visits]
        assert [(visit["step"], visit["visit"]) for visit in visits] == [
            ("solve", 1), ("work", 1), ("work", 2), ("polish", 1)]
        assert [visit["reply"].split(" found")[0] for visit in visits if visit["step"] == "work"] == [
            "visit 1", "visit 2"]
        assert [visit.get("unchanged_since", {}) for visit in visits] == [{}, {}, same, {}]


def test_every_visit_is_listed_with_its_reply_and_tool_calls_from_the_platforms_records(tmp_path):
    """Receipts and session logs alone: a step the pipeline had and one an edit added,
    a visit a later one replaced (its files kept in ``<step>/visit-<n>/``), a failed
    attempt (the same visit as the one that then delivered) and a step with no log."""
    import json

    from refactory_dsh import items
    from refactory_dsh.agent_delivery import ROOT

    def receipt(name, node, started, status="delivered", writes=(), reply=None, **more):
        folder = tmp_path / ROOT / name
        folder.mkdir(parents=True)
        (folder / "receipt.json").write_text(json.dumps({
            "id": name, "node": node, "status": status, "started": started,
            "writes": list(writes), **more}))
        if reply is not None:
            (folder / "final-response.txt").write_text(reply)

    def log(path, tool, turns):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(
            {"tool_calls": [{"tool": tool}, "not a call"], "num_turns": turns,
             "turn_limit_reached": turns > 5, "max_turns": 50}))

    own = ["work_reply.txt", "out.bin", "work/.refactory-session.json"]
    receipt("r1", "work", "01", writes=own, reply="first", kept_at="work/visit-1")
    log("work/visit-1/.refactory-session.json", "A", 2)
    receipt("r2", "judge", "02", writes=["judge.txt"], reply="reloop", kept_at="judge/visit-1")
    log("judge/visit-1/.refactory-session.json", "B", 1)
    receipt("r3", "work", "03", status="failed", writes=own)
    receipt("r4", "work", "04", writes=own, reply="second", unchanged_since={"out.bin": 1})
    log("work/.refactory-session.json", "C", 9)
    receipt("r5", "judge", "05", writes=["judge.txt"])
    (tmp_path / "judge.txt").write_text("proceed")
    log("judge/.refactory-session.json", "D", 1)
    receipt("r6", "plain", "06", writes=["plain.txt"], reply="no tools")
    receipt("r7", "plain", "07", status="pending", writes=["plain.txt"])
    assert items.agent_visits(tmp_path) == [
        {"step": "work", "visit": 1, "status": "delivered", "reply": "first",
         "tool_calls": [{"tool": "A"}], "num_turns": 2, "turn_limit_reached": False},
        {"step": "judge", "visit": 1, "status": "delivered", "reply": "reloop",
         "tool_calls": [{"tool": "B"}], "num_turns": 1, "turn_limit_reached": False},
        {"step": "work", "visit": 2, "status": "failed", "reply": ""},
        {"step": "work", "visit": 2, "status": "delivered", "reply": "second",
         "tool_calls": [{"tool": "C"}], "num_turns": 9, "turn_limit_reached": True,
         "unchanged_since": {"out.bin": 1}},
        {"step": "judge", "visit": 2, "status": "delivered", "reply": "proceed",
         "tool_calls": [{"tool": "D"}], "num_turns": 1, "turn_limit_reached": False},
        {"step": "plain", "visit": 1, "status": "delivered", "reply": "no tools"},
    ]
    assert items.unchanged_outputs(tmp_path) == [
        {"step": "work", "visit": 2, "files": {"out.bin": 1}}]
    assert items.unchanged_outputs(None) == [] and items.agent_visits(tmp_path / "none") == []
    # Finishing the pass leaves them beside the item's files; a pass with none, no file.
    items.mark_pass_complete(tmp_path)
    assert json.loads((tmp_path / "step_visits.json").read_text()) == [
        {k: v for k, v in visit.items() if k != "reply"} for visit in items.agent_visits(tmp_path)]
    (tmp_path / "none").mkdir()
    items.mark_pass_complete(tmp_path / "none")
    assert not (tmp_path / "none" / "step_visits.json").exists()
    # Its name is its own: a step snapshot's visit counter keeps the name it had.
    assert (items.AGENT_VISITS, items.STEP_VISITS) == ("step_visits.json", "visits")
    from refactory_dsh.optim import step_run

    (tmp_path / "snapshot").mkdir()
    (tmp_path / "snapshot" / "visits").write_text("2")
    assert step_run._visits(tmp_path / "snapshot") == " (visit 2 of 2)"

    # What a package writes of them for an item that ran more than its own steps.
    from refactory_packages.spreadsheetbench_v2 import swe_ops
    from types import SimpleNamespace

    ctx = SimpleNamespace(workdir=tmp_path)
    visits = swe_ops.every_visit(ctx, ("work", "plain"))
    assert [(v["step"], v["visit"]) for v in visits] == [
        ("work", 1), ("judge", 1), ("work", 2), ("judge", 2), ("plain", 1)]
    assert swe_ops.visits_conversation(visits)[2] == {
        "role": "assistant", "step": "work", "visit": 2, "content": "second"}
    assert swe_ops.visits_calls(visits)[0] == {
        "step": "work", "visit": 1, "n_turns": 2, "turn_limit_reached": False,
        "calls": [{"tool": "A"}]}
    assert len(swe_ops.visits_calls(visits)) == 4
    # A step's turns are those of all its visits; a step with no session log has none known.
    turns = swe_ops.visits_turns(visits)
    assert turns["work"] == sum(v["num_turns"] for v in visits if v["step"] == "work") > 2
    assert turns["plain"] is None and set(turns) == {"work", "judge", "plain"}
    # The pipeline as built, each of its steps once in order: nothing to add.
    for name in ("r2", "r3", "r4", "r5"):
        (tmp_path / ROOT / name / "receipt.json").unlink()
    assert swe_ops.every_visit(ctx, ("work", "plain")) is None
    assert swe_ops.every_visit(ctx, ("plain", "work")) is not None


def test_a_file_left_alone_over_several_visits_is_unchanged_since_the_first_of_them(tmp_path):
    import json

    from refactory_dsh.agent_delivery import ROOT, _restored

    (tmp_path / "notes.md").write_text("kept")
    for name, more in (("v1", {}), ("v2", {}), ("v3", {"unchanged_since": {"notes.md": 2}})):
        folder = tmp_path / ROOT / name
        folder.mkdir(parents=True)
        (folder / "receipt.json").write_text(json.dumps(
            {"id": name, "node": "work", "status": "delivered", "started": name, **more}))
    held = _restored(tmp_path, "work", ["notes.md", "gone.md"])
    assert list(held) == ["notes.md"] and held["notes.md"]["since"] == 2
    # Changed on the visit before this one: unchanged since that visit at most.
    (tmp_path / ROOT / "v3" / "receipt.json").write_text(json.dumps(
        {"id": "v3", "node": "work", "status": "delivered", "started": "v3"}))
    assert _restored(tmp_path, "work", ["notes.md"])["notes.md"]["since"] == 3


def test_a_step_beside_another_shares_its_route_limits_and_nothing_else_of_its_own():
    """Its neighbour's other bound settings and its system prompt stay the neighbour's."""
    import copy

    mode, optimizer = _steps(), Optimizer()
    optimizer.sealed_tools = (True, "")
    state = copy.deepcopy(_seed_with(["Bash"]).state)
    plan = state["graph"]["nodes"]["plan"]
    plan["field_bindings"] = [*plan["field_bindings"], ["max_iterations", "max_turns"]]
    out = optimizer.attempt(
        Proposal(edits=[{"op": "insert", "after": "plan", "kind": "agent", "id": "review",
                         "text": "Review.", "tools": ["bash"]}]),
        Candidate.from_state(state), mode.invariants(), True, (),
        protected=mode.edit_protected(), record=False)
    new = _nodes(out)["review"]
    assert [list(pair) for pair in new["field_bindings"] if pair[0] == "max_iterations"] == []
    assert [list(p) for p in new["field_bindings"] if p[0].startswith("route.")] == _LIMITS
    knobs = out.state["knobs"]
    assert knobs["review__system_prompt"]["value"] == "You are one step of a pipeline."
    assert knobs["plan__system_prompt"]["value"] != knobs["review__system_prompt"]["value"]
    # A step made from it keeps that setting on the same knob, as it keeps the limits.
    out = optimizer.attempt(
        Proposal(edits=[{"op": "split", "step": "plan", "into": [
            {"kind": "agent", "text": "First half.", "tools": ["bash"]},
            {"kind": "agent", "text": "Second half.", "tools": ["bash"]}]}]),
        Candidate.from_state(state), mode.invariants(), True, (),
        protected=mode.edit_protected(), record=False)
    for name in ("plan_a", "plan_b"):
        bound = [list(pair) for pair in _nodes(out)[name]["field_bindings"]]
        assert ["max_iterations", "max_turns"] in bound, name
        assert [pair for pair in bound if pair[0].startswith("route.")] == _LIMITS, name


def test_a_route_the_edit_names_is_the_new_steps_not_its_neighbours():
    import copy

    import structure_fuzz as sf
    from refactory_dsh.workers import StepRoutes

    mode, optimizer = _steps(), Optimizer()
    optimizer.sealed_tools = (True, "")
    optimizer.step_routes = StepRoutes(sf.ROUTE_BASE, node_routes=sf.ROUTE_MAPS)
    state = copy.deepcopy(_seed_with(["Bash"]).state)
    state["graph"]["nodes"]["plan"]["route"] = {"effort": "low"}

    def added(**own):
        out = optimizer.attempt(
            Proposal(edits=[{"op": "insert", "after": "plan", "kind": "agent", "id": "review",
                             "text": "Review.", "tools": ["bash"], **own}]),
            Candidate.from_state(state), mode.invariants(), True, (),
            protected=mode.edit_protected(), record=False)
        return _nodes(out)["review"]["route"]

    assert added() == {"effort": "low"}
    assert added(route={"model": "m-small"}) == {"model": "m-small"}


# ── a step that quotes another reads its prompts, and keeps them when it goes ──


def _then(parent, edits, mode=None):
    mode, optimizer = mode or _steps(), Optimizer()
    optimizer.sealed_tools = (True, "")
    return optimizer.attempt(Proposal(edits=edits), parent, mode.invariants(), True, (),
                             protected=mode.edit_protected(), record=False)


def _sent(candidate, step: str) -> str:
    """The prompt ``step`` is sent, every slot given a value."""
    from types import SimpleNamespace

    from refactory_dsh.nn.executor.context import render
    from refactory_dsh.nn.graph import knob_values
    from refactory_dsh.nn.validate import template_names

    knobs = knob_values(candidate.state)
    text = str(Graph.from_state(candidate.state["graph"]).nodes[step].bound("prompt_template", knobs))
    names = template_names(text) | {n for v in knobs.values() if isinstance(v, str)
                                    for n in template_names(v)}
    return render(text, SimpleNamespace(knobs=knobs, facts={n: f"<{n}>" for n in names - set(knobs)}))


_REVIEW = {"op": "insert", "after": "plan", "kind": "agent", "id": "review",
           "text": "Review the plan.", "tools": ["bash"]}
_GOES = {
    "split": {"op": "split", "step": "plan", "into": [
        {"kind": "agent", "text": "Draft the plan."}, {"kind": "agent", "text": "Finish it."}]},
    "merge": {"op": "merge", "steps": ["inspect", "plan"], "text": "Look, then plan."},
}


@pytest.mark.parametrize("where", ["after", "before"])
@pytest.mark.parametrize("goes", sorted(_GOES))
def test_a_quote_keeps_the_text_of_a_step_that_is_split_or_merged_away(goes, where):
    """The step that quotes ``plan`` is sent the same prompt before and after ``plan`` is
    replaced: the quote holds the text as it stood, its slots filled, and no slot is
    left for a knob that went with the step. A slot of that text the quoting step is not
    given (before ``plan``: its own output, which ``plan`` reads) is filled only when
    there is something to fill it, so the step needs no more than it did."""
    from refactory_dsh.nn.graph import knob_values

    one = _then(_seed_with(["Bash"]), [{**_REVIEW, "after": None, where: "plan"}])
    before = _sent(one, "review")
    assert "{{" not in before and "## What `plan` was asked to do" in before
    plan_text = knob_values(one.state)["plan__task"]
    assert plan_text.splitlines()[0] in before
    edit = _GOES[goes]
    if (goes, where) == ("merge", "before"):  # the step now before ``plan`` is the new one
        edit = {**edit, "steps": ["plan", "implement"]}
    two = _then(one, [edit])
    assert isinstance(two, Candidate), two
    assert "plan__task" not in two.state["knobs"]
    # The same text, said of a step that is gone: ``plan`` is no step any more.
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.core_ops.build import QUOTE_INTRO, QUOTE_INTRO_GONE, QUOTE_NOW

    assert "plan" not in two.state["graph"]["nodes"]
    assert QUOTE_INTRO.format(step="plan") in before
    # ... and the step that writes its output now is named (the one whose send-back the
    # quote opens with from here on).
    [writer] = [name for name, node in two.state["graph"]["nodes"].items()
                if "plan_reply.txt" in (node.get("writes") or ())]
    gone = QUOTE_INTRO_GONE.format(step="plan") + QUOTE_NOW.format(now=writer)
    assert _sent(two, "review") == before.replace(QUOTE_INTRO.format(step="plan"), gone)
    values = knob_values(two.state)
    review = Graph.from_state(two.state["graph"]).nodes["review"]
    assert review.quoted_knobs(values) == []
    # Nothing of the step is left quoting a knob that is no more: not its fields, not
    # its knobs' defaults, so each knob can be set back to its default.
    stored = two.state["graph"]["nodes"]["review"]
    for field, knob in stored["field_bindings"]:
        if field not in ("system_prompt_template", "prompt_template"):
            continue
        entry = two.state["knobs"][knob]
        for text in (stored.get(field) or "", entry["value"], entry["spec"]["default"]):
            assert "plan__" not in text and "the step `plan` received" not in text, (knob, text)
        back = nn_edits.apply({"op": "set_knob", "name": knob, "value": entry["spec"]["default"]},
                              two.state)
        assert back["knobs"][knob]["value"] == entry["spec"]["default"]
    # Before ``review`` has run nothing fills the section ``plan`` had for its output:
    # the kept quote leaves it out, heading and all, as the live quote did.
    def first_visit(candidate) -> str:
        from types import SimpleNamespace

        from refactory_dsh.nn.executor.context import render
        from refactory_dsh.nn.validate import template_names

        knobs = knob_values(candidate.state)
        node = Graph.from_state(candidate.state["graph"]).nodes["review"]
        text = str(node.bound("prompt_template", knobs))
        names = template_names(text) | {n for v in knobs.values() if isinstance(v, str)
                                        for n in template_names(v)}
        return render(text, SimpleNamespace(knobs=knobs, facts={
            n: f"<{n}>" for n in names - set(knobs) if n != "review"}))

    assert "## Review" in plan_text if where == "before" else "## Review" not in plan_text
    for candidate in (one, two):
        assert "{{" not in first_visit(candidate) and "## Review" not in first_visit(candidate)
    assert first_visit(two) == first_visit(one).replace(QUOTE_INTRO.format(step="plan"), gone)


def test_a_kept_quote_opens_with_the_send_back_of_the_step_that_writes_the_output_now(tmp_path):
    """A judge of ``verify`` quotes what ``verify`` received. ``verify`` is split: the piece
    that writes its reply is the one judged now, and the judge's quote opens with what
    that piece was handed when it was sent back, as it did with ``verify``'s. Split again,
    the sentence follows the piece that writes it then; removed, it names none."""
    from refactory_dsh.agent_delivery import FEEDBACK_HEADING, delivered_prompt
    from refactory_dsh.nn.core_ops.build import QUOTE_INTRO_GONE, QUOTE_NOW
    from refactory_dsh.nn.graph import knob_values

    mode = _steps()
    optimizer = Optimizer()
    optimizer.sealed_tools = (True, "")

    def attempt(edit, parent):
        out = optimizer.attempt(Proposal(edits=[edit]), parent, mode.invariants(), True, (),
                                protected=mode.edit_protected(), record=False)
        assert isinstance(out, Candidate), out
        return out

    def judge_prompt(candidate) -> str:
        knobs = knob_values(candidate.state)
        node = Graph.from_state(candidate.state["graph"]).nodes["verify_check_judge"]
        return str(node.bound("prompt_template", knobs))

    def writer(candidate) -> str:
        [name] = [name for name, node in _nodes(candidate).items()
                  if "verify_reply.txt" in (node.get("writes") or ())]
        return name

    parts = [{"kind": "agent", "text": "The first part."}, {"kind": "agent", "text": "The second part."}]
    one = attempt({"op": "loop", "step": "verify", "judge": "agent", "text": "Check it.",
                   "tools": ["bash"]}, seed_candidate(mode))
    two = attempt({"op": "split", "step": "verify", "into": parts}, one)
    piece = writer(two)
    assert piece != "verify"
    said = QUOTE_INTRO_GONE.format(step="verify") + QUOTE_NOW.format(now=piece)
    assert judge_prompt(two).count(said) == 1
    # The piece is sent back; the judge's next prompt says what it was handed.
    delivered_prompt(tmp_path, piece, "Its task.", "The totals are wrong.")
    sent = delivered_prompt(tmp_path, "verify_check_judge", judge_prompt(two), "")
    assert f"{said}\n----------\n{FEEDBACK_HEADING}\n\nThe totals are wrong.\n\n" in sent
    # A visit handed nothing: the quote as it is.
    delivered_prompt(tmp_path, piece, "Its task.", "")
    assert delivered_prompt(tmp_path, "verify_check_judge", judge_prompt(two), "") == judge_prompt(two)
    # Split again: the sentence follows the step that writes the reply then.
    three = attempt({"op": "split", "step": piece, "into": parts}, two)
    assert writer(three) not in (piece, "verify")
    assert judge_prompt(three).count(
        QUOTE_INTRO_GONE.format(step="verify") + QUOTE_NOW.format(now=writer(three))) == 1
    assert f"`{piece}`" not in judge_prompt(three)


@pytest.mark.parametrize("new_step_tools", [True, False])
def test_the_candidate_says_what_leaves_each_agent_step_an_operator_adds(new_step_tools):
    """Whatever operator adds an agent step, the candidate's note for the step says what
    later steps get from it -- its reply, and the files it declares, each named where
    another step reads it and said to be read by none otherwise -- and that a step with tools keeps any other file it writes in its
    workspace. It is in the step's one note, after what the step sees, and is said with
    the setting for new steps' tools off too. A step that was there is not spoken of."""
    mode = _steps()
    optimizer = Optimizer()
    optimizer.sealed_tools = (True, "")
    optimizer.new_step_tools = new_step_tools

    def notes(edit: dict) -> list[str]:
        made = optimizer.attempt(Proposal(edits=[edit]), seed_candidate(mode), mode.invariants(),
                                 True, (), protected=mode.edit_protected(), record=False)
        assert isinstance(made, Candidate), made
        return [note for note in made.notes if "later steps get from" in note]

    def of(step: str, said: list[str]) -> str:
        [note] = [note for note in said if f"later steps get from {step} " in note]
        return note.split("; later steps get from ")[-1].removeprefix("later steps get from ")

    # Each is a step an operator added: what it leaves undeclared goes on with its reply.
    none = ("; it declares no other file; any file it leaves in its workspace is handed to "
            "the steps with tools that receive its reply")
    # (To no step, where only steps without a workspace get its reply: `workspace.hand_on`.)
    nobody = "; it declares no other file; any file it leaves in its workspace is handed to no step"
    other_nobody = "; any other file it leaves in its workspace is handed to no step"
    tools = {"tools": ["bash"]} if new_step_tools else {}
    kept = none if new_step_tools else ""
    said = notes({"op": "insert", "after": "plan", "id": "audit", "kind": "agent",
                  "text": "Audit the plan.", **tools})
    assert of("audit", said) == "audit its reply ({{audit}})" + kept  # the fact is what is read
    assert len(said) == 1  # the steps that were there are not spoken of
    if new_step_tools:
        # One note for the step: what it sees, then what leaves it.
        assert said[0].startswith("audit (tools, in the per-item part) ")
    if new_step_tools:  # a step that stands in for one that writes files has tools
        said = notes({"op": "fallback", "step": "plan", "kind": "agent",
                      "text": "A simpler way.", **tools})
        assert of("plan_fallback", said) == (
            "plan_fallback its reply (`plan_reply.txt`) and the file(s) it declares "
            "(`plan.md`)" + other_nobody)
        said = notes({"op": "route", "after": "verify", "judge": "agent", "text": "Good?",
                      "to": {"proceed": "finalize", "repair": {
                          "kind": "agent", "id": "verify_repair", "text": "Fix output.xlsx.",
                          "takes_over": "verify", **tools}}})
        assert of("verify_repair", said).startswith("verify_repair its reply (")
        assert of("verify_route_judge", said).startswith("verify_route_judge its reply (")
    said = notes({"op": "loop", "step": "verify", "judge": "agent", "text": "Check it.", **tools})
    assert of("verify_check_judge", said) == (
        "verify_check_judge its reply (`verify_check_judge.txt`)"
        + (nobody if new_step_tools else ""))
    if not new_step_tools:
        return  # the pieces of a split step keep its tools
    said = notes({"op": "split", "step": "verify", "into": [
        {"kind": "agent", "text": "The first part."}, {"kind": "agent", "text": "The second part."}]})
    assert of("verify_b", said) == (
        "verify_b its reply (`verify_reply.txt`) and the file(s) it declares "
        "(`output.xlsx`); no step reads `verify_report.md`" + other_nobody)
    assert of("verify_a", said) == "verify_a its reply ({{verify_a}})" + none


def test_a_kept_quote_names_the_piece_the_edit_made_not_a_step_that_wrote_the_file_before(tmp_path):
    """A route's way takes over ``verify``'s files, so both write them. Judged, then
    split: the judge's kept quote names the piece the split made, and opens with that
    piece's send-back; it is not said of ``verify``, which wrote the file all along. The
    line for the way's own files is not in the judge's prompt."""
    from refactory_dsh.agent_delivery import FEEDBACK_HEADING, delivered_prompt
    from refactory_dsh.nn.core_ops.build import QUOTE_INTRO_GONE, QUOTE_NOW
    from refactory_dsh.nn.graph import knob_values

    mode = _steps()
    optimizer = Optimizer()
    optimizer.sealed_tools = (True, "")
    current = seed_candidate(mode)
    for edit in (
            {"op": "route", "after": "verify", "judge": "agent", "text": "Good?",
             "to": {"proceed": "finalize", "repair": {
                 "kind": "agent", "id": "verify_repair", "text": "Fix output.xlsx.",
                 "takes_over": "verify", "tools": ["bash"]}}},
            {"op": "loop", "step": "verify_repair", "judge": "agent", "text": "Check it.",
             "tools": ["bash"]},
            {"op": "split", "step": "verify_repair", "into": [
                {"kind": "agent", "text": "The first part."},
                {"kind": "agent", "text": "The second part."}]}):
        current = optimizer.attempt(Proposal(edits=[edit]), current, mode.invariants(), True, (),
                                    protected=mode.edit_protected(), record=False)
        assert isinstance(current, Candidate), current
    nodes = _nodes(current)
    assert "verify_reply.txt" in nodes["verify"]["writes"]
    [piece] = [name for name, node in nodes.items()
               if name.startswith("verify_repair_") and "verify_reply.txt" in (node.get("writes") or ())]
    judge = Graph.from_state(current.state["graph"]).nodes["verify_repair_check_judge"]
    prompt = str(judge.bound("prompt_template", knob_values(current.state)))
    said = QUOTE_INTRO_GONE.format(step="verify_repair") + QUOTE_NOW.format(now=piece)
    assert prompt.count(said) == 1 and "writes" not in prompt.replace(said, "")
    delivered_prompt(tmp_path, piece, "Its task.", "The totals are wrong.")
    sent = delivered_prompt(tmp_path, "verify_repair_check_judge", prompt, "",
                            writes=nodes["verify_repair_check_judge"]["writes"])
    assert f"{said}\n----------\n{FEEDBACK_HEADING}\n\nThe totals are wrong.\n\n" in sent


def test_a_quote_that_becomes_text_reads_the_knobs_that_text_names():
    """The quoted prompt was tuned to name a knob its step reads; when the step is split
    away the step that quoted it reads that knob, so the slot is still filled."""
    import copy

    from refactory_dsh.nn import edits as nn_edits

    one = _then(_seed_with(["Bash"]), [_REVIEW])
    state = copy.deepcopy(one.state)
    state["knobs"]["plan__task"]["value"] += "\nSkill: {{skill}}"
    state["graph"]["nodes"]["plan"]["knobs"].append("skill")
    assert "skill" not in state["graph"]["nodes"]["review"]["knobs"]
    split = nn_edits.apply(_GOES["split"], state)
    review = split["graph"]["nodes"]["review"]
    assert "skill" in review["knobs"]
    assert "Skill: {{skill}}" in split["knobs"]["review__task"]["value"]


def test_a_step_that_quotes_a_knob_reads_it_and_does_not_own_it():
    """Tuning the quoted prompt changes the quoting step (it runs again); the knob stays
    its owner's to change; and a quote of a knob that is not there is refused."""
    from refactory_dsh.nn.graph import knob_values
    from refactory_dsh.optim import step_run

    one = _then(_seed_with(["Bash"]), [{**_REVIEW, "after": None, "before": "plan"}])
    assert isinstance(one, Candidate), one
    graph = Graph.from_state(one.state["graph"])
    values = knob_values(one.state)
    assert graph.nodes["review"].quoted_knobs(values) == ["plan__system_prompt", "plan__task"]
    assert graph.knob_consumers(values)["plan__task"] == ["plan", "review"]
    assert graph.knob_consumers(quotes=False)["plan__task"] == ["plan"]
    tuned = _then(one, [{"op": "set_knob", "name": "plan__task",
                         "value": values["plan__task"] + "\nBe brief."}])
    assert isinstance(tuned, Candidate), tuned
    body = graph.data_body("data")
    steps, _names = step_run.changed(one.state, tuned.state,
                                     Graph.from_state(tuned.state["graph"]), body)
    assert {"review", "plan"} <= steps and "inspect" not in steps
    # A step that quotes the quoting step reads what that one quotes.
    judged = _then(one, [{"op": "loop", "step": "review", "judge": "agent", "text": "Check.",
                          "tools": ["bash"]}])
    judge = Graph.from_state(judged.state["graph"]).nodes["review_check_judge"]
    assert {"review__task", "plan__task"} <= set(judge.quoted_knobs(knob_values(judged.state)))
    # Taken out with the plain edit, the step leaves the knob its reader still quotes,
    # which can still be set.
    from refactory_dsh.nn import edits as nn_edits

    left = nn_edits.apply({"op": "remove_node", "id": "plan"}, one.state)
    assert "plan__task" in left["knobs"] and "plan" not in left["graph"]["nodes"]
    assert nn_edits.apply({"op": "set_knob", "name": "plan__task", "value": "Plan."},
                          left)["knobs"]["plan__task"]["value"] == "Plan."
    # ... and no new step's text may be bound to it: it has a reader.
    with pytest.raises(nn_edits.EditError, match="binds knob 'plan__task', which node 'review' reads"):
        nn_edits.apply({"op": "add_node", "position": {"after": "inspect"}, "node": {
            "id": "again", "kind": "agent", "prompt_template": "Plan.", "knobs": ["plan__task"],
            "field_bindings": [["prompt_template", "plan__task"]], "writes": ["again.txt"]}}, left)
    # The quoted step is still rewired: its prompt knob is its own.
    rewired = _then(one, [{"op": "rewire", "step": "plan", "sees": ["task", "inspect", "prepare"],
                           "text": "Plan it from the notes."}])
    assert isinstance(rewired, Candidate), rewired
    assert "Plan it from the notes." in knob_values(rewired.state)["plan__task"]
    refused = _then(one, [{"op": "set_knob", "name": "review__task",
                           "value": values["review__task"].replace("plan__task", "plan__tusk")}])
    assert isinstance(refused, list) and any(
        r.startswith("V7 [review]: its prompt quotes the text of knob 'plan__tusk'")
        for r in refused), refused


def test_a_sealed_step_has_the_files_the_prompt_it_quotes_names():
    """A map's runs get the files the quoted step received; and a rewire that takes one
    away from a step that quotes is refused, saying which."""
    out = _then(_seed_with(["Bash"]), [{"op": "map", "after": "plan", "over": "plan.md",
                                         "text": "Check this line.", "tools": ["bash"], "max": 2}])
    nodes = _nodes(out)
    plan = nodes["plan"]
    for run in ("plan_map_1", "plan_map_2"):
        assert set(plan["reads"]) <= set(nodes[run]["reads"]), run
    bare = _nodes(_then(_seed_with(["Bash"]), [{
        "op": "map", "after": "plan", "over": "plan.md", "text": "Check this line.",
        "tools": ["bash"], "max": 2, "context": False}]))
    assert not set(plan["reads"]) & set(bare["plan_map_1"]["reads"])
    one = _then(_seed_with(["Bash"]), [_REVIEW])
    refused = _then(one, [{"op": "rewire", "step": "review", "sees": ["task", "plan"]}])
    assert isinstance(refused, list) and any(
        r.startswith("V15 [review]: its prompt quotes what 'plan' was asked to do, which names "
                     "file(s) 'inspect_notes.md' that 'plan' reads and this step does not; "
                     "rewire this step with a 'sees' that lists them with everything else")
        for r in refused), refused


def test_a_file_a_generated_line_names_in_a_quoted_prompt_is_handed_on_or_said_not_to_be():
    """An edit hands a step a new file and its prompt gets the line naming it. A sealed
    step that quotes that prompt did not ask for the line: when the file is written
    before it runs it gets the file too; when it runs before the file is written the
    edit is accepted as it is. The candidate's note says which, either way."""
    from refactory_dsh.nn.graph import knob_values

    tools = {"kind": "agent", "tools": ["bash"]}
    judged = _then(_seed_with(["Bash"]), [{"op": "loop", "step": "implement", "judge": "agent",
                                           "text": "Check it.", "tools": ["bash"]}])
    judge = _nodes(judged)["implement_check_judge"]
    assert "implement__task" in Graph.from_state(judged.state["graph"]).nodes[
        "implement_check_judge"].quoted_knobs(knob_values(judged.state))
    assert "notes.md" not in judge["reads"]
    after = _then(judged, [{"op": "insert", "after": "plan", "id": "n1", **tools,
                            "text": "Write your notes.", "writes": ["notes.md"]}])
    assert isinstance(after, Candidate), after
    assert "Read the file `notes.md`, written by the step `n1`." in \
        knob_values(after.state)["implement__task"]
    assert {"n1.txt", "notes.md"} <= set(_nodes(after)["implement_check_judge"]["reads"])
    assert ("implement_check_judge now gets the file `notes.md` too: it quotes what implement "
            "was asked to do, which names it") in after.notes, after.notes
    # A step put in before `verify` quotes `verify`; the file is written after it runs.
    early = _then(_seed_with(["Bash"]), [{"op": "insert", "before": "verify", "id": "n1",
                                          **tools, "text": "Look first."}])
    later = _then(early, [{"op": "insert", "after": "n1", "id": "n2", **tools,
                           "text": "Write your notes.", "writes": ["notes.md"]}])
    assert isinstance(later, Candidate), later
    assert "notes.md" in _nodes(later)["verify"]["reads"]
    assert "notes.md" not in _nodes(later)["n1"]["reads"]
    assert ("n1 quotes what verify was asked to do, which names the file `notes.md`; n1 does "
            "not get that file") in later.notes, later.notes


def test_a_sealed_step_an_operator_adds_has_the_files_of_a_quote_inside_its_quote():
    """A step without tools quotes ``plan`` and gets its files in a fact. A fallback for it
    with tools quotes that step, and so ``plan`` inside it: the operator wrote both
    quotes, and hands the new step the file ``plan``'s prompt names."""
    one = _then(_seed_with(["Bash"]), [{"op": "insert", "after": "plan", "id": "n1",
                                        "kind": "agent", "text": "Review the plan."}])
    assert not _nodes(one)["n1"]["reads"]
    two = _then(one, [{"op": "fallback", "step": "n1", "kind": "agent", "id": "n2",
                       "text": "A simpler way.", "tools": ["bash"]}])
    assert isinstance(two, Candidate), two
    assert "inspect_notes.md" in _nodes(two)["n2"]["reads"], _nodes(two)["n2"]["reads"]


def test_steps_on_different_backends_are_not_merged_and_a_merge_keeps_both_tool_lists():
    import copy

    def seed(**tools):
        state = copy.deepcopy(seed_candidate(_steps()).state)
        for name, named in tools.items():
            state["graph"]["nodes"][name]["tools"] = list(named)
        return Candidate.from_state(state)

    merge = {"op": "merge", "steps": ["implement", "verify"], "id": "both"}
    refused = _then(seed(implement=["Bash"], verify=["bash"]), [merge])
    assert refused == ["E-precondition: 'implement' and 'verify' run on different backends "
                       "(their tools: ['Bash'] and ['bash']), and one step runs on one; merge "
                       "steps that run alike"]
    for named in (None, ["bash"], ["Read"]):
        out = _then(seed(implement=["Bash"], verify=["Bash", "Read"]),
                    [{**merge, **({"tools": named} if named else {})}])
        assert _nodes(out)["both"]["tools"] == ["Bash", "Read"], named


def test_a_step_added_beside_a_fork_or_a_join_runs_as_the_agent_nearest_it():
    """No agent to be beside: the nearest one before it, else after it."""
    import copy

    state = copy.deepcopy(_seed_with(["Bash"]).state)
    state["graph"]["nodes"]["implement"]["timeout_s"] = 1111  # the agent after the join
    forked = _then(Candidate.from_state(state), [_FORK])
    plan = _nodes(forked)["plan"]
    for edit, new in (({"op": "insert", "after": "plan_join", "kind": "agent", "id": "more",
                        "text": "Look again.", "tools": ["bash"]}, "more"),
                      ({"op": "insert", "before": "plan_fork", "kind": "agent", "id": "more",
                        "text": "Look first.", "tools": ["bash"]}, "more")):
        node = _nodes(_then(forked, [edit]))[new]
        assert node["tools"] == ["Bash"]
        assert (node["role"], node["timeout_s"], node["retry"]) == (
            plan["role"], plan["timeout_s"], plan["retry"])
        assert [list(p) for p in node["field_bindings"] if p[0].startswith("route.")] == _LIMITS


@pytest.mark.parametrize("edit, why", [
    ({"op": "remove", "step": "solve_draft"}, "E-precondition: 'solve_draft' alone reads the frozen knob(s)"),
    ({"op": "split", "step": "solve_draft", "into": [
        {"kind": "agent", "text": "Start."}, {"kind": "agent", "text": "Finish."}]},
     "E-precondition: 'solve_draft' alone reads the frozen knob(s)"),
    ({"op": "split", "target": "solve_draft", "into": [
        {"id": "first", "kind": "agent", "prompt_template": "Start."},
        {"id": "second", "kind": "agent", "prompt_template": "Finish."}]},
     "'solve_draft' owns the frozen knob(s)"),
])
def test_a_quote_does_not_free_a_frozen_knob_of_its_step(edit, why):
    """A step that quotes a frozen prompt does not own it: the step whose it is still is
    not removed or split, which would drop the knob."""
    from refactory_packages.livemath.mode import SolverVerify

    mode = SolverVerify()
    one = _then(seed_candidate(mode), [{"op": "insert", "after": "solve_draft", "kind": "agent",
                                         "id": "review", "text": "Review the draft.",
                                         "takes_over": "solve_draft"}], mode)
    assert isinstance(one, Candidate), one
    from refactory_dsh.nn.graph import knob_values

    assert "solve_draft__system_prompt" in Graph.from_state(one.state["graph"]).nodes[
        "review"].quoted_knobs(knob_values(one.state))
    refused = _then(one, [edit], mode)
    assert isinstance(refused, list) and any(why in r for r in refused), refused


def test_a_new_step_that_uses_tools_is_told_every_file_it_writes():
    """A route's way that takes over a step writes that step's files in its place. Its
    own task may name one of them, and the quote of the step it stands in for is
    addressed to that step: its prompt has one line for the files it is expected to
    leave, ahead of the quote, which each delivery makes from the step's writes as they
    are then. A step that writes only its reply is told nothing more."""
    from refactory_dsh.nn.executor.context import WRITES_MARK, WRITES_RULE, with_writes

    said = WRITES_MARK
    routed = _nodes(_attempt([{
        "op": "route", "after": "verify", "judge": "agent", "text": "Good?",
        "to": {"proceed": "finalize", "repair": {
            "kind": "agent", "id": "verify_repair", "text": "Fix output.xlsx.",
            "takes_over": "verify", "tools": ["bash"]}}}], mode=_steps()))
    repair = routed["verify_repair"]
    assert repair["writes"] == ["verify_reply.txt", "verify_report.md", "output.xlsx"]
    assert repair["prompt_template"].startswith(
        f"Fix output.xlsx.\n\n{WRITES_MARK}\n\n## What `verify` was asked to do\n")
    assert repair["prompt_template"].count(said) == 1
    assert with_writes(repair["prompt_template"], repair["writes"]).startswith(
        "Fix output.xlsx.\n\n" + WRITES_RULE.format(files="`output.xlsx`, `verify_report.md`")
        + "\n\n## What `verify` was asked to do\n")
    # However a tuned prompt spaces or repeats the mark, the sentence is said once and no
    # mark is sent; a step that writes its reply alone is sent none, mid-line either.
    rule = WRITES_RULE.format(files="`a.md`")
    assert with_writes("Do it.\n\n{%  writes %}\n\nThen: {%writes%} stop.\n\n{% writes %}",
                       ["r.txt", "a.md"]) == f"Do it.\n\n{rule}\n\nThen:  stop."
    assert with_writes("Do it. {%  writes  %}\n\n{% writes %}\nEnd.", ["r.txt"]) == "Do it. \nEnd."
    # Left writing its reply alone, it is sent no such line; a quote of it has none.
    assert with_writes(repair["prompt_template"], repair["writes"][:1]).startswith(
        "Fix output.xlsx.\n\n## What `verify` was asked to do\n")
    from types import SimpleNamespace

    from refactory_dsh.nn.executor.context import render

    quoting = SimpleNamespace(knobs={"told": "Fix it.\n\n" + WRITES_MARK + "\n\nThen stop."}, facts={})
    assert render("Q:\n{{told | filled}}", quoting) == "Q:\nFix it.\n\nThen stop."
    # The judge writes its reply alone, as a step with no tools does.
    assert said not in routed["verify_route_judge"]["prompt_template"]
    plain = _nodes(_attempt([{"op": "insert", "after": "plan", "kind": "agent", "id": "review",
                              "text": "Review the plan."}], mode=_steps()))["review"]
    assert plain["writes"] == ["review.txt"] and said not in plain["prompt_template"]
    # The files its own edit names, the same.
    named = _nodes(_attempt([{"op": "insert", "after": "plan", "kind": "agent", "id": "review",
                              "text": "Review the plan.", "tools": ["bash"],
                              "writes": ["review.txt", "risks.md"]}], mode=_steps()))["review"]
    assert WRITES_RULE.format(files="`risks.md`") in with_writes(named["prompt_template"],
                                                                 named["writes"])


_FILE = {"kind": "agent", "text": "Write your notes.", "tools": ["bash"], "writes": ["notes.md"]}

#: Every place an edit hands a new agent step the files it writes (`STEP_FIELDS` and the
#: operators whose own fields take 'writes'): the edit, and the step it makes.
_NAMING = {
    "insert after": ({"op": "insert", "after": "plan", "id": "n1", **_FILE}, "n1"),
    "insert before": ({"op": "insert", "before": "implement", "id": "n1", **_FILE}, "n1"),
    "parallelize new": ({"op": "parallelize", "after": "plan", "new": [
        {"id": "n1", **_FILE}, {"id": "n2", **_FILE, "writes": ["more.md"]}]}, "n1"),
    "split piece": ({"op": "split", "step": "verify", "into": [
        {"id": "n1", **_FILE}, {"id": "n2", "kind": "agent", "text": "The rest."}]}, "n1"),
}


def test_the_table_names_every_place_an_edit_names_a_new_steps_files():
    """Read from the catalogue: an operator's own 'writes', and the step specs written
    inside one ('new', 'into', a route's 'to'), which are built the same way. `branch`
    needs a fork and a route's way a file every way writes, so the table stands for them
    through the one place that builds them all (`build._step_nodes`)."""
    from refactory_dsh.nn.core_ops import catalog

    assert "writes" in catalog.STEP_FIELDS
    takes = sorted(op for op, entry in catalog.OPERATORS.items() if "writes" in entry["fields"])
    assert takes == ["branch", "insert"], takes


@pytest.mark.parametrize("where", sorted(_NAMING))
def test_the_files_a_new_step_with_tools_names_are_its_own_and_its_reply_has_its_place(where):
    """Whatever operator makes it: the files the edit names are files the step writes,
    and its reply keeps a file of its own, ``<id>.txt``, first, as when it names none.
    The line that tells it its files names the declared ones, never the reply; the step
    after it reads both; and the candidate's note tells the two apart."""
    from refactory_dsh.nn.executor.context import WRITES_RULE, with_writes

    edit, step = _NAMING[where]
    out = _attempt([edit], mode=_steps())
    node = _nodes(out)[step]
    assert node["writes"] == [f"{step}.txt", "notes.md"], node["writes"]
    told = with_writes(node["prompt_template"], node["writes"])
    assert WRITES_RULE.format(files="`notes.md`") in told and f"{step}.txt" not in told
    readers = [name for name, other in _nodes(out).items()
               if {f"{step}.txt", "notes.md"} <= set(other.get("reads") or ())]
    assert readers, where
    assert any(f"later steps get from {step} its reply (`{step}.txt`) and the file(s) it "
               "declares (`notes.md`); any other file it leaves in its workspace is handed "
               "to the steps with tools that receive its reply" in note
               for note in out.notes), out.notes


def test_a_reply_file_is_not_named_twice_and_other_steps_keep_theirs():
    """The edit may name the reply's own file: it is first, once. Without tools a step
    has only its reply, so the file it names is its reply. A step that takes over
    another's outputs keeps that step's reply file, and what it names beside them."""
    def made(**fields):
        return _nodes(_attempt([{"op": "insert", "after": "plan", "id": "n1", "kind": "agent",
                                 "text": "Write your notes.", **fields}], mode=_steps()))["n1"]

    for named in (["n1.txt", "notes.md"], ["notes.md", "n1.txt"]):
        assert made(tools=["bash"], writes=named)["writes"] == ["n1.txt", "notes.md"]
    assert made(tools=["bash"])["writes"] == ["n1.txt"]
    assert made(writes=["notes.md"])["writes"] == ["notes.md"]
    over = _nodes(_attempt([{
        "op": "route", "after": "verify", "judge": "agent", "text": "Good?",
        "to": {"proceed": "finalize", "repair": {
            "kind": "agent", "id": "n1", "text": "Fix output.xlsx.", "takes_over": "verify",
            "tools": ["bash"]}}}], mode=_steps()))["n1"]
    assert over["writes"] == ["verify_reply.txt", "verify_report.md", "output.xlsx"]



def _told(node):
    """The files the step's task names as those it writes ('' when it names none)."""
    from refactory_dsh.nn.executor.context import WRITES_RULE, with_writes

    told = with_writes(node["prompt_template"], node["writes"])
    files = ", ".join(f"`{name}`" for name in sorted(node["writes"][1:]))
    return files if files and WRITES_RULE.format(files=files) in told else ""


_OVER = {
    "split into one": {"op": "split", "step": "plan", "into": [{"id": "n1", **_FILE}]},
    "split, last piece": {"op": "split", "step": "plan", "into": [
        {"id": "n2", "kind": "agent", "text": "First."}, {"id": "n1", **_FILE}]},
    "insert, whole": {"op": "insert", "after": "plan", "id": "n1", **_FILE, "takes_over": "plan"},
}


@pytest.mark.parametrize("where", sorted(_OVER))
def test_a_step_that_takes_over_outputs_keeps_the_files_its_edit_names(where):
    """Whatever operator hands it another step's outputs: it keeps them, that step's
    reply's place first, and the files its edit names are added -- declared, told to the
    step, and read by a step after it."""
    out = _attempt([_OVER[where]], mode=_steps())
    node = _nodes(out)["n1"]
    assert node["writes"] == ["plan_reply.txt", "plan.md", "notes.md"], node["writes"]
    assert _told(node) == "`notes.md`, `plan.md`", _told(node)
    assert [name for name, other in _nodes(out).items()
            if name != "n1" and "notes.md" in (other.get("reads") or ())], where


def test_a_named_file_that_cannot_be_wired_refuses_the_take_over_and_is_never_dropped():
    """Where no step can be told to read it, the edit is refused, naming the file: after
    the last model step, and on one way of a route (the other way leaves no such file)."""
    last = _attempt([{"op": "split", "step": "verify", "into": [
        {"id": "n2", "kind": "agent", "text": "First."}, {"id": "n1", **_FILE}]}], mode=_steps())
    assert not isinstance(last, Candidate) and "no step reads 'notes.md'" in str(last), last
    way = _attempt([{
        "op": "route", "after": "verify", "judge": "agent", "text": "Good?",
        "to": {"proceed": "finalize", "repair": {"id": "n1", **_FILE, "takes_over": "verify"}}}],
        mode=_steps())
    assert not isinstance(way, Candidate) and "writes 'notes.md', which the way(s) 'proceed'" \
        in str(way), way


def test_a_reply_file_named_under_a_take_over_is_the_reply_kept_where_that_steps_was():
    """The edit may name the new step's own ``<id>.txt`` when it takes over every output:
    its reply is kept in that step's reply file, so the name adds no file, as when it
    takes over single outputs with the reply among them."""
    def made(writes, takes):
        return _nodes(_attempt([{"op": "insert", "after": "plan", "id": "n1", "kind": "agent",
                                 "text": "Write your notes.", "tools": ["bash"],
                                 "writes": writes, "takes_over": takes}], mode=_steps()))["n1"]

    assert made(["n1.txt"], "plan")["writes"] == ["plan_reply.txt", "plan.md"]
    for named in (["n1.txt", "notes.md"], ["notes.md", "n1.txt"]):
        assert made(named, "plan")["writes"] == ["plan_reply.txt", "plan.md", "notes.md"]
        assert made(named, ["plan", "plan_reply.txt"])["writes"] == ["plan_reply.txt", "notes.md"]


def test_a_step_that_takes_over_single_outputs_is_told_the_files_it_must_write():
    """With or without files of its own: the taken file is among those its task names."""
    def made(**fields):
        return _nodes(_attempt([{"op": "insert", "after": "plan", "id": "n1", "kind": "agent",
                                 "text": "Write the plan again.", "tools": ["bash"],
                                 "takes_over": ["plan", "plan.md"], **fields}],
                               mode=_steps()))["n1"]

    bare = made()
    assert bare["writes"] == ["n1.txt", "plan.md"] and _told(bare) == "`plan.md`", bare
    named = made(writes=["notes.md"])
    assert named["writes"] == ["n1.txt", "notes.md", "plan.md"], named["writes"]
    assert _told(named) == "`notes.md`, `plan.md`"


_UNREAD = {
    "a route's way": ({"op": "route", "after": "implement", "judge": "agent", "text": "Good?",
                       "to": {"one": {"id": "n1", **_FILE}, "two": {"id": "n2", **_FILE}}},
                      "later steps get from n1 the file(s) it declares (`notes.md`); no step "
                      "reads its reply (`n1.txt`); any other file"),
    "single outputs": ({"op": "insert", "after": "plan", "id": "n1", "kind": "agent",
                        "text": "Write the plan again.", "tools": ["bash"],
                        "takes_over": ["plan", "plan.md"]},
                       "later steps get from n1 the file(s) it declares (`plan.md`); no step "
                       "reads its reply ({{n1}}, `n1.txt`); any other file"),
}


@pytest.mark.parametrize("where", sorted(_UNREAD))
def test_the_candidates_note_says_which_of_a_new_steps_outputs_no_step_reads(where):
    """The note names as got only what another step takes in; a reply none reads is said
    to be read by no step. And every name it says later steps get is one a step reads."""
    import re

    from refactory_dsh.nn.core_ops import catalog

    edit, said = _UNREAD[where]
    out = _attempt([edit], mode=_steps())
    assert any(said in note for note in out.notes), out.notes
    for node_id, node in _nodes(out).items():
        for note in out.notes:
            if f"later steps get from {node_id} " not in note:
                continue
            got = note.split(f"later steps get from {node_id} ")[1].split(";")[0]
            read = set().union(*catalog._outputs_read(out.state, node_id).values())
            for name in re.findall(r"`([^`]+)`", got):
                assert ("file", name) in read, (node_id, name, note)
            for name in re.findall(r"\{\{(\w+)\}\}", got):
                assert ("fact", name) in read, (node_id, name, note)


def test_the_operator_line_says_where_a_new_steps_reply_is_kept_under_a_take_over():
    from refactory_dsh.nn.core_ops import catalog

    assert "or where the reply of a step it takes over was kept" in catalog.WRITES_TOOLS
    assert "keeps a file of its own" not in catalog.OPERATORS["insert"]["line"]
    assert catalog.WRITES_TOOLS in catalog.OPERATORS["insert"]["line"]


def test_copies_of_a_step_that_is_told_its_files_are_each_told_their_own():
    """A fallback writes the files of the step it stands in for; run as two branches, each
    copy writes files of its own name. No copy's prompt names a file it does not write:
    the edit is accepted, and each delivery names that copy's files."""
    from refactory_dsh.nn.executor.context import WRITES_MARK, with_writes
    from refactory_dsh.optim import Optimizer, Proposal

    mode = _steps()
    optimizer = Optimizer()
    optimizer.sealed_tools = (True, "")

    def attempt(edit, parent):
        return optimizer.attempt(Proposal(edits=[edit]), parent, mode.invariants(), True, (),
                                 protected=mode.edit_protected(), record=False)

    one = attempt({"op": "fallback", "step": "plan", "kind": "agent", "text": "A simpler way.",
                   "tools": ["bash"]}, seed_candidate(mode))
    two = attempt({"op": "parallelize", "steps": ["plan_fallback"], "copies": 2}, one)
    assert isinstance(two, Candidate), two
    knobs = {name: entry["value"] for name, entry in two.state["knobs"].items()}
    copies = [node for name, node in _nodes(two).items()
              if name.startswith("plan_fallback") and node["kind"] == "agent"]
    # The two copies, and the step that puts their work together under the step's name.
    assert sorted(c["id"] for c in copies) == [
        "plan_fallback", "plan_fallback_copy1", "plan_fallback_copy2"]
    for copy in copies:
        text = str(Graph.from_state(two.state["graph"]).nodes[copy["id"]].bound("prompt_template", knobs))
        assert WRITES_MARK in text
        sent = with_writes(text, copy["writes"]).split("## What ")[0]
        assert all(f"`{name}`" in sent for name in copy["writes"][1:]), sent
        assert not any(f"`{name}`" in sent for other in copies if other is not copy
                       for name in other["writes"] if name not in copy["writes"])
