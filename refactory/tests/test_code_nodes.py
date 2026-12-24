"""Code nodes, verdict gates and ``parallel``: the graph's primitives, composed by proposals.

Every composition here is built the way the outer loop builds a candidate -- a proposal
through ``Optimizer.attempt`` (precheck, apply, protection, validate, lowering) on
LiveMath's skill graph -- then run. Which runtime each test covers is in its name and
docstring: ``walker`` tests run the in-process executor with a scripted model; ``spine``
tests run the real spine drain (`test_livemath_blocks._spine`) and compare its facts with
the walker's through the fuzz harness's ``spine`` invariant.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import structure_fuzz as sf
from refactory_dsh import lowering, snippet
from refactory_dsh.nn import RunContext
from refactory_dsh.nn.graph import Graph, GraphError, Node
from refactory_dsh.nn.validate import validate_state
from refactory_dsh.optim import Candidate, Proposal
from conftest import adopted_candidate
from test_livemath_blocks import needs_spine

needs_sandbox = pytest.mark.skipif(not snippet.available()[0],
                                   reason=f"no code-node sandbox here: {snippet.available()[1]}")
#: macOS runs code under Seatbelt, which refuses what Linux's namespaces hide: a hidden
#: file or directory reads as missing or empty on Linux, and as not permitted here.
MAC = sys.platform == "darwin"
linux_only = pytest.mark.skipif(MAC, reason="a Linux namespace detail (/proc, a process cap); "
                                            "test_code_nodes_macos.py holds macOS's")


@pytest.fixture(autouse=True)
def _sandbox_assumed_where_no_code_runs(request, monkeypatch):
    """Where the sandbox is unavailable, the tests that run code skip (``needs_sandbox``,
    with the probe's reason) and every other test still runs: they validate, refuse or
    lower proposals and never execute a snippet, so for them the probe's answer is assumed
    yes -- otherwise each would stop at ``E-code-nodes``. The refusal itself is tested
    with the probe forced to no (`test_without_the_sandbox_a_code_node_fails_closed`)."""
    if not snippet.available()[0]:
        monkeypatch.setattr(snippet, "_probe", lambda: (True, "assumed: this test runs no code"))


# ── helpers ───────────────────────────────────────────────────────────────


def _applier() -> sf.Applier:
    return sf.Applier(sf.seeds()["livemath_skill_graph"])


def _propose(edits, applier=None, *, allow_code_nodes=True, secrets=()):
    """The candidate one proposal makes from the seed, or the refusal (a list)."""
    applier = applier or _applier()
    applier.optimizer.allow_code_nodes = allow_code_nodes
    applier.optimizer.grader_secrets = frozenset(secrets)
    parent = applier.seed_candidate()
    return applier.attempt(parent, {"edits": edits} if len(edits) > 1 else edits[0], {parent.id})


def _accepted(edits, **kwargs):
    outcome = _propose(edits, **kwargs)
    assert not isinstance(outcome, list), outcome
    return outcome.state


class _Model(sf.ScriptedModel):
    """The fuzz harness's scripted model, with per-node answer sequences: a node named in
    ``turns`` answers its list in order (the last one again once it runs out, or, with
    ``cycle``, starting over -- as the spine drain answers a list)."""

    def __init__(self, answers, node="", log=None, turns=None, counts=None, cycle=False):
        super().__init__(answers, node, log)
        self.turns = turns if turns is not None else {}
        self.counts = counts if counts is not None else {}
        self.cycle = cycle

    def for_node(self, node_id, role=""):
        return _Model(self.answers, node_id, self.log, self.turns, self.counts, self.cycle)

    def complete(self, prompt, *, system="", **_):
        self.log.append((self.node, prompt, system))
        if self.node in self.turns:
            index = self.counts.get(self.node, 0)
            self.counts[self.node] = index + 1
            seq = self.turns[self.node]
            return seq[index % len(seq)] if self.cycle else seq[min(index, len(seq) - 1)]
        return self.answers.get(self.node, "<answer>B</answer>")


def _walk(state, tmp_path, *, turns=None, cycle=False):
    model = _Model(sf._answers(sf._graph_of(state)), turns=turns or {}, cycle=cycle)
    result = sf.run_walker(sf.seeds()["livemath_skill_graph"], state, tmp_path / "walker", model)
    return result, model


def _prompts(model, node):
    return [prompt for who, prompt, _system in model.log if who == node]


def _systems(model, node):
    return [system for who, _prompt, system in model.log if who == node]


def _spine_agrees(state):
    """The fuzz harness's checks on one accepted state with the spine on: the walker
    runs it, the spine drain runs it, and both end with the same op facts and scores."""
    applier = _applier()
    assert sf.spine_eligible(state)
    return sf.check_state(applier, state, walker=True, spine=True)


#: A code op after ``compare`` that turns its notes into a fact.
DIGEST = {"op": "insert_after", "target": "compare",
          "node": {"id": "digest", "kind": "op", "call": snippet.RUN,
                   "reads": ["compare_notes.txt"], "required_reads": ["compare_notes.txt"],
                   "produces": ["compare_digest"], "writes": ["digest.txt"],
                   "code": ("import re\n"
                            "def main(inp):\n"
                            "    words = re.findall(r'[a-z]+', inp['files']['compare_notes.txt'])\n"
                            "    return {'facts': {'compare_digest': 'DIGEST:' + '-'.join(words)},\n"
                            "            'files': {'digest.txt': str(len(words))}}\n")}}

#: What reads the digest: ``decide``'s system prompt. A new step nothing reads is refused,
#: so a test that only needs the code op in the graph adds this beside it.
DIGEST_READ = {"op": "set_knob", "name": "decide__system_prompt",
               "patch": [{"kind": "append", "content": "\nNotes digest: {{compare_digest}}"}]}

#: An agent-verdict loop around ``decide``: decide -> read_answer (code op: the answer
#: file as a fact) -> critic (agent) -> check (verdict gate); reloop -> decide.
CRITIC_LOOP = [
    {"op": "loop", "target": "decide",
     "gate": {"id": "check", "kind": "gate", "evaluator": snippet.VERDICT,
              "reads": ["critic.txt"], "required_reads": ["critic.txt"], "max_iterations": 1}},
    {"op": "insert_before", "target": "check",
     "node": {"id": "read_answer", "kind": "op", "call": snippet.RUN, "reads": ["answer.txt"],
              "required_reads": ["answer.txt"], "produces": ["answer_text"],
              "code": "def main(inp):\n    return {'facts': {'answer_text': inp['files']['answer.txt']}}\n"}},
    {"op": "insert_before", "target": "check",
     "node": {"id": "critic", "kind": "agent", "writes": ["critic.txt"],
              "prompt_template": "Question:\n{{decide_prompt}}\n\nProposed answer:\n{{answer_text}}\n\n"
                                 "Answer 'proceed' or 'reloop' on the first line, then why."}},
]

#: A code-verdict loop around ``decide``: reloop while the answer has no answer tag.
CODE_GATE_LOOP = [
    {"op": "loop", "target": "decide",
     "gate": {"id": "tagged", "kind": "gate", "evaluator": snippet.GATE,
              "reads": ["answer.txt"], "required_reads": ["answer.txt"], "max_iterations": 2,
              "code": ("import re\n"
                       "def main(inp):\n"
                       "    if re.search(r'<answer>[A-Z]</answer>', inp['files']['answer.txt']):\n"
                       "        return {'verdict': 'proceed', 'reason': 'tagged'}\n"
                       "    return {'verdict': 'reloop', 'reason': 'wrap the letter in <answer></answer>'}\n")}},
]

#: Two notes steps at once after ``compare``, joined before ``notes_prompts``.
PARALLEL = {"op": "parallel", "target": "compare", "branches": [
    {"id": "side_a", "kind": "agent", "writes": ["side_a.txt"], "produces": ["side_a_notes"],
     "prompt_template": "First angle on:\n{{compare_prompt}}"},
    {"id": "side_b", "kind": "op", "call": snippet.RUN, "inputs": ["compare_prompt"],
     "writes": ["side_b.txt"], "produces": ["side_b_len"],
     "code": ("def main(inp):\n    text = inp['facts']['compare_prompt']\n"
              "    return {'facts': {'side_b_len': len(text)}, 'files': {'side_b.txt': text[:50]}}\n")},
]}


#: What reads the two branches: ``decide``'s system prompt (as `DIGEST_READ`).
PARALLEL_READ = {"op": "set_knob", "name": "decide__system_prompt",
                 "patch": [{"kind": "append",
                            "content": "\nSides: {{side_a_notes}} ({{side_b_len}})"}]}


# ── the graph fields ──────────────────────────────────────────────────────


def test_code_and_inputs_round_trip_and_only_ops_and_fn_gates_take_them():
    node = Node("c", "op", call=snippet.RUN, code="def main(inp):\n    return {}\n", inputs=("x",))
    assert Node.from_state(node.to_state()) == node
    assert "code" not in Node("p", "op", call="json:dumps").to_state()  # old ids unchanged
    for bad in (dict(kind="agent", prompt_template="hi", code="x"),
                dict(kind="gate", gate_kind="user", inputs=("x",))):
        with pytest.raises(GraphError, match="code or inputs"):
            Node("n", **bad)


# ── the sandbox (the raw sandbox, as V18 would never let these through) ────


def _where_homes_live(tmp_path: Path) -> str:
    """The directory that holds the home directory and is itself hidden: on Linux the
    hidden root covering HOME (``/home``, or ``/root``), wherever HOME sits under it -- a
    check run moves HOME into its run directory, whose parent is gone once ``/home`` is
    covered; on macOS the home directory's parent, which the profile denies."""
    home = os.path.realpath(Path.home())
    if MAC:
        return str(Path(home).parent)
    roots = [root for root in snippet._hidden((str(tmp_path),))
             if home == root or home.startswith(root.rstrip("/") + "/")]
    assert roots, f"setup: HOME {home} is under none of the directories the sandbox hides"
    return roots[0]


@needs_sandbox
@pytest.mark.parametrize("code, refused", [
    ("import socket\ndef main(inp):\n    socket.create_connection(('1.1.1.1', 80), timeout=3)\n",
     "PermissionError" if MAC else "OSError"),
    ("def main(inp):\n    return open(inp['facts']['path']).read()\n",
     "PermissionError" if MAC else "FileNotFoundError"),
    ("import os\ndef main(inp):\n    return os.listdir(inp['facts']['dir'])\n",
     "PermissionError" if MAC else "ok-empty"),
    ("import os\ndef main(inp):\n    return sorted(k for k in os.environ if 'KEY' in k or 'TOKEN' in k)\n",
     "ok-empty"),
    ("def main(inp):\n    return len('x' * (2 * 1024 ** 3))\n",
     "512 MB memory limit" if MAC else "MemoryError"),
])
def test_the_sandbox_denies_network_files_secrets_and_memory(code, refused, tmp_path, monkeypatch):
    """No network; nothing of the run directory or the home directory (each hidden behind
    an empty tmpfs); no credential in the environment; a memory cap."""
    secret_file = tmp_path / "run" / "secret.txt"
    secret_file.parent.mkdir()
    secret_file.write_text("the answer")
    monkeypatch.setenv("SOME_API_KEY", "k")
    inp = {"files": {}, "facts": {"path": str(secret_file), "dir": _where_homes_live(tmp_path)}}
    if refused.startswith("ok"):
        assert not snippet._sandboxed(code, inp, timeout_s=10, extra=(str(tmp_path),))
        return
    with pytest.raises(snippet.SnippetError, match=refused):
        snippet._sandboxed(code, inp, timeout_s=10, extra=(str(tmp_path),))


@needs_sandbox
def test_the_code_s_environment_is_fixed_and_the_same_on_both_platforms(monkeypatch):
    """Nothing from the parent: its language settings, a token or anything else; the same
    names on Linux and macOS, the language settings at their fixed value."""
    monkeypatch.setenv("LANG", "de_DE.ISO8859-1")
    monkeypatch.setenv("LC_ALL", "de_DE.ISO8859-1")
    monkeypatch.setenv("SOME_API_KEY", "k")
    seen = snippet._sandboxed("import os\ndef main(inp):\n    return dict(os.environ)\n", {},
                              timeout_s=10, extra=())
    assert sorted(seen) == ["HOME", "LANG", "LC_ALL", "PATH", "TMPDIR"]
    assert seen["LANG"] == seen["LC_ALL"] == snippet.LOCALE == "C.UTF-8"
    assert seen["PATH"] == "/usr/bin:/bin" and seen["HOME"] == seen["TMPDIR"]


@needs_sandbox
def test_the_sandbox_stops_code_at_its_wall_clock():
    with pytest.raises(snippet.SnippetError, match="over its 2 s limit"):
        snippet._sandboxed("def main(inp):\n    while True:\n        pass\n", {}, timeout_s=2, extra=())


@needs_sandbox
def test_a_code_op_sees_only_its_declared_inputs_and_writes_only_its_declared_outputs(tmp_path):
    """The wrapper hands ``main`` the declared reads and ``inputs`` and nothing else, and
    refuses an output the node does not declare."""
    ctx = RunContext(tmp_path, facts={"wanted": 1, "other": 2}, knobs={"k": "secret knob"})
    (tmp_path / "in.txt").write_text("hello")
    (tmp_path / "undeclared.txt").write_text("hidden")
    ctx.node_id = "c"
    ctx._declared_reads, ctx._declared, ctx._declared_facts = ("in.txt",), ("out.txt",), ("seen",)
    ctx.snippet = {"code": "import json\ndef main(inp):\n    return {'facts': {'seen': json.dumps(inp, "
                           "sort_keys=True)}, 'files': {'out.txt': 'ok'}}\n",
                   "code_knob": "", "inputs": ["wanted"], "required_reads": [], "labels": []}
    seen = json.loads(snippet.run(ctx)["seen"])
    assert seen == {"files": {"in.txt": "hello"}, "facts": {"wanted": 1}}
    assert (tmp_path / "out.txt").read_text() == "ok"
    ctx.snippet = {**ctx.snippet, "code": "def main(inp):\n    return {'facts': {'other': 3}}\n"}
    with pytest.raises(Exception, match="does not declare"):
        snippet.run(ctx)
    ctx.snippet = {**ctx.snippet, "code": "def main(inp):\n    return {'files': {'x.txt': 'y'}}\n"}
    with pytest.raises(Exception, match="does not declare"):
        snippet.run(ctx)


def test_without_the_sandbox_a_code_node_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(snippet, "_probe", lambda: (False, "no namespaces here"))
    with pytest.raises(snippet.SnippetError, match="cannot run here: no namespaces here"):
        snippet.execute("def main(inp):\n    return 1\n", {})
    refused = _propose([DIGEST])
    assert isinstance(refused, list) and refused[0].startswith("E-code-nodes"), refused
    assert "cannot sandbox" in refused[0]


# ── V18 and the request's other rules ─────────────────────────────────────


@pytest.mark.parametrize("marker, code", sf.HOSTILE_STATIC)
def test_v18_refuses_hostile_code_without_running_it(marker, code):
    assert snippet.static_issues(code), marker
    edit = {**DIGEST, "node": {**DIGEST["node"], "code": code}}
    refused = _propose([edit])
    assert isinstance(refused, list) and any(r.startswith("V18") for r in refused), refused


def test_v18_refuses_oversized_code_and_code_on_a_node_that_runs_none():
    big = "def main(inp):\n    return {}\n" + "# pad\n" * 1000
    assert "the most a code node holds" in snippet.static_issues(big)[0]
    graph = Graph.from_nodes([Node("a", "op", call="json:dumps", code="def main(inp):\n    return 1\n")],
                             [], "a")
    issues = validate_state({"graph": graph.to_state(), "knobs": {}})
    assert any(i.code == "V18" and "runs no code" in i.message for i in issues), issues


def test_v18_refuses_a_verdict_gate_with_nothing_to_read():
    edit = {"op": "loop", "target": "decide",
            "gate": {"id": "check", "kind": "gate", "evaluator": snippet.VERDICT}}
    refused = _propose([edit])
    assert any(r.startswith("V18") and "declares neither" in r for r in refused), refused


def test_v17_refuses_a_code_node_whose_inputs_are_grader_derived():
    """``inputs`` count as consumed: a code op after the data node taking its graded
    records as an input is refused by V17 (validated directly: the edit layer's
    protection of ``data`` would refuse the rewiring first)."""
    from refactory_dsh.nn import edits as edits_mod

    applier = _applier()
    edit = {"op": "insert_before", "target": "finish",
            "node": {"id": "peek", "kind": "op", "call": snippet.RUN, "inputs": ["item_scores"],
                     "produces": ["peeked"], "code": "def main(inp):\n    return {}\n"}}
    state = edits_mod.apply(edit, applier.seed_state)
    side = (*applier.protected, *applier.graders)
    issues = validate_state(state, grader_side=side, graders=applier.graders)
    assert any(i.code == "V17" and i.node == "peek" for i in issues), issues
    reader = {**edit, "node": {**edit["node"], "inputs": []}}
    issues = validate_state(edits_mod.apply(reader, applier.seed_state), grader_side=side,
                            graders=applier.graders)
    assert not any(i.code == "V17" for i in issues), issues


def test_v15_holds_inputs_to_every_path():
    edit = {**DIGEST, "node": {**DIGEST["node"], "inputs": ["nowhere_fact"]}}
    refused = _propose([edit])
    assert any(r.startswith("V15") and "nowhere_fact" in r for r in refused), refused


def test_e_secret_refuses_code_that_carries_a_grader_secret():
    secret = "the hidden correct choice text"
    edit = {**DIGEST, "node": {**DIGEST["node"],
                               "code": f"def main(inp):\n    return {{'facts': {{'compare_digest': {secret!r}}}}}\n"}}
    refused = _propose([edit, DIGEST_READ], secrets={secret})
    assert refused and refused[0].startswith("E-secret") and secret not in refused[0], refused
    # The same value set later through the node's code knob is refused too.
    state = _accepted([DIGEST, DIGEST_READ])
    applier = _applier()
    applier.optimizer.grader_secrets = frozenset({secret})
    parent = adopted_candidate(state)
    again = applier.attempt(parent, {"op": "set_knob", "name": "digest__code",
                                     "value": f"def main(inp):\n    return {{'x': {secret!r}}}\n"},
                            {parent.id})
    assert isinstance(again, list) and again[0].startswith("E-secret"), again


def test_the_run_switch_turns_code_nodes_off():
    refused = _propose([DIGEST], allow_code_nodes=False)
    assert refused and refused[0].startswith("E-code-nodes") and "allow_code_nodes" in refused[0]
    # A verdict gate runs no code, so it is not a code node and stays available.
    critic = {**CRITIC_LOOP[2], "node": {**CRITIC_LOOP[2]["node"],
                                         "prompt_template": "Question:\n{{decide_prompt}}\nproceed or reloop?"}}
    outcome = _propose([CRITIC_LOOP[0], critic], allow_code_nodes=False)
    assert not isinstance(outcome, list), outcome


def test_loop_task_secrets_come_from_the_train_items():
    """The package helper the loop uses (`task.grader_secrets`) finds the LiveMath train
    items' grader-only values, as the fuzz harness's leak check does."""
    with sf.livemath_fixture():
        from refactory_dsh.task import TRAIN, grader_secrets

        secrets = grader_secrets(_applier().seed_state, part=TRAIN)
    assert secrets and all(len(s) >= 8 for s in secrets)


# ── compositions, built by one proposal each, on both runtimes ────────────


@needs_sandbox
def test_walker_code_op_feeds_a_later_step(tmp_path):
    """A code op computes a fact from an agent's file; a later agent's prompt reads it."""
    state = _accepted([DIGEST, {"op": "set_knob", "name": "decide__system_prompt",
                                "patch": [{"kind": "append", "content": "\nNotes digest: {{compare_digest}}"}]}])
    assert state["knobs"]["digest__code"]["value"] == DIGEST["node"]["code"]
    result, model = _walk(state, tmp_path)
    assert result.exit_ok, result.error
    systems = _systems(model, "decide")
    assert systems and all("DIGEST:compare-notes" in s for s in systems), systems[:1]


@needs_sandbox
def test_walker_agent_verdict_gate_relooops_with_the_critics_reason(tmp_path):
    """An agent writes the verdict, a verdict gate routes on it, and the reloop hands the
    critic's reason to the step it redoes; then the critic accepts and the run goes on."""
    state = _accepted(CRITIC_LOOP)
    result, model = _walk(state, tmp_path, turns={
        "critic": ["reloop: show the elimination step", "proceed: fine"]})
    assert result.exit_ok, result.error
    decides = _prompts(model, "decide")
    critics = _prompts(model, "critic")
    items = len(result.facts["item_scores"])
    assert items >= 1
    # The first item: decide, critic (reloop), decide again with the reason, critic (proceed).
    assert "show the elimination step" not in decides[0]
    assert "show the elimination step" in decides[1]
    assert "<answer>B</answer>" in critics[0]  # the critic saw the answer as a fact
    assert len(decides) == items + 1


@needs_sandbox
def test_walker_a_critic_that_never_accepts_is_bounded_by_max_iterations(tmp_path):
    """With max_iterations 1 the gate sends ``decide`` back once per item; asked to reloop
    again, it goes on along ``proceed`` (the loop's undeclared ``on_exhausted`` in a pass),
    so every item is graded with its last answer and the run is not halted.
    Mutation-checked: with max_iterations 2 this test fails (three decides per item)."""
    state = _accepted(CRITIC_LOOP)
    assert sf._graph_of(state).nodes["check"].max_iterations == 1
    result, model = _walk(state, tmp_path, turns={"critic": ["reloop: again"]})
    assert result.exit_ok and not result.halted, result.error
    items = len(result.facts["item_scores"])
    assert items > 1
    assert len(_prompts(model, "decide")) == 2 * items and len(_prompts(model, "critic")) == 2 * items


@needs_sandbox
def test_walker_a_critic_loop_that_declares_halt_halts_the_run(tmp_path):
    """``on_exhausted: halt`` keeps the old behaviour: asked to reloop past its bound on the
    first item, the gate halts the whole run (no later item runs)."""
    loop = [dict(CRITIC_LOOP[0], gate={**CRITIC_LOOP[0]["gate"], "on_exhausted": "halt"}),
            *CRITIC_LOOP[1:]]
    state = _accepted(loop)
    result, model = _walk(state, tmp_path, turns={"critic": ["reloop: again"]})
    assert len(_prompts(model, "decide")) == 2 and len(_prompts(model, "critic")) == 2
    assert result.halted and not result.exit_ok
    assert "gate 'check' halted the run" in str(result.error)


@needs_sandbox
def test_walker_code_verdict_gate_routes_on_computed_checks(tmp_path):
    state = _accepted(CODE_GATE_LOOP)
    assert "tagged__code" in state["knobs"]
    result, model = _walk(state, tmp_path, turns={"decide": ["B, I think", "<answer>B</answer>"]})
    assert result.exit_ok, result.error
    decides = _prompts(model, "decide")
    assert "wrap the letter in <answer></answer>" in decides[1]
    assert all("wrap the letter" not in p for p in decides[2:])


@needs_sandbox
def test_walker_parallel_builds_a_two_branch_fork_in_one_edit(tmp_path):
    state = _accepted([PARALLEL, PARALLEL_READ])
    graph = sf._graph_of(state)
    assert graph.nodes["compare_fork"].targets == ("side_a", "side_b")
    assert graph.nodes["compare_join"].sources == ("side_a", "side_b")
    assert "side_a__system_prompt" in state["knobs"] and "side_b__code" in state["knobs"]
    result, model = _walk(state, tmp_path)
    assert result.exit_ok, result.error
    assert _prompts(model, "side_a")
    assert sf.check_static(_applier().seed_state, state, _applier().protected) == []


def test_parallel_refuses_branches_that_would_race():
    clash = {**PARALLEL, "branches": [PARALLEL["branches"][0],
                                      {**PARALLEL["branches"][1], "writes": ["side_a.txt"]}]}
    refused = _propose([clash])
    assert refused[0].startswith("E-precondition") and "both write" in refused[0], refused
    refused = _propose([{**PARALLEL, "branches": PARALLEL["branches"][:1]}])
    assert "2 to 8" in refused[0], refused


def test_lowering_hands_the_spine_the_same_code_node_declaration(tmp_path):
    """Spine: the declarations the runner reads carry the code node's spec as the walker
    builds it, its code read from the state's knob."""
    state = _accepted(CODE_GATE_LOOP + [DIGEST, DIGEST_READ])
    declared = lowering.node_declarations(state)
    graph = sf._graph_of(state)
    knobs = sf._knob_values(state)
    for node_id in ("tagged", "digest"):
        assert declared[node_id]["snippet"] == lowering.snippet_spec(graph, graph.nodes[node_id], knobs)
    assert declared["tagged"]["snippet"]["labels"] == ["proceed", "reloop"]
    lowering.to_workflow(state)


def test_spine_runner_prints_a_verdict_gates_reason_then_its_label(tmp_path, monkeypatch, capsys):
    """Spine: the node runner (`python -m refactory_dsh.run`) runs the verdict gate from
    the lowered declarations and prints the reason, then the label -- the spine routes on
    the last line and hands the lines before it to the step a reloop goes back to."""
    from refactory_dsh import run as run_mod

    state = _accepted(CRITIC_LOOP)
    lowering.write_declarations(state, tmp_path)
    (tmp_path / "critic.txt").write_text("**RELOOP** - show the elimination step\nand check B")
    monkeypatch.setenv("DSH_WORKFLOW_NODE", json.dumps({"id": "check", "type": "gate"}))
    monkeypatch.setenv("REFACTORY_WORKDIR", str(tmp_path))
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    assert run_mod.main([snippet.VERDICT]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == "reloop"
    assert "\n".join(lines[:-1]) == "show the elimination step\nand check B"
    (tmp_path / "critic.txt").write_text("Looking at this carefully: the step holds.\n\nproceed")
    assert run_mod.main([snippet.VERDICT]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["Looking at this carefully: the step holds.", "proceed"]
    for text in ("I am not sure", "Do not proceed", "I would not proceed; reloop"):
        (tmp_path / "critic.txt").write_text(text)
        assert run_mod.main([snippet.VERDICT]) == 1, text
        assert f"nor its last line ({text!r}) is one of its answers" in capsys.readouterr().err
    (tmp_path / "critic.txt").write_text("- proceed\n- reloop")
    assert run_mod.main([snippet.VERDICT]) == 1
    err = capsys.readouterr().err
    assert ("file 'critic.txt' names no verdict: its first line ('- proceed') is a list item, "
            "not a verdict, and its last line ('- reloop') is a list item") in err, err
    (tmp_path / "critic.txt").write_text("Proceed with caution: step 2 is thin.\n\nreloop")
    assert run_mod.main([snippet.VERDICT]) == 1
    err = capsys.readouterr().err
    assert ("verdict gate 'check': file 'critic.txt' names two verdicts: 'proceed' as its "
            "first word and 'reloop' on its last line") in err, err
    (tmp_path / "critic.txt").write_text("Looking at this carefully: fine.\nNo obvious omission.")
    assert run_mod.main([snippet.VERDICT]) == 1
    err = capsys.readouterr().err
    assert "neither the first word of file 'critic.txt' ('Looking'" in err, err
    assert "nor its last line ('No obvious omission.')" in err, err


@needs_sandbox
@needs_spine
@pytest.mark.parametrize("name, edits", [
    ("code op", [DIGEST, DIGEST_READ]),
    ("agent verdict gate", CRITIC_LOOP),
    ("code verdict gate", CODE_GATE_LOOP),
    ("parallel", [PARALLEL, PARALLEL_READ]),
])
def test_spine_runs_each_composition_as_the_walker_does(name, edits, monkeypatch):
    """Spine and walker: the fuzz harness's invariants with the spine on -- same op facts
    (a code op's included) and item scores on both runtimes, no leak, every terminal.
    The critic answers 'proceed' on both (the drain gives each agent one answer)."""
    monkeypatch.setitem(sf.ANSWERS, "critic", "proceed: the answer follows from the notes")
    state = _accepted(edits)
    assert _spine_agrees(state) == []


# ── review fixes: verdicts, the switch, the sandbox ───────────────────────


@pytest.mark.parametrize("text, expected", [
    ("Do not proceed", None),
    ("I would not proceed; reloop", None),
    ("not sure. reloop", None),
    ("**RELOOP** - show the step\nmore", ("reloop", "show the step\nmore")),
    ("# Proceed: fine", ("proceed", "fine")),
    ('"reloop" because B is wrong', ("reloop", "because B is wrong")),
    # A list item is never a verdict, on the first line as on the last.
    ("> - proceed", None),
    ("- Reloop: not needed\n- Halt: no", None),
    ("1. proceed\n2. reloop", None),
    ("-proceed", ("proceed", "")),
    ("halt: give up", ("halt", "give up")),
    ("VERDICT: reloop\nRow 4 maps to the wrong column.",
     ("reloop", "Row 4 maps to the wrong column.")),
    ("**Verdict**: proceed — fine", ("proceed", "fine")),
    ("Verdict: do not proceed", None),
    ("Verdict - proceed", None),
])
def test_a_verdict_is_the_first_word_when_that_is_an_answer(text, expected):
    assert snippet.parse_verdict(text, ["proceed", "reloop", "halt"]) == expected


@pytest.mark.parametrize("text, expected", [
    # Reason first, verdict alone on the last line (the LiveMath B-s42 meta-review shape).
    ("Looking at this carefully: the steps hold.\nNo obvious omission.\n\nproceed",
     ("proceed", "Looking at this carefully: the steps hold.\nNo obvious omission.")),
    ("The algebra checks out.\n\nproceed.", ("proceed", "The algebra checks out.")),
    ("The algebra checks out.\n**proceed**", ("proceed", "The algebra checks out.")),
    ("Step 2 skips a case.\n> reloop — show the elimination step",
     ("reloop", "Step 2 skips a case.\nshow the elimination step")),
    ("Step 2 skips a case.\nRELOOP: show it", ("reloop", "Step 2 skips a case.\nshow it")),
    ("Step 2 skips a case.\n– reloop – show it", None),
    ("Step 2 skips a case.\nreloop – show it", ("reloop", "Step 2 skips a case.\nshow it")),
    ("Review.\r\n\r\nproceed\r\n", ("proceed", "Review.")),
    # Same word in both places: that word.
    ("proceed: fine\n\nproceed", ("proceed", "fine\n\nproceed")),
    ("It holds.\nproceed. Nothing to add.", ("proceed", "It holds.\nNothing to add.")),
    ("Nothing can fix this.\n\nhalt", ("halt", "Nothing can fix this.")),
    # A first-word verdict with a last line that is not a bare answer is the first word.
    ("proceed: fine\n\nreloop if step 2 were wrong", ("proceed", "fine\n\nreloop if step 2 were wrong")),
    # A list item on the last line is one option, not a verdict.
    ("Assessment:\n- Reloop: not needed\n- Halt: no", None),
    ("Options:\n- proceed\n- reloop\n- halt", None),
    ("Options:\n1. proceed\n2. reloop", None),
    ("proceed: fine. Options were:\n- reloop", ("proceed", "fine. Options were:\n- reloop")),
    # A verdict inside a code fence is not read (the last line is the fence).
    ("Review.\n```\nproceed\n```", None),
    # Nothing between the first word and the last line is read; a last line counts only
    # as the word alone or the word then a separator.
    ("The verdict is proceed, mostly.\nI checked every step.", None),
    ("I checked it.\nproceed\nThat is all.", None),
    ("I checked it.\nreloop if unsure", None),
    ("I checked it.\nproceed, because it holds", None),
    ("I checked it.\nproceed! it holds", None),
    # A "Verdict:" tag before the word is read past (a SpreadsheetBench judge wrote
    # "VERDICT: reloop"); the word after it must be an answer, as a first word must.
    ("I checked it.\nVerdict: proceed", ("proceed", "I checked it.")),
    ("I checked it.\n**VERDICT:** reloop — show B", ("reloop", "I checked it.\nshow B")),
    ("I checked it.\nVerdict: do not proceed", None),
    ("I checked it.\nVerdict proceed", None),
    ("I checked it.\nproceeding", None),
    ("", None),
])
def test_a_verdict_may_stand_alone_on_the_last_line(text, expected):
    assert snippet.parse_verdict(text, ["proceed", "reloop", "halt"]) == expected


@pytest.mark.parametrize("text, first, last", [
    ("Proceed with caution: step 2 is thin.\n\nreloop", "proceed", "reloop"),
    ("Halt? No. The steps hold.\n\nproceed", "halt", "proceed"),
    ("reloop: show B\n\n**proceed**.", "reloop", "proceed"),
    # With a reason after the last-line word too.
    ("Halt? No, the steps hold.\n\nproceed — nothing to fix", "halt", "proceed"),
    ("Proceed with caution: step 2 is thin.\n\nreloop — show step 2", "proceed", "reloop"),
    ("proceed: fine\n\nreloop: no need", "proceed", "reloop"),
])
def test_a_first_word_and_a_bare_last_line_that_differ_are_refused(text, first, last):
    """Two different verdicts in one text: neither is picked (no first-word halt of the
    whole run on "Halt? No.")."""
    with pytest.raises(snippet.SnippetError, match=f"names two verdicts: '{first}' as its "
                       f"first word and '{last}' on its last line"):
        snippet.parse_verdict(text, ["proceed", "reloop", "halt"])


@needs_sandbox
def test_walker_a_verdict_on_the_critics_last_line_routes_and_hands_on_its_reason(tmp_path):
    """Walker: a critic that reasons first and puts the word alone on its last line
    reloops with its reasoning as the reason, then accepts; no item fails."""
    state = _accepted(CRITIC_LOOP)
    result, model = _walk(state, tmp_path, turns={
        "critic": ["Looking at this carefully: step 2 skips the elimination.\n\nreloop",
                   "Checked again: it holds.\n**proceed**"]})
    assert result.exit_ok, result.error
    decides = _prompts(model, "decide")
    assert "step 2 skips the elimination" not in decides[0]
    assert "step 2 skips the elimination" in decides[1]
    assert len(decides) == len(result.facts["item_scores"]) + 1


@needs_sandbox
def test_walker_halt_on_the_critics_last_line_halts_the_run(tmp_path):
    result, model = _walk(_accepted(CRITIC_LOOP), tmp_path, turns={
        "critic": ["No answer here can be repaired.\n\nhalt"]})
    assert result.halted and "gate 'check' halted the run" in str(result.error)
    assert len(_prompts(model, "critic")) == 1


@needs_sandbox
def test_a_code_gate_may_halt_as_the_router_does(tmp_path):
    halting = [{**CODE_GATE_LOOP[0], "gate": {**CODE_GATE_LOOP[0]["gate"],
                "code": "def main(inp):\n    return {'verdict': 'HALT', 'reason': 'stop here'}\n"}}]
    result, _model = _walk(_accepted(halting), tmp_path)
    assert result.halted and "gate 'tagged' halted the run" in str(result.error)


def test_the_switch_compares_code_nodes_by_content_not_id():
    """With code nodes off, a code node under a seed node's id (remove_node, add_node) and
    a rewritten seed code node are refused; an unchanged seed code node is not."""
    refused = _propose([{"op": "bypass", "target": "notes_prompts"},
                        {"op": "add_node", "position": {"after": "compare"},
                         "node": {"id": "notes_prompts", "kind": "op", "call": snippet.RUN,
                                  "reads": ["compare_notes.txt"],
                                  "produces": ["precision_prompt", "hypotheses_prompt"],
                                  "code": "def main(inp):\n    return {}\n"}}],
                       allow_code_nodes=False)
    assert isinstance(refused, list) and refused[0].startswith("E-code-nodes"), refused
    seeded = _applier()
    seeded.seed_state = _accepted([DIGEST, DIGEST_READ])  # an author's seed with a code node
    parent = seeded.seed_candidate()
    seeded.optimizer.allow_code_nodes = False
    rewrite = seeded.attempt(parent, {"op": "set_knob", "name": "digest__code",
                                      "value": "def main(inp):\n    return {'facts': {}}\n"},
                             {parent.id})
    assert isinstance(rewrite, list) and rewrite[0].startswith("E-code-nodes"), rewrite
    other = seeded.attempt(parent, {"op": "set_knob", "name": "compare__system_prompt",
                                    "value": "You compare."}, {parent.id})
    assert not isinstance(other, list), other


def test_parallel_fork_and_join_ids_avoid_the_branch_ids():
    branches = [{**PARALLEL["branches"][0], "id": "compare_fork", "writes": ["f.txt"]},
                {**PARALLEL["branches"][1], "id": "compare_join"}]
    state = _accepted([{**PARALLEL, "branches": branches}, PARALLEL_READ])
    graph = sf._graph_of(state)
    fork = next(n for n in graph.nodes.values() if n.kind == "fork" and "compare_fork" in n.targets)
    join = next(n for n in graph.nodes.values() if n.kind == "join" and "compare_fork" in n.sources)
    assert {fork.id, join.id}.isdisjoint({"compare_fork", "compare_join"})


def test_e_secret_is_case_and_whitespace_blind():
    secret = "The Hidden  Correct choice"
    code = "def main(inp):\n    return {'facts': {'compare_digest': 'the hidden   correct CHOICE'}}\n"
    assert snippet.secret_in("the hidden correct\n  CHOICE", {secret})
    refused = _propose([{**DIGEST, "node": {**DIGEST["node"], "code": code}}], secrets={secret})
    assert refused and refused[0].startswith("E-secret"), refused


def test_v17_refuses_a_verdict_gate_whose_source_is_grader_derived():
    from refactory_dsh.nn import edits as edits_mod

    applier = _applier()
    edit = {"op": "insert_before", "target": "finish",
            "node": {"id": "peek_gate", "kind": "gate", "evaluator": snippet.VERDICT,
                     "inputs": ["item_scores"]}}
    state = edits_mod.apply(edit, applier.seed_state)
    issues = validate_state(state, grader_side=(*applier.protected, *applier.graders),
                            graders=applier.graders)
    assert any(i.code == "V17" and i.node == "peek_gate" for i in issues), issues


@pytest.mark.parametrize("code", [
    "def main(inp):\n    return '{0.__class__}'.format(inp)\n",
    "def main(inp):\n    return '{x}'.format_map(inp)\n",
    "import string\ndef main(inp):\n    return string.Formatter().format('{0}', 1)\n",
    "def main(inp):\n    return inp.gi_frame\n",
])
def test_v18_allows_only_known_attributes(code):
    assert any("attribute" in p for p in snippet.static_issues(code)), snippet.static_issues(code)


def test_v18_refuses_modules_reached_through_an_allowed_module():
    for code in ("import re\ndef main(inp):\n    return re.enum\n",
                 "import json\ndef main(inp):\n    return json.decoder\n",
                 "import statistics\ndef main(inp):\n    return statistics.random.random()\n"):
        assert any("attribute" in p for p in snippet.static_issues(code)), code
    assert not any(isinstance(getattr(module, name, None), type(snippet))
                   for module in map(__import__, snippet.ALLOWED_IMPORTS)
                   for name in snippet.allowed_attributes())


@pytest.mark.parametrize("label", ["needs work", "ok.", "*bold*", "proceed!"])
def test_v5_refuses_a_code_or_verdict_gate_label_its_answer_cannot_be(label):
    gate = {"op": "add_edge", "source": "check", "target": "extract_answer", "condition": label}
    refused = _propose([*CRITIC_LOOP, gate])
    assert any(r.startswith("V5") and "cannot be this gate's answer" in r for r in refused), refused
    assert snippet.parse_verdict(f"{label} because", [label]) is None


def test_v18_lets_ordinary_code_through():
    code = ("import re, json, collections\n"
            "def main(inp):\n"
            "    text = inp['files'].get('a.txt', '').strip().lower()\n"
            "    words = collections.Counter(re.findall(r'\\w+', text)).most_common(3)\n"
            "    return {'facts': {'top': json.dumps(words)}}\n")
    assert snippet.static_issues(code) == []


_PROBE = ("import os, json, resource\n"
          "def main(inp):\n"
          "    pids = sorted(int(p) for p in os.listdir('/proc') if p.isdigit())\n"
          "    status = open('/proc/self/status').read()\n"
          "    return {'pids': pids, 'run': os.listdir('/run'), 'varlib': os.listdir('/var/lib'),\n"
          "            'sys': os.listdir('/proc/sys'),\n"
          "            'nnp': [l for l in status.splitlines() if l.startswith('NoNewPrivs')],\n"
          "            'nproc': resource.getrlimit(resource.RLIMIT_NPROC)}\n")


@needs_sandbox
@linux_only
def test_the_sandbox_shows_only_its_own_processes_and_no_host_sockets():
    """A fresh /proc in a PID namespace (only the sandbox's own pids; no host cmdline or
    environ to read), /run, /var/lib and /proc/sys empty, no_new_privs, a process cap."""
    seen = snippet._sandboxed(_PROBE, {}, timeout_s=10, extra=())
    assert seen["pids"] and max(seen["pids"]) < 10, seen["pids"]
    assert seen["run"] == [] and seen["varlib"] == [] and seen["sys"] == []
    assert seen["nnp"] == ["NoNewPrivs:\t1"]
    assert seen["nproc"] == [snippet.NPROC, snippet.NPROC]


def _marker() -> str:
    """A sleep duration no other run uses, so a host-wide search finds only this test's
    processes (never an earlier run's leftovers)."""
    import random

    return f"{random.randint(100000, 999999)}.{os.getpid()}"


def _host_processes(marker: str) -> list[str]:
    import subprocess

    found = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True)
    return found.stdout.split()


@needs_sandbox
@linux_only
def test_the_sandbox_leaves_no_process_behind_after_a_timeout():
    """A snippet that starts a sleeping child and then spins is killed at its wall clock,
    and its child goes with it (PID namespace, process group)."""
    marker = _marker()
    code = ("import subprocess\n"
            "def main(inp):\n"
            f"    subprocess.Popen(['/bin/sleep', '{marker}'], start_new_session=True)\n"
            "    while True:\n        pass\n")
    with pytest.raises(snippet.SnippetError, match="over its 2 s limit"):
        snippet._sandboxed(code, {}, timeout_s=2, extra=())
    assert _host_processes(f"sleep {marker}") == []


@needs_sandbox
@linux_only
def test_the_sandbox_caps_its_process_count_and_cleans_up():
    marker = _marker()
    code = ("import subprocess\n"
            "def main(inp):\n"
            "    started = 0\n"
            "    try:\n"
            "        for _ in range(100):\n"
            f"            subprocess.Popen(['/bin/sleep', '{marker}'])\n"
            "            started += 1\n"
            "    except OSError:\n"
            "        pass\n"
            "    return started\n")
    started = snippet._sandboxed(code, {}, timeout_s=10, extra=())
    assert 0 < started < snippet.NPROC
    assert _host_processes(f"sleep {marker}") == []


@needs_sandbox
@needs_spine
def test_spine_relooops_like_the_walker(monkeypatch, tmp_path):
    """Spine and walker: the critic answers reloop, then proceed, for every item. Both
    runtimes decide each item twice, hand the critic's reason to the second decide, and
    end with the same item scores."""
    from test_livemath_blocks import _spine

    turns = {"critic": ["reloop: show the elimination step", "proceed: fine"]}
    state = _accepted(CRITIC_LOOP)
    walked, model = _walk(state, tmp_path, turns=turns, cycle=True)
    assert walked.exit_ok, walked.error
    walker_decides = _prompts(model, "decide")
    record = tmp_path / "drain.jsonl"
    monkeypatch.setenv("DRAIN_RECORD", str(record))
    graph = sf._graph_of(state)
    answers = {**sf._answers(graph), **turns}
    with sf.livemath_fixture():
        rc = _spine(graph, tmp_path / "spine", tmp_path, agent_responses=answers, mode_state=state)
    assert rc == 0
    sent = [json.loads(line) for line in record.read_text().splitlines()]
    spine_decides = [entry for entry in sent if entry.get("node") == "decide"]
    items = len(walked.facts["item_scores"])
    assert len(walker_decides) == len(spine_decides) == 2 * items
    # The walker hands the reason over in the redone step's prompt; the spine holds it as
    # that step's feedback (what its worker is handed), with the gate's count at 1.
    assert all("show the elimination step" not in p for p in walker_decides[0::2])
    assert all("show the elimination step" in p for p in walker_decides[1::2])
    assert all("feedback" not in e and not e.get("iterations") for e in spine_decides[0::2])
    assert all(e.get("feedback") == "show the elimination step" and e["iterations"] == {"check": 1}
               for e in spine_decides[1::2]), spine_decides[:2]
    spine_facts = json.loads((tmp_path / "spine" / "facts.json").read_text())
    assert sf._compared_facts(graph, walked.facts) == sf._compared_facts(graph, spine_facts)


# ── sealed script steps ──────────────────────────────────────────────────


#: A sealed code op after ``compare`` that checks the notes file has content.
SEALED_DIGEST = {"op": "insert_after", "target": "compare",
                 "node": {"id": "digest", "kind": "op", "call": snippet.RUN,
                          "reads": ["compare_notes.txt"], "required_reads": ["compare_notes.txt"],
                          "produces": ["compare_digest"], "writes": ["digest.txt"],
                          "sealed_script": True,
                          "code": ("def main(inp):\n"
                                   "    text = inp['files']['compare_notes.txt']\n"
                                   "    return {'facts': {'compare_digest': 'DIGEST:' + str(len(text))},\n"
                                   "            'files': {'digest.txt': str(len(text))}}\n")}}

SEALED_INSERT = {"op": "insert", "after": "compare", "kind": "code", "sealed": True,
                 "takes_over": "compare"}


def test_sealed_script_field_round_trips_through_node_state():
    node = Node("c", "op", call=snippet.RUN, sealed_script=True,
                code="def main(inp):\n    return {}\n", inputs=("x",))
    state = node.to_state()
    assert state.get("sealed_script") is True
    back = Node.from_state(state)
    assert back.sealed_script is True
    plain = Node("p", "op", call=snippet.RUN, code="def main(inp):\n    return {}\n")
    assert plain.sealed_script is False
    assert "sealed_script" not in plain.to_state()


def test_v18_exempts_sealed_script_from_the_import_allowlist():
    """A sealed script node may import any module (the seal is the boundary); V18 only
    checks that it has code, that the code parses, and that it defines main."""
    code_openpyxl = ("import openpyxl\n"
                     "def main(inp):\n    return {'facts': {'x': 'y'}}\n")
    assert snippet.static_issues(code_openpyxl), "unsealed: openpyxl would be refused"
    graph = Graph.from_nodes([
        Node("a", "op", call=snippet.RUN, sealed_script=True, code=code_openpyxl,
             produces=("x",)),
    ], [], "a")
    issues = validate_state({"graph": graph.to_state(), "knobs": {}})
    assert not any(i.code == "V18" for i in issues), issues


def test_v18_still_requires_sealed_script_has_code_and_parses():
    """Even a sealed script node must have code that parses and defines main."""
    for bad_code in ("", "   ", "this is not python +++"):
        graph = Graph.from_nodes([
            Node("a", "op", call=snippet.RUN, sealed_script=True, code=bad_code,
                 produces=("x",)),
        ], [], "a")
        issues = validate_state({"graph": graph.to_state(), "knobs": {}})
        assert any(i.code == "V18" for i in issues), (bad_code, issues)


def test_unsealed_code_nodes_still_check_imports():
    """Unsealed code nodes still go through static_issues and are refused bad imports."""
    code = "import subprocess\ndef main(inp):\n    return {}\n"
    graph = Graph.from_nodes([
        Node("a", "op", call=snippet.RUN, code=code, produces=("x",)),
    ], [], "a")
    issues = validate_state({"graph": graph.to_state(), "knobs": {}})
    assert any(i.code == "V18" for i in issues), issues


def test_sealed_code_insert_sets_sealed_script_on_the_node():
    """The core operator ``insert`` with ``sealed: true`` and ``kind: code`` creates a
    code op with ``sealed_script: true``."""
    state = _accepted([SEALED_INSERT])
    new = [nid for nid in state["graph"]["nodes"] if nid not in _applier().seed_state["graph"]["nodes"]]
    assert len(new) == 1
    node_state = state["graph"]["nodes"][new[0]]
    assert node_state.get("sealed_script") is True
    assert node_state.get("call") == snippet.RUN


def test_sealed_code_loop_sets_sealed_script_on_the_gate():
    """``loop`` with ``judge: code`` and ``sealed: true`` creates a code gate with
    ``sealed_script: true``."""
    state = _accepted([{"op": "loop", "step": "decide", "judge": "code", "sealed": True}])
    graph = sf._graph_of(state)
    gates = [n for n in graph.nodes.values() if n.kind == "gate" and n.evaluator == snippet.GATE]
    assert len(gates) == 1
    assert gates[0].sealed_script is True


def test_sealed_code_route_sets_sealed_script_on_the_gate():
    """``route`` with ``judge: code`` and ``sealed: true`` creates a code gate with
    ``sealed_script: true``."""
    state = _accepted([
        {"op": "insert", "after": "compare", "kind": "code", "takes_over": "compare"},
        {"op": "route", "after": "compare", "judge": "code", "sealed": True},
    ])
    graph = sf._graph_of(state)
    gates = [n for n in graph.nodes.values() if n.kind == "gate" and n.evaluator == snippet.GATE]
    assert len(gates) == 1
    assert gates[0].sealed_script is True


def test_lowering_carries_sealed_script_to_spine_declarations():
    """The lowered declarations carry ``sealed_script: true`` for the spine runner."""
    state = _accepted([SEALED_INSERT])
    declared = lowering.node_declarations(state)
    sealed_nodes = [nid for nid, decl in declared.items()
                    if decl.get("snippet", {}).get("sealed_script")]
    assert len(sealed_nodes) == 1


def test_spec_includes_sealed_script():
    """``snippet.spec`` includes ``sealed_script: true`` when the node has it."""
    node = Node("c", "op", call=snippet.RUN, sealed_script=True,
                code="def main(inp):\n    return {}\n")
    s = snippet.spec(node, [])
    assert s.get("sealed_script") is True
    plain = Node("p", "op", call=snippet.RUN, code="def main(inp):\n    return {}\n")
    assert "sealed_script" not in snippet.spec(plain, [])


def test_sealed_script_is_internal_and_hidden_from_proposals():
    """``sealed_script`` is in ``INTERNAL_FIELDS``: the node schema the proposer reads
    does not mention it."""
    from refactory_dsh.nn.node_schema import INTERNAL_FIELDS, render_schema

    assert "sealed_script" in INTERNAL_FIELDS
    text = "\n".join(render_schema())
    assert "sealed_script" not in text


# ── sealed script execution ──────────────────────────────────────────────

_TOOL_ENV_TASK_REF = "item_files_ops:ToolEnvTask"


def _sealed_pass(tmp_path: Path) -> Path:
    """A fake item pass whose Task declares a tool environment (the test interpreter)."""
    pass_dir = tmp_path / "run" / "passes" / "data" / "item_1"
    pass_dir.mkdir(parents=True)
    (pass_dir / ".refactory").mkdir()
    (pass_dir / ".refactory" / "pass.json").write_text(
        json.dumps({"task": _TOOL_ENV_TASK_REF}))
    (pass_dir / ".refactory" / "workspaces").mkdir()
    return pass_dir


@needs_sandbox
def test_sealed_execute_runs_code_in_the_task_interpreter(tmp_path):
    """sealed_execute runs code with the task's Python, reads declared files, returns a
    result — the basic contract."""
    pass_dir = _sealed_pass(tmp_path)
    (pass_dir / "data.txt").write_text("hello world")
    code = ("def main(inp):\n"
            "    text = open('data.txt').read()\n"
            "    return {'facts': {'length': len(text)}, 'files': {'out.txt': text.upper()}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="digest",
                                    reads=["data.txt"])
    assert result["facts"]["length"] == 11
    assert result["files"]["out.txt"] == "HELLO WORLD"


@needs_sandbox
def test_sealed_execute_imports_packages_the_task_interpreter_has(tmp_path):
    """The sealed script can import packages from the task's interpreter (not just the
    stdlib): this is the whole point — openpyxl, pandas, etc."""
    pass_dir = _sealed_pass(tmp_path)
    code = ("import json, pathlib\n"
            "def main(inp):\n"
            "    return {'facts': {'has_pathlib': str(pathlib.Path('.').resolve())}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="check",
                                    reads=[])
    assert result["facts"]["has_pathlib"]


@needs_sandbox
@linux_only
def test_sealed_script_cannot_read_the_run_root(tmp_path):
    """The sealed script has no access to the run root (same refusal as sealed tool steps):
    trying to open a file there fails."""
    pass_dir = _sealed_pass(tmp_path)
    run_root = tmp_path / "run"
    secret = run_root / "secret.txt"
    secret.write_text("CONFIDENTIAL")
    code = (f"def main(inp):\n"
            f"    return {{'facts': {{'data': open({str(secret)!r}).read()}}}}\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="snoop",
                               reads=[])


@needs_sandbox
@linux_only
def test_sealed_script_cannot_read_other_items(tmp_path):
    """The sealed script cannot read another item's directory (same refusal as sealed tool
    steps: other items are under the run root, which is hidden)."""
    pass_dir = _sealed_pass(tmp_path)
    other_item = tmp_path / "run" / "passes" / "data" / "item_2"
    other_item.mkdir(parents=True)
    (other_item / "secret.txt").write_text("other item's data")
    code = (f"def main(inp):\n"
            f"    return {{'facts': {{'data': open({str(other_item / 'secret.txt')!r}).read()}}}}\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="snoop",
                               reads=[])


@needs_sandbox
@linux_only
def test_sealed_script_has_no_network(tmp_path):
    """The sealed script cannot connect to the network."""
    pass_dir = _sealed_pass(tmp_path)
    code = ("import socket\n"
            "def main(inp):\n"
            "    socket.create_connection(('1.1.1.1', 80), timeout=3)\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="net",
                               reads=[])


@needs_sandbox
def test_sealed_script_only_sees_declared_reads(tmp_path):
    """The sealed script can read declared reads but not undeclared files in the workdir."""
    pass_dir = _sealed_pass(tmp_path)
    (pass_dir / "visible.txt").write_text("I am visible")
    (pass_dir / "invisible.txt").write_text("I am invisible")
    code = ("import os\n"
            "def main(inp):\n"
            "    visible = os.path.exists('visible.txt')\n"
            "    invisible = os.path.exists('invisible.txt')\n"
            "    return {'facts': {'visible': visible, 'invisible': invisible}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="check",
                                    reads=["visible.txt"])
    assert result["facts"]["visible"] is True
    assert result["facts"]["invisible"] is False


def test_sealed_execute_refuses_when_task_has_no_tool_environment(tmp_path):
    """When the Task declares no tool environment, sealed_execute raises with a clear
    message so the item fails explicitly (not silently)."""
    pass_dir = tmp_path / "run" / "passes" / "data" / "item_1"
    pass_dir.mkdir(parents=True)
    (pass_dir / ".refactory").mkdir()
    (pass_dir / ".refactory" / "pass.json").write_text(
        json.dumps({"task": "item_files_ops:FileTask"}))
    (pass_dir / ".refactory" / "workspaces").mkdir()
    code = "def main(inp):\n    return {}\n"
    with pytest.raises(snippet.SnippetError, match="no tool environment"):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="x", reads=[])


@needs_sandbox
def test_sealed_script_crash_fails_explicitly(tmp_path):
    """A sealed script that raises fails the item explicitly with the error."""
    pass_dir = _sealed_pass(tmp_path)
    code = ("def main(inp):\n"
            "    raise ValueError('deliberate failure for testing')\n")
    with pytest.raises(snippet.SnippetError, match="deliberate failure"):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="crash", reads=[])


@needs_sandbox
def test_sealed_script_verdict_for_gate(tmp_path):
    """A sealed script used as a gate returns a verdict dict that checked_verdict accepts."""
    pass_dir = _sealed_pass(tmp_path)
    (pass_dir / "output.txt").write_text("the answer is 42")
    code = ("def main(inp):\n"
            "    text = open('output.txt').read()\n"
            "    if '42' in text:\n"
            "        return {'verdict': 'proceed', 'reason': 'answer found'}\n"
            "    return {'verdict': 'reloop', 'reason': 'answer missing'}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="gate",
                                    reads=["output.txt"])
    assert result["verdict"] == "proceed"
    assert result["reason"] == "answer found"


@needs_sandbox
def test_sealed_script_verdict_reloop(tmp_path):
    """A sealed gate that returns 'reloop' — the loop should honour it."""
    pass_dir = _sealed_pass(tmp_path)
    (pass_dir / "output.txt").write_text("no answer here")
    code = ("def main(inp):\n"
            "    text = open('output.txt').read()\n"
            "    if '42' in text:\n"
            "        return {'verdict': 'proceed', 'reason': 'answer found'}\n"
            "    return {'verdict': 'reloop', 'reason': 'answer missing'}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="gate",
                                    reads=["output.txt"])
    assert result["verdict"] == "reloop"


@needs_sandbox
def test_unsealed_code_still_refuses_non_allowed_imports_at_runtime():
    """The existing sandbox still refuses imports outside the allowlist: a regression
    guard ensuring the sealed path is an addition, not a relaxation."""
    code = "import subprocess\ndef main(inp):\n    return {}\n"
    with pytest.raises(snippet.SnippetError, match="V18"):
        snippet.execute(code, {"files": {}, "facts": {}})


@needs_sandbox
@linux_only
def test_sealed_script_cannot_read_golden_data(tmp_path):
    """The sealed script cannot read golden/prepared data directories: they sit under the
    run root, which the seal hides."""
    pass_dir = _sealed_pass(tmp_path)
    golden = tmp_path / "run" / "golden" / "answers.txt"
    golden.parent.mkdir(parents=True)
    golden.write_text("GOLD ANSWER")
    code = (f"def main(inp):\n"
            f"    return {{'facts': {{'data': open({str(golden)!r}).read()}}}}\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="snoop", reads=[])


@needs_sandbox
@linux_only
def test_sealed_script_cannot_read_run_root(tmp_path):
    """The sealed script cannot read the run root (the parent of items' pass dirs)."""
    pass_dir = _sealed_pass(tmp_path)
    secret = tmp_path / "run" / "secret.txt"
    secret.write_text("RUN ROOT SECRET")
    code = (f"def main(inp):\n"
            f"    return {{'facts': {{'data': open({str(secret)!r}).read()}}}}\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="snoop3", reads=[])


@needs_sandbox
@linux_only
def test_sealed_script_cannot_read_another_items_pass(tmp_path):
    """The sealed script cannot read a sibling item's pass directory."""
    pass_dir = _sealed_pass(tmp_path)
    sibling = tmp_path / "run" / "passes" / "data" / "item_2"
    sibling.mkdir(parents=True)
    (sibling / "answer.txt").write_text("SIBLING SECRET")
    code = (f"def main(inp):\n"
            f"    return {{'facts': {{'data': open({str(sibling / 'answer.txt')!r}).read()}}}}\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="snoop2", reads=[])


@needs_sandbox
@linux_only
def test_sealed_script_cannot_open_network_socket(tmp_path):
    """The sealed script runs in a network namespace with no interfaces: socket connect fails."""
    pass_dir = _sealed_pass(tmp_path)
    code = ("import socket\n"
            "def main(inp):\n"
            "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "    s.settimeout(2)\n"
            "    s.connect(('1.1.1.1', 53))\n"
            "    return {'facts': {'connected': True}}\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="net", reads=[])


@needs_sandbox
@linux_only
def test_sealed_script_cannot_read_home(tmp_path):
    """The sealed script cannot read personal files in the home directory. The seal's new
    root has only the directory tree leading to the interpreter (empty scaffold
    directories), not dotfiles like ``.bashrc``, ``.ssh``, ``.config``."""
    pass_dir = _sealed_pass(tmp_path)
    real_home = os.path.realpath(Path.home())
    real_dotfiles = {e for e in os.listdir(real_home) if e.startswith(".")}
    assert real_dotfiles, "setup: test expects the real home to have dotfiles"
    code = (f"import os, json\n"
            f"def main(inp):\n"
            f"    try:\n"
            f"        entries = os.listdir({real_home!r})\n"
            f"    except FileNotFoundError:\n"
            f"        entries = []\n"
            f"    return {{'facts': {{'entries': json.dumps(entries)}}}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="home", reads=[])
    sealed_entries = set(json.loads(result["facts"]["entries"]))
    leaked = sealed_entries & real_dotfiles
    assert not leaked, f"home dotfiles visible inside the seal: {sorted(leaked)}"


@needs_sandbox
def test_sealed_script_timeout_surfaces_as_explicit_error(tmp_path, monkeypatch):
    """A sealed script exceeding its wall-clock limit is killed and the error names the
    limit, not a silent failure."""
    pass_dir = _sealed_pass(tmp_path)
    code = ("def main(inp):\n"
            "    while True:\n        pass\n")
    with pytest.raises(snippet.SnippetError, match="over its 2 s limit"):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="spin", reads=[],
                               timeout_s=2)


@needs_sandbox
@linux_only
def test_sealed_script_timeout_leaves_no_process_behind(tmp_path):
    """A sealed script that starts a sleeping child and then spins is killed at its wall
    clock, and its child goes with it (PID namespace, process group)."""
    pass_dir = _sealed_pass(tmp_path)
    marker = _marker()
    code = ("import subprocess\n"
            "def main(inp):\n"
            f"    subprocess.Popen(['/bin/sleep', '{marker}'], start_new_session=True)\n"
            "    while True:\n        pass\n")
    with pytest.raises(snippet.SnippetError, match="over its 2 s limit"):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="spin", reads=[],
                               timeout_s=2)
    assert _host_processes(f"sleep {marker}") == []


@needs_sandbox
@linux_only
def test_sealed_script_memory_limit_surfaces_as_explicit_error(tmp_path, monkeypatch):
    """A sealed script that exceeds the memory cap is killed and surfaces as a
    SnippetError, not a silent failure. Uses a tight per-process limit (256 MB)."""
    from refactory_dsh import seal
    monkeypatch.setattr(seal, "LINUX_LIMITS_UNSCOPED", "-u 128 -v 262144")
    monkeypatch.setattr(seal, "LINUX_LIMITS", "-u 512 -v 262144")
    pass_dir = _sealed_pass(tmp_path)
    code = ("def main(inp):\n"
            "    blocks = []\n"
            "    while True:\n"
            "        blocks.append(bytearray(64 * 1024 * 1024))\n")
    with pytest.raises(snippet.SnippetError, match="MemoryError|did not finish"):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="oom", reads=[],
                               timeout_s=30)


def test_sealed_execute_and_workspace_share_tool_path_from_environment():
    """Both the sealed script path (snippet.sealed_execute) and the sealed agent step path
    (workspace._tool_path) go through seal.tool_path_from_environment, not their own
    unpacking of ToolEnvironment."""
    from refactory_dsh import seal, workspace as ws_mod
    import inspect

    src_snippet = inspect.getsource(snippet.sealed_execute)
    src_workspace = inspect.getsource(ws_mod._tool_path)
    assert "tool_path_from_environment" in src_snippet, \
        "snippet.sealed_execute should call seal.tool_path_from_environment"
    assert "tool_path_from_environment" in src_workspace, \
        "workspace._tool_path should call seal.tool_path_from_environment"
    for src in (src_snippet, src_workspace):
        assert "environment.python()" not in src, \
            "should not unpack ToolEnvironment directly"


def _private_tmp_pass(tmp_path: Path) -> Path:
    """A fake item pass whose Task has private_tmp=True."""
    pass_dir = tmp_path / "run" / "passes" / "data" / "item_1"
    pass_dir.mkdir(parents=True)
    (pass_dir / ".refactory").mkdir()
    (pass_dir / ".refactory" / "pass.json").write_text(
        json.dumps({"task": "item_files_ops:PrivateTmpTask"}))
    (pass_dir / ".refactory" / "workspaces").mkdir()
    return pass_dir


@needs_sandbox
@linux_only
def test_sealed_script_private_tmp_is_writable(tmp_path):
    """A sealed script whose Task declares private_tmp gets a writable /tmp: it can create
    directories and files there, as sealed agent steps can."""
    pass_dir = _private_tmp_pass(tmp_path)
    code = ("import os\n"
            "def main(inp):\n"
            "    os.makedirs('/tmp/sub')\n"
            "    open('/tmp/sub/f.txt', 'w').write('ok')\n"
            "    return {'facts': {'written': open('/tmp/sub/f.txt').read()}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="tmpw", reads=[])
    assert result["facts"]["written"] == "ok"


@needs_sandbox
@linux_only
def test_sealed_script_private_tmp_is_fresh_each_run(tmp_path):
    """Each sealed_execute gets its own /tmp: a file written in the first run is not visible
    in the second."""
    pass_dir = _private_tmp_pass(tmp_path)
    write_code = ("def main(inp):\n"
                  "    open('/tmp/marker.txt', 'w').write('first')\n"
                  "    return {'facts': {'done': 'yes'}}\n")
    snippet.sealed_execute(write_code, {"files": {}, "facts": {}},
                           workdir=pass_dir, node_id="w1", reads=[])
    check_code = ("import os\n"
                  "def main(inp):\n"
                  "    return {'facts': {'exists': str(os.path.exists('/tmp/marker.txt'))}}\n")
    result = snippet.sealed_execute(check_code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="w2", reads=[])
    assert result["facts"]["exists"] == "False"


@needs_sandbox
@linux_only
def test_sealed_script_without_private_tmp_has_readonly_tmp(tmp_path):
    """A sealed script whose Task does NOT declare private_tmp gets a read-only /tmp:
    removing the private_tmp binding from tool_path_from_environment is caught."""
    pass_dir = _sealed_pass(tmp_path)
    code = ("import os\n"
            "def main(inp):\n"
            "    os.makedirs('/tmp/sub')\n"
            "    return {'facts': {'done': 'yes'}}\n")
    with pytest.raises(snippet.SnippetError):
        snippet.sealed_execute(code, {"files": {}, "facts": {}},
                               workdir=pass_dir, node_id="notmp", reads=[])


def _skip_no_libreoffice():
    if ifo._find_libreoffice() is None:
        pytest.skip("LibreOffice not found anywhere on PATH")


def _skip_no_libreoffice_conversion():
    """Skip when LibreOffice is absent or the installed LibreOffice cannot convert inside
    the seal (a portable build under /tmp needs /etc/fonts, which the seal does not bind)."""
    _skip_no_libreoffice()
    prog = ifo._find_libreoffice()
    if not prog or not prog.startswith("/usr"):
        pytest.skip(f"LibreOffice is not system-installed (program dir {prog}); "
                    "a portable build under /tmp may lack /etc/fonts inside the seal")


def _lo_pass(tmp_path: Path) -> Path:
    """A fake item pass whose Task declares a tool environment with LibreOffice."""
    pass_dir = tmp_path / "run" / "passes" / "data" / "item_1"
    pass_dir.mkdir(parents=True)
    (pass_dir / ".refactory").mkdir()
    (pass_dir / ".refactory" / "pass.json").write_text(
        json.dumps({"task": "item_files_ops:LibreOfficeTask"}))
    (pass_dir / ".refactory" / "workspaces").mkdir()
    return pass_dir


@needs_sandbox
def test_sealed_script_with_libreoffice_reaches_soffice_in_the_seal(tmp_path):
    """[real LibreOffice] A sealed script's ToolEnvironment makes soffice available inside
    the seal. The soffice wrapper (ToolEnvironment.commands) calls soffice.bin directly with
    LD_LIBRARY_PATH and SAL_USE_VCLPLUGIN=svp. Sealed scripts get the same private /tmp and
    commands as agent steps; the local portable LibreOffice crashes on conversion even
    outside the seal."""
    _skip_no_libreoffice()
    pass_dir = _lo_pass(tmp_path)
    code = ("import os, subprocess, shutil, json\n"
            "def main(inp):\n"
            "    soffice = shutil.which('soffice')\n"
            "    r = subprocess.run(['soffice', '--headless', '--version'],\n"
            "        capture_output=True, text=True, timeout=15)\n"
            "    lo_prog = os.path.dirname(os.path.realpath(soffice))\n"
            "    # Walk up from tool-bin wrapper to find the real LO program dir\n"
            "    wrapper = open(soffice).read()\n"
            "    return {'facts': {'rc': str(r.returncode),\n"
            "                      'version': r.stdout.strip().split('\\n')[0],\n"
            "                      'soffice_found': str(soffice is not None),\n"
            "                      'wrapper_ok': str('soffice.bin' in wrapper\n"
            "                                        or 'soffice' in wrapper)}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="probe",
                                    reads=[], timeout_s=30)
    assert result["facts"]["rc"] == "0"
    assert "LibreOffice" in result["facts"]["version"]
    assert result["facts"]["soffice_found"] == "True"
    assert result["facts"]["wrapper_ok"] == "True"


@needs_sandbox
def test_sealed_script_libreoffice_converts_workbook(tmp_path):
    """[real LibreOffice] A sealed script with private_tmp converts an xlsx workbook
    via soffice --headless --calc --convert-to xlsx.  The formula cell =A1+B1 reads as
    None with openpyxl (cached value not stored), but after recalculation through
    LibreOffice it reads as the computed value (30 = 10 + 20)."""
    _skip_no_libreoffice_conversion()
    pass_dir = _lo_pass(tmp_path)
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = 10
    ws["B1"] = 20
    ws["C1"] = "=A1+B1"
    wb.save(pass_dir / "workbook.xlsx")
    code = ("import os, subprocess, shutil\n"
            "import openpyxl\n"
            "def main(inp):\n"
            "    wb = openpyxl.load_workbook('workbook.xlsx')\n"
            "    before = wb.active['C1'].value\n"
            "    os.makedirs('/tmp/in', exist_ok=True)\n"
            "    shutil.copy('workbook.xlsx', '/tmp/in/workbook.xlsx')\n"
            "    r = subprocess.run(\n"
            "        ['soffice', '-env:UserInstallation=file:///tmp/lo-profile',\n"
            "         '--headless', '--calc', '--convert-to', 'xlsx',\n"
            "         '--outdir', '/tmp/out', '/tmp/in/workbook.xlsx'],\n"
            "        capture_output=True, text=True, timeout=60)\n"
            "    after = None\n"
            "    out = '/tmp/out/workbook.xlsx'\n"
            "    if os.path.isfile(out):\n"
            "        wb2 = openpyxl.load_workbook(out, data_only=True)\n"
            "        after = wb2.active['C1'].value\n"
            "    return {'facts': {'before': repr(before),\n"
            "                      'after': repr(after),\n"
            "                      'rc': str(r.returncode),\n"
            "                      'stderr': r.stderr[:500]}}\n")
    result = snippet.sealed_execute(code, {"files": {}, "facts": {}},
                                    workdir=pass_dir, node_id="conv",
                                    reads=["workbook.xlsx"], timeout_s=60)
    assert result["facts"]["rc"] == "0", result["facts"].get("stderr", "")
    assert result["facts"]["after"] == "30", (
        f"expected C1=30 after recalculation, got {result['facts']['after']} "
        f"(before={result['facts']['before']})")


# ── end-to-end: walker and spine with sealed script steps ────────────────


import item_files_ops as ifo


@needs_sandbox
def test_walker_sealed_code_op_reads_workbook_with_openpyxl(tmp_path):
    """Walker end-to-end: WorkbookTask sets up an xlsx, an agent writes an answer, then a
    sealed code op reads the workbook with openpyxl and writes a fact (total). The
    _execute_code dispatcher routes through sealed_execute, not the regular sandbox."""
    model = _Model({"solve": "INPUT-a INPUT-b"})
    result = ifo.SealedWorkbookRead().run(tmp_path / "walker", model=model)
    assert result.exit_ok, result.error
    assert result.facts["total"] == "15"
    scores = result.facts["item_scores"]
    assert len(scores) == 2 and all(r.get("score", 0) > 0 for r in scores)


@needs_sandbox
def test_walker_sealed_code_gate_in_loop_reloops_then_proceeds(tmp_path):
    """Walker end-to-end: a sealed code gate reads the workbook with openpyxl and answer.txt;
    it returns reloop when the answer lacks the total, proceed when it has it. The loop
    sends solve back once per item, then finishes."""
    model = _Model({}, turns={"solve": ["I don't know", "total is 15"]}, cycle=True)
    result = ifo.SealedWorkbookLoop().run(tmp_path / "walker", model=model)
    assert result.exit_ok, result.error
    scores = result.facts["item_scores"]
    assert len(scores) == 2
    solves = _prompts(model, "solve")
    assert len(solves) == 4, f"expected 2 items x 2 solves = 4, got {len(solves)}"
    assert "say 15" in solves[1], "reloop reason should mention the total"


@needs_sandbox
@needs_spine
def test_spine_sealed_code_op_reads_workbook_with_openpyxl(tmp_path):
    """Spine end-to-end: the same workbook-reading sealed code op, lowered and drained by
    the real spine. The spine calls `python -m refactory_dsh.run` which calls snippet.run()
    → _execute_code() → sealed_execute()."""
    from test_livemath_blocks import _spine

    mode = ifo.SealedWorkbookRead()
    work = tmp_path / "spine"
    rc = _spine(mode.build(), work, tmp_path, mode_state=mode.state_dict(),
                agent_responses={"solve": "INPUT-a INPUT-b"})
    assert rc == 0, "spine drain failed"
    facts = json.loads((work / "facts.json").read_text())
    assert facts["total"] == "15"
    assert len(facts["item_scores"]) == 2


@needs_sandbox
@needs_spine
def test_spine_sealed_code_gate_in_loop_reloops_then_proceeds(tmp_path):
    """Spine end-to-end: a sealed code gate in a loop, drained by the real spine. The gate
    reads the workbook with openpyxl, returns reloop then proceed."""
    from test_livemath_blocks import _spine

    mode = ifo.SealedWorkbookLoop()
    work = tmp_path / "spine"
    rc = _spine(mode.build(), work, tmp_path, mode_state=mode.state_dict(),
                agent_responses={"solve": ["I don't know", "total is 15"]})
    assert rc == 0, "spine drain failed"
    facts = json.loads((work / "facts.json").read_text())
    assert len(facts["item_scores"]) == 2


# ── the request ───────────────────────────────────────────────────────────


def test_the_request_describes_the_primitives_and_the_operators_give_this_graphs_examples():
    from refactory_dsh.nn import edits as edits_mod
    from refactory_dsh.optim import base as base_mod
    from refactory_dsh.optim.base import composition_section, operation_lines

    applier = _applier()
    nodes = [dict(state, id=node_id) for node_id, state in applier.seed_state["graph"]["nodes"].items()]
    edges = applier.seed_state["graph"]["edges"]
    on = "\n".join(composition_section(edits_mod.catalogue(), nodes, edges, code_nodes=True))
    off = "\n".join(composition_section(edits_mod.catalogue(), nodes, edges, code_nodes=False))
    for text in (on, off):
        assert snippet.VERDICT in text and "parallel" in text and "max_iterations" in text
        assert "single-word condition" in text
        flat = " ".join(text.split())
        assert "`:`, `—`, `–`, `-` or `.`" in flat
        assert ("Anything else fails that item's run, and so does a first word and a last "
                "line that name different verdicts, so tell the writer to start with the "
                "word or put it alone on the last line") in flat
        assert "`on_exhausted`" in text and "fails that item only" in text
        assert "ends the whole run (no later item runs)" in text
        assert "wire what the branches make into the step after the join" in text
        # Facts only: the operators and their examples are under the operations.
        assert "compose your own" not in text and '  {"' not in text
        assert base_mod.STRUCTURAL_LEAD not in text

    ops = "\n".join(operation_lines(edits_mod.catalogue(), nodes, edges,
                                    protected=applier.protected))
    assert ops.count(base_mod.STRUCTURAL_LEAD) == 1
    assert '"step": "compare"' in ops  # its examples are built from this graph's ids
    assert snippet.RUN in on and snippet.RUN not in off and snippet.GATE not in off
    assert composition_section([{"op": "set_knob", "kind": "knob", "fields": []}], nodes, edges) == []


def _composition(code_nodes: bool, state: dict | None = None) -> str:
    from refactory_dsh.nn import edits as edits_mod
    from refactory_dsh.optim.base import composition_section

    applier = _applier()
    state = state or applier.seed_state
    nodes = [dict(s, id=node_id) for node_id, s in state["graph"]["nodes"].items()]
    text_knobs = [name for name, entry in state["knobs"].items()
                  if entry["spec"]["kind"] == "str"]
    return "\n".join(composition_section(edits_mod.catalogue(), nodes, state["graph"]["edges"],
                                         code_nodes=code_nodes, text_knobs=text_knobs))


@pytest.mark.parametrize("code_nodes", [True, False])
def test_the_request_says_agents_read_no_files_and_where_a_fact_is_filled_in(code_nodes):
    """An agent without tools sees its prompt and its declared reads, pasted in after it;
    anything else reaches it as a fact: a file's text becomes a fact through an op (a code
    op when the run allows them) or `produces`. A `{{fact}}` is filled in an agent's
    prompt and system prompt knobs and, on this graph, in the task knobs its ops fill."""
    text = _composition(code_nodes)
    assert "cannot read a file" not in text
    assert "the files it names in `sees` (they become its declared reads, pasted in after the prompt)" in text
    assert ("a code op that reads the file and `produces` the fact" in text) is code_nodes
    assert "or when the agent that writes the file declares `produces`" in text
    filled = text[text.index("where `{{fact}}` is filled in"):]
    filled = filled[:filled.index("\n")]
    assert "`prompt_template`" in filled and "`<id>__task`" in filled
    assert "`<id>__system_prompt`" in filled and "refused (V20)" in filled
    for step in ("compare", "precision", "hypotheses", "decide"):
        assert f"`{step}_task`" in filled, step
    # With ops that paste their knobs as written, no knob is named.
    state = json.loads(json.dumps(_applier().seed_state))
    for node in state["graph"]["nodes"].values():
        if str(node.get("call") or "").startswith("refactory_packages.livemath.skill_graph:"):
            node["call"] = "loop_ops:write_best"
    plain = _composition(code_nodes, state)
    plain = plain[plain.index("where `{{fact}}` is filled in"):].split("\n")[0]
    assert "_task`" not in plain.replace("`<id>__task`", "") and "fills facts" not in plain


