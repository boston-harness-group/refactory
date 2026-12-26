"""A sealed Claude Code step's session log (`workspace.SEALED_SESSION`) is the platform's
record of that step's own session: only the Claude Code adapter writes it. No operator hands
it to another step, no agent is asked for it, a missing one fails no step, and a file of that
name an agent wrote is never taken."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from refactory_dsh.node_retry import deliver
from refactory_dsh.optim import trial_audit
from refactory_dsh.workspace import SEALED_SESSION, asked_writes, is_session_log
from test_judge_tools import _attempt, _nodes

LOG = f"verify/{SEALED_SESSION}"
VERIFY = ["verify_reply.txt", "verify_report.md", "output.xlsx"]

#: Each operator that gives a new step another step's outputs, on SpreadsheetBench V2's
#: steps mode, whose every model step writes a session log `finalize` reads.
HANDS_OVER = {
    "route": ({"op": "route", "after": "verify", "text": "Is it fine?", "to": {
        "repair": {"kind": "agent", "id": "new", "tools": ["bash"], "takes_over": "verify",
                   "text": "Repair it."}, "ok": "finalize"}}, VERIFY),
    "insert": ({"op": "insert", "after": "verify", "kind": "agent", "id": "new",
                "tools": ["bash"], "takes_over": "verify", "text": "Redo it."}, VERIFY),
    "insert-code": ({"op": "insert", "after": "verify", "kind": "code", "id": "new",
                     "takes_over": "verify"}, VERIFY),
    "fallback": ({"op": "fallback", "step": "verify", "kind": "agent", "id": "new",
                  "tools": ["bash"], "text": "Do it."}, VERIFY),
}


def _steps():
    from refactory_packages.spreadsheetbench_v2 import steps_mode

    return steps_mode.Steps()


@pytest.mark.parametrize("name", sorted(HANDS_OVER))
def test_no_operator_hands_a_session_log_to_the_step_it_adds(name):
    """The new step writes what the step it takes over (or stands in for) writes, but never
    its session log; that step keeps its own, under its own name, so `finalize` reads the
    record of the session that really ran."""
    edit, writes = HANDS_OVER[name]
    seed = _steps().state_dict()["graph"]["nodes"]
    nodes = _nodes(_attempt([edit], mode=_steps()))
    assert nodes["new"]["writes"] == writes
    added = [n for key, n in nodes.items() if key not in seed]
    assert not [w for n in added for w in (n.get("writes") or ()) if is_session_log(w)]
    assert LOG in nodes["verify"]["writes"] and LOG in nodes["finalize"]["reads"]
    assert [w for w in nodes["verify"]["writes"] if is_session_log(w)] == [LOG]


@pytest.mark.parametrize("step", ["inspect", "plan", "implement", "verify"])
@pytest.mark.parametrize("first", ["code", "agent"])
def test_a_split_is_taken_though_nothing_writes_the_replaced_steps_session_log(step, first):
    """A split puts new steps in a step's place: none is given its session log to write,
    and `finalize`, which reads it, finds none. That is no reason to refuse the edit."""
    into = [{"kind": "code"} if first == "code" else
            {"kind": "agent", "text": "Do the first part.", "tools": ["bash"]}, {"kind": "code"}]
    nodes = _nodes(_attempt([{"op": "split", "step": step, "into": into}], mode=_steps()))
    log = f"{step}/{SEALED_SESSION}"
    assert step not in nodes and log in nodes["finalize"]["reads"]
    assert not [w for n in nodes.values() for w in (n.get("writes") or ()) if w == log]


def test_only_an_ops_read_of_a_session_log_may_have_no_writer():
    """V6 still refuses any other read nothing writes, and an agent's read of a session
    log (an agent's reads are required)."""
    from refactory_dsh import nn
    from refactory_dsh.nn.validate import read_issues

    def graph(reader: nn.Node) -> nn.Graph:
        g = nn.Graph()
        g.add(nn.Node("first", "agent", prompt_template="x", writes=("first.txt",)))
        g.add(reader)
        g.connect("first", reader.id)
        return g

    def op(*reads: str) -> nn.Node:
        return nn.Node("last", "op", call="m:f", reads=reads, writes=("last.txt",))

    assert read_issues(graph(op("first.txt", LOG))) == []
    (issue,) = read_issues(graph(op("first.txt", "gone.md", LOG)))
    assert issue.code == "V6" and "'gone.md'" in issue.message
    agent = nn.Node("last", "agent", prompt_template="x", reads=(LOG,), writes=("last.txt",))
    (issue,) = read_issues(graph(agent))
    assert issue.code == "V6" and LOG in issue.message


def test_a_split_ending_in_an_agent_needs_tools_to_write_the_steps_several_files():
    """As an insert that takes a step over: an agent without tools writes its reply only,
    so it cannot stand where a step that writes two files stood; one with tools can, and
    is given those files, not the session log."""
    first = {"kind": "agent", "text": "Do the first part.", "tools": ["Bash"]}
    out = _attempt([{"op": "split", "step": "plan",
                     "into": [first, {"kind": "agent", "text": "Then the rest."}]}], mode=_steps())
    assert isinstance(out, list) and "should be code" in out[0], out
    nodes = _nodes(_attempt([{"op": "split", "step": "plan", "into": [
        first, {"kind": "agent", "id": "new", "text": "Then the rest.", "tools": ["Bash"]}]}],
        mode=_steps()))
    assert nodes["new"]["writes"] == ["plan_reply.txt", "plan.md"]


def test_a_merge_is_not_refused_for_the_first_steps_session_log():
    """`finalize` reads each step's reply and session log. With the reply's read gone, only
    implement's session log is left that the merged step would not make: no reason to
    refuse, and the merged step is given neither step's log."""
    import copy

    from refactory_dsh.nn import edits as nn_edits

    state = copy.deepcopy(_steps().state_dict())
    final = state["graph"]["nodes"]["finalize"]
    edit = {"op": "merge", "steps": ["implement", "verify"], "kind": "code"}
    with pytest.raises(Exception, match="finalize read.s. what 'implement' makes"):
        nn_edits.apply(edit, state)
    final["reads"] = [name for name in final["reads"] if name != "implement_reply.txt"]
    nodes = nn_edits.apply(edit, state)["graph"]["nodes"]
    assert nodes["implement_verify"]["writes"] == VERIFY
    assert f"implement/{SEALED_SESSION}" in nodes["finalize"]["reads"]


def test_the_several_files_refusal_does_not_count_the_session_log():
    out = _attempt([{"op": "fallback", "step": "verify", "kind": "agent", "text": "Do it."}],
                   mode=_steps())
    assert isinstance(out, list) and "'verify' writes 3 files" in out[0], out


# ── the dispatch (`node_retry.deliver`, where both runtimes run an agent step) ──

class _Agent:
    """A model whose session writes ``files`` into the run directory, as a step with tools
    working there does."""

    def __init__(self, workdir, files):
        self.workdir, self.files, self.prompts = workdir, files, []

    def complete(self, prompt, **_kwargs):
        self.prompts.append(prompt)
        for name, text in self.files.items():
            path = self.workdir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return "done"


def _dispatch(tmp_path, files):
    agent = _Agent(tmp_path, files)
    deliver(tmp_path, "verify_repair", prompt="Repair it.", writes=[*VERIFY[:2], LOG], reads=[],
            client=agent, ask=lambda client, prompt, place: client.complete(prompt),
            capture_final=True, rule=None, timeout_s=None)
    return agent


def test_an_agent_is_not_asked_for_a_session_log_and_is_not_failed_for_none(tmp_path):
    agent = _dispatch(tmp_path, {"verify_report.md": "repaired"})
    assert SEALED_SESSION not in agent.prompts[0] and "verify_report.md" in agent.prompts[0]
    assert (tmp_path / "verify_report.md").read_text() == "repaired"
    assert not (tmp_path / LOG).exists()


def test_a_session_log_an_agent_wrote_is_not_taken(tmp_path):
    """One it invents is gone after its session; the log the step it took over left (the
    adapter's record of that step's session) is there as it was."""
    forged = {"verify_report.md": "repaired", LOG: '{"num_turns": 1, "forged": true}'}
    _dispatch(tmp_path, forged)
    assert not (tmp_path / LOG).exists()
    (tmp_path / "verify").mkdir(exist_ok=True)
    (tmp_path / LOG).write_text('{"num_turns": 7}')
    _dispatch(tmp_path, forged)
    assert (tmp_path / LOG).read_text() == '{"num_turns": 7}'


def test_only_a_sealed_claude_code_step_is_asked_for_its_session_log():
    writes = ["reply.txt", "notes.md", LOG]
    sealed = SimpleNamespace(runner="runner", backend="claude_code")
    assert asked_writes(sealed, writes) == writes
    for place in (None, SimpleNamespace(runner="runner", backend="dsh"),
                  SimpleNamespace(runner=None, backend="claude_code")):
        assert asked_writes(place, writes) == writes[:2]


def test_the_trial_audit_never_refuses_a_step_for_its_session_log(tmp_path):
    (tmp_path / "reply.txt").write_text("fine")
    assert trial_audit.output_refusals("copy", ["reply.txt", LOG], tmp_path, "t1") == []
    assert len(trial_audit.output_refusals("copy", ["reply.txt", "notes.md", LOG],
                                           tmp_path, "t1")) == 1
