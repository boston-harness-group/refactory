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


def test_a_step_replaced_outright_leaves_no_step_declaring_its_session_log():
    """A split puts new steps in ``verify``'s place: none of them is given its session log
    to write, so the edit is refused for what `finalize` would no longer find (V6), not
    kept with a code step writing a log of a session that never ran."""
    out = _attempt([{"op": "split", "step": "verify",
                     "into": [{"kind": "code"}, {"kind": "code"}]}], mode=_steps())
    assert isinstance(out, list) and "V6 [finalize]" in out[0] and LOG in out[0], out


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
