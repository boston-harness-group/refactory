"""text_only() guard: tool-call markup is retried once for every text-only call."""
from __future__ import annotations

from refactory_dsh.agent_json import invented_tool_calls
from refactory_dsh.optim.random_optimizer import text_only

TOOL_CALL_REPLY = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
DSML_REPLY = (
    '<｜｜DSML｜｜tool_calls>\n'
    '<｜｜DSML｜｜invoke name="bash">\n'
    '<｜｜DSML｜｜parameter name="command" string="true">ls -la'
    '</｜｜DSML｜｜parameter>\n'
    '</｜｜DSML｜｜invoke>\n'
    '</｜｜DSML｜｜tool_calls>')
GOOD_JSON = '{"verdict": "suspect", "categories": ["train_overfit"], "evidence": [], "reason": "fitted"}'
GOOD_PROPOSAL = '{"edits": [{"op": "set_knob", "knob": "k", "value": "v"}], "rationale": "r"}'
MEMORY_JSON = '{"memory": {"text": "note", "reasoning": "because"}}'


class _FakeModel:
    def __init__(self, replies):
        self._replies = list(replies)
        self.call_count = 0

    def complete(self, prompt, **kwargs):
        self.call_count += 1
        return self._replies.pop(0)


def test_judge_recovers_from_tool_call():
    """The integrity judge recovers from one tool-call reply."""
    from refactory_dsh.optim.integrity import ask
    model = _FakeModel([TOOL_CALL_REPLY, GOOD_JSON])
    client = text_only(model)
    verdict, _ = ask(client, "judge this")
    assert verdict["verdict"] == "suspect"
    assert model.call_count == 2


def test_proposer_recovers_from_tool_call():
    """The proposer recovers from one tool-call reply."""
    model = _FakeModel([TOOL_CALL_REPLY, GOOD_PROPOSAL])
    client = text_only(model)
    reply = client.complete("propose")
    assert "edits" in reply


def test_memory_recovers_from_tool_call():
    """A memory call recovers from one tool-call reply."""
    model = _FakeModel([TOOL_CALL_REPLY, MEMORY_JSON])
    client = text_only(model)
    reply = client.complete("remember")
    assert "memory" in reply


def test_two_tool_calls_returned_as_is():
    """Two consecutive tool-call replies end as today's failure (guard returns the second)."""
    model = _FakeModel([TOOL_CALL_REPLY, TOOL_CALL_REPLY])
    client = text_only(model)
    reply = client.complete("judge this")
    assert "tool_call" in reply
    assert model.call_count == 2


def test_good_reply_no_retry():
    """A clean reply is not retried."""
    model = _FakeModel([GOOD_JSON])
    client = text_only(model)
    reply = client.complete("judge this")
    assert "suspect" in reply
    assert model.call_count == 1


# ── DSML (DeepSeek) markup detection ──────────────────────────────────────

def test_dsml_markup_detected():
    """The exact DSML form with full-width bars is detected."""
    assert invented_tool_calls(DSML_REPLY) == ["invoke"]


def test_dsml_markup_in_fence_not_detected():
    """DSML markup inside a fenced code block is not detected."""
    fenced = "```\n" + DSML_REPLY + "\n```"
    assert invented_tool_calls(fenced) == []


def test_text_only_recovers_from_dsml():
    """A text_only call retries on DSML markup and recovers."""
    model = _FakeModel([DSML_REPLY, GOOD_PROPOSAL])
    client = text_only(model)
    reply = client.complete("propose")
    assert "edits" in reply
    assert model.call_count == 2
