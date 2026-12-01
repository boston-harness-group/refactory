"""text_only() guard: tool-call markup is retried once for every text-only call."""
from __future__ import annotations

from refactory_dsh.optim.random_optimizer import text_only

TOOL_CALL_REPLY = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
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
