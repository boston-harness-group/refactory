"""Retry once on a failed integrity judgement."""
from __future__ import annotations

from refactory_dsh.optim.integrity import ask


GOOD_REPLY = '{"verdict": "suspect", "categories": ["train_overfit"], "evidence": [], "reason": "fitted", "source": "new"}'


class _FakeClient:
    """A client whose replies are scripted."""
    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.call_count = 0

    def complete(self, prompt: str, **kwargs) -> str:
        self.call_count += 1
        return self._replies.pop(0)


def test_retry_after_empty_verdict():
    """An empty verdict on the first try, then a valid one, gives the valid verdict."""
    client = _FakeClient(["I'm not sure what to say", GOOD_REPLY])
    verdict, reply = ask(client, "judge this")
    assert verdict["verdict"] == "suspect"
    assert verdict.get("retried") is True
    assert client.call_count == 2


def test_two_failures_give_no_veto():
    """Two unparseable replies raise ValueError (today's no-veto path)."""
    client = _FakeClient(["nope", "still nope"])
    raised = False
    try:
        ask(client, "judge this")
    except ValueError:
        raised = True
    assert raised
    assert client.call_count == 2


def test_retry_happens_at_most_once():
    """Even with many bad replies available, only one retry is attempted."""
    client = _FakeClient(["bad1", "bad2", "bad3"])
    try:
        ask(client, "judge this")
    except ValueError:
        pass
    assert client.call_count == 2


def test_good_first_reply_no_retry():
    """A valid first reply does not trigger a retry."""
    client = _FakeClient([GOOD_REPLY])
    verdict, _ = ask(client, "judge this")
    assert verdict["verdict"] == "suspect"
    assert "retried" not in verdict
    assert client.call_count == 1
