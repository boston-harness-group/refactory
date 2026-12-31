"""The pairwise judge (`refactory_dsh.pairwise_judge`) and its uses.

- Comparisons: every pair in both positions, ``repeats`` times, ties allowed; a judge
  that always names one position decides nothing.
- Aggregation as documented: a repeat counts only when both positions answered.
- Accounting: every call through the run's budget-bound client (charged in the ledger)
  and traced, each attempt a ``model_call`` line with its call key.
- Routes: role ``judge``; node ``judge`` for train, ``judge_val`` for val and test.
- A hidden rubric reaches only the judge's calls, never a trace line.
- Use: a Task scorer through ``tasks.Task.verify``; a scorer that names no part is
  called as before.

All with scripted clients; no model is called.
"""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import pairwise_judge, tasks
from refactory_dsh.budgets import BudgetExhausted, ResourceLimits, RunBudget
from refactory_dsh.pairwise_judge import (
    JudgeError, PairwiseJudge, judge_client, judge_scorer,
)
from refactory_dsh.strategy_trace import TraceRecorder, no_retry_waits

RUBRIC = "Prefer the more polished text: complete sentences, no typos."


def _sections(prompt: str) -> tuple[str, str]:
    """The texts a judge prompt shows as A and as B."""
    a = prompt.split("## Candidate A", 1)[1].split("## Candidate B", 1)[0]
    b = prompt.split("## Candidate B", 1)[1]
    return a, b


class Judge:
    """A scripted judge: ``decide(a_text, b_text)`` gives each answer (a string is sent
    as it is, an exception raised). Every call's system and prompt are kept, and the
    route it was given (``for_node``)."""

    def __init__(self, decide: Any, *, node: str = "", role: str = "",
                 log: list[dict[str, Any]] | None = None) -> None:
        self.decide = decide
        self.node, self.role = node, role
        self.log = [] if log is None else log

    def for_node(self, node: str, role: str = "worker") -> "Judge":
        return Judge(self.decide, node=node, role=role, log=self.log)

    def complete(self, prompt: str, *, system: str = "", **_options: Any) -> str:
        self.log.append({"node": self.node, "role": self.role, "system": system,
                         "prompt": prompt})
        answer = self.decide(*_sections(prompt))
        if isinstance(answer, Exception):
            raise answer
        return answer if answer.startswith(("{", "garbage")) else json.dumps(
            {"winner": answer, "reason": f"said {answer}"})


def _prefers(word: str):
    """A judge with a real preference: the text holding ``word``, in either position."""
    def decide(a: str, b: str) -> str:
        return "A" if word in a and word not in b else "B" if word in b and word not in a else "tie"
    return decide


def _judge(client: Any, tmp_path: Path, **options: Any) -> PairwiseJudge:
    return PairwiseJudge(judge_client(client), RUBRIC,
                         trace=TraceRecorder(tmp_path / "judge_trace.jsonl"), **options)


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


CANDIDATES = {"x": "the first text", "y": "the second text", "z": "the third text"}


# ── comparisons and aggregation ─────────────────────────────────────────────


@pytest.mark.parametrize("position", ["A", "B"])
def test_a_judge_that_always_names_one_position_decides_nothing(tmp_path, position):
    """Order bias cancels: each pair is asked with each candidate first, so an answer
    that follows the position gives every pair a tie, every candidate 0.5, and the input
    order stands -- no false winner."""
    client = Judge(lambda a, b: position)
    ranking = _judge(client, tmp_path).rank(CANDIDATES)
    assert [p.preferred for p in ranking.pairs] == ["tie", "tie", "tie"]
    assert dict(ranking.scores) == {"x": 0.5, "y": 0.5, "z": 0.5}
    assert ranking.order == ("x", "y", "z")
    # Both positions of every pair were asked, the first candidate first.
    shown = [tuple(text.split("<candidate>")[1].split()[1] for text in _sections(call["prompt"]))
             for call in client.log]
    assert shown == [("first", "second"), ("second", "first"), ("first", "third"),
                     ("third", "first"), ("second", "third"), ("third", "second")]


def test_a_real_preference_wins_in_both_positions(tmp_path):
    ranking = _judge(Judge(_prefers("third")), tmp_path).rank(CANDIDATES)
    assert ranking.order[0] == "z" and ranking.scores["z"] == 1.0
    assert ranking.scores["x"] == ranking.scores["y"] == 0.25  # tied with each other
    assert ranking.order == ("z", "x", "y")  # equal scores keep the input order


def test_ties_are_allowed(tmp_path):
    ranking = _judge(Judge(lambda a, b: "tie"), tmp_path).rank({"x": "1", "y": "2"})
    (pair,) = ranking.pairs
    assert (pair.share, pair.preferred, pair.votes) == (0.5, "tie", 2)
    assert all(c.tie and c.winner is None for c in ranking.comparisons)
    assert dict(ranking.scores) == {"x": 0.5, "y": 0.5}


def test_repeats_are_aggregated_as_documented(tmp_path):
    """Per repeat, (a, b) then (b, a). Repeat 1: A, A (a wins, then b wins). Repeat 2: A, B
    (a wins twice). Repeat 3: an unreadable reply, then B -- left out whole. So a has 3 of
    4 counted points: share 0.75, a preferred, one repeat dropped."""
    replies = iter(["A", "A", "A", "B", "garbage, no verdict", "B"])
    ranking = _judge(Judge(lambda a, b: next(replies)), tmp_path, repeats=3).rank(
        {"a": "one", "b": "two"})
    (pair,) = ranking.pairs
    assert (pair.share, pair.preferred, pair.votes, pair.dropped) == (0.75, "a", 4, 1)
    assert dict(ranking.scores) == {"a": 0.75, "b": 0.25}
    assert [(c.repeat, c.first, c.winner) for c in ranking.comparisons] == [
        (1, "a", "a"), (1, "b", "b"), (2, "a", "a"), (2, "b", "a"), (3, "a", None), (3, "b", "a")]
    assert ranking.failed == 1 and "unreadable verdict" in ranking.comparisons[4].error


def test_a_call_that_fails_every_attempt_is_no_vote_and_is_recorded(tmp_path):
    client = Judge(lambda a, b: RuntimeError("provider down"))
    with no_retry_waits():
        ranking = _judge(client, tmp_path).rank({"a": "one", "b": "two"})
    assert dict(ranking.scores) == {"a": None, "b": None} and ranking.order == ("a", "b")
    assert ranking.failed == 2 and ranking.pairs[0].preferred is None
    assert ranking.comparisons[0].error == "no reply: RuntimeError: provider down"
    assert len(client.log) == 6  # three attempts per call, as every optimizer call


def test_a_judge_needs_a_rubric_positive_repeats_and_a_trace(tmp_path):
    trace = TraceRecorder(tmp_path / "t.jsonl")
    with pytest.raises(ValueError, match="rubric"):
        PairwiseJudge(Judge(_prefers("x")), "  ", trace=trace)
    with pytest.raises(ValueError, match="repeats"):
        PairwiseJudge(Judge(_prefers("x")), RUBRIC, trace=trace, repeats=0)
    with pytest.raises(ValueError, match="trace"):
        PairwiseJudge(Judge(_prefers("x")), RUBRIC, trace=None)


# ── accounting and routes ───────────────────────────────────────────────────


class Metered:
    """A client with the run's accounting protocol, as `DshModelClient` has it: each
    completion records its worker's tokens and cost in the budget it was bound to, under
    its node, and checks the limits (`with_budget`, `for_node`)."""

    def __init__(self, decide: Any, counter: Any, budget: Any = None, node: str = "") -> None:
        self.decide, self.counter, self.budget, self.node = decide, counter, budget, node

    def with_budget(self, budget: Any) -> "Metered":
        bound = copy.copy(self)
        bound.budget = budget
        return bound

    def for_node(self, node: str, role: str = "worker") -> "Metered":
        routed = copy.copy(self)
        routed.node = f"{node}/{role}"
        return routed

    def with_tool_policy(self, policy: str) -> "Metered":
        assert policy == "none"
        return self

    def complete(self, prompt: str, *, system: str = "") -> str:
        n = next(self.counter)
        if self.budget is not None:
            self.budget.record_usage(f"worker-{n}", 100 + n, estimated_cost_usd=0.01,
                                     node_id=self.node)
            self.budget.checkpoint()
        return json.dumps({"winner": self.decide(*_sections(prompt)), "reason": "r"})


def test_every_call_is_charged_to_the_runs_budget_and_traced(tmp_path):
    budget = RunBudget.create(tmp_path / "run")
    model = budget.bind_model(Metered(_prefers("third"), itertools.count()))
    trace_path = tmp_path / "run" / "judge_trace.jsonl"
    judge = PairwiseJudge(judge_client(model), RUBRIC, trace=TraceRecorder(trace_path), repeats=2)
    ranking = judge.rank(CANDIDATES, round=4)
    calls = 3 * 2 * 2  # three pairs, two repeats, both positions
    assert len(ranking.comparisons) == calls
    ledger = budget.snapshot()
    assert ledger["tokens"] == sum(100 + n for n in range(calls))
    assert ledger["estimated_cost_usd"] == pytest.approx(0.01 * calls)
    assert set(ledger["node_workers"].values()) == {"judge/judge"}
    lines = _lines(trace_path)
    model_calls = [line for line in lines if line["type"] == "model_call"]
    assert len(model_calls) == calls and all(line["attempt"] == 1 for line in model_calls)
    assert [line["call_key"] for line in model_calls][:4] == [
        ["judge", 4, 0, 0], ["judge", 4, 0, 1], ["judge", 4, 0, 2], ["judge", 4, 0, 3]]
    assert len({tuple(line["call_key"]) for line in model_calls}) == calls
    (decision,) = [line for line in lines if line["type"] == "decision"]
    assert decision["step_type"] == "judge_ranking" and decision["calls"] == calls
    assert decision["order"] == ["z", "x", "y"] and decision["round"] == 4

    # A held-out part runs as the val judge, charged under its own node.
    val = PairwiseJudge(judge_client(model, "val"), RUBRIC,
                        trace=TraceRecorder(trace_path), step_type="judge_val")
    val.rank({"a": "third", "b": "first"})
    nodes = budget.snapshot()["node_workers"]
    assert sorted(set(nodes.values())) == ["judge/judge", "judge_val/judge"]
    assert len(nodes) == calls + 2


def test_a_spent_budget_ends_the_judgement_rather_than_reading_as_a_failed_vote(tmp_path):
    budget = RunBudget.create(tmp_path / "run", ResourceLimits(max_tokens=250))
    model = budget.bind_model(Metered(_prefers("third"), itertools.count()))
    judge = PairwiseJudge(judge_client(model), RUBRIC,
                          trace=TraceRecorder(tmp_path / "run" / "judge_trace.jsonl"))
    with pytest.raises(BudgetExhausted, match="token budget exhausted"):
        judge.rank(CANDIDATES)
    assert len(budget.snapshot()["workers"]) == 3  # 100 + 101 + 102 > 250: no fourth call


def test_the_val_judge_takes_its_own_route_from_the_runs_route_maps():
    from refactory_dsh.model import DshModelClient

    plain = DshModelClient(provider="p", model="m", routes_resolved=True)
    assert judge_client(plain).route()["model"] == "m"  # no judge route: the route given
    routed = DshModelClient(provider="p", model="m", routes_resolved=True,
                            role_routes={"judge": {"model": "judge-m"}},
                            node_routes={"judge_val": {"model": "val-m"}})
    assert judge_client(routed).route()["model"] == "judge-m"
    assert judge_client(routed, "train").route()["model"] == "judge-m"
    assert judge_client(routed, "val").route()["model"] == "val-m"
    assert judge_client(routed, "test").route()["model"] == "val-m"
    assert judge_client(routed, "val")._tool_policy == "none"  # no tools, ever


# ── a hidden rubric ─────────────────────────────────────────────────────────


def test_a_hidden_rubric_reaches_the_judges_calls_and_no_trace_line(tmp_path):
    secret = "SECRET-RUBRIC: the reviewer only rewards answers that cite a page number."
    client = Judge(_prefers("page"))
    path = tmp_path / "judge_trace.jsonl"
    judge = PairwiseJudge(judge_client(client), secret, trace=TraceRecorder(path), hidden=True)
    ranking = judge.rank({"a": "see page 4", "b": "trust me"})
    assert ranking.order == ("a", "b")
    assert all(secret in call["prompt"] for call in client.log)
    assert all("private" in call["system"] for call in client.log)
    written = path.read_text()
    assert secret not in written and "[hidden rubric, sha256 " in written
    assert secret not in json.dumps(ranking.to_dict())
    assert ranking.to_dict()["rubric_sha256"] == pairwise_judge._digest(secret)


# ── a Task scorer ───────────────────────────────────────────────────────────


class Greetings(tasks.Dataset):
    inputs = ("question",)

    def __init__(self) -> None:
        self.rows = [{"id": "q1", "question": "Greet the reader.", "baseline": "hi"}]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def _verify(tmp_path: Path, scorer: Any, reply: str, part: str | None) -> Any:
    task = tasks.Task(Greetings(), scorer=scorer)
    workspace = tmp_path / f"pass-{part}"
    workspace.mkdir(parents=True)
    (workspace / "answer.txt").write_text(reply)
    return task.verify(task.instances()[0], workspace, part=part, seed=7), workspace


@pytest.mark.parametrize("reply, score, passed", [
    ("Hello there, dear reader!", 1.0, True),   # preferred over the baseline both ways
    ("hi", 0.5, False),                          # as good as it: a tie, not a pass
    ("hlo", 0.0, False),                         # the baseline preferred both ways
])
def test_a_task_scores_an_item_by_comparing_its_reply_with_a_reference(
        tmp_path, reply, score, passed):
    def decide(a: str, b: str) -> str:
        rank = {"Hello there, dear reader!": 2, "hi": 1, "hlo": 0}
        ra, rb = (next(v for k, v in rank.items() if f"\n{k}\n" in s) for s in (a, b))
        return "A" if ra > rb else "B" if rb > ra else "tie"

    client = Judge(decide)
    scorer = judge_scorer(RUBRIC, reference="baseline",
                          context=lambda item: item["question"], client=client)
    result, workspace = _verify(tmp_path, scorer, reply, "train")
    assert (result.score, result.passed, result.prediction) == (score, passed, reply)
    assert all("Greet the reader." in c["prompt"] for c in client.log)
    lines = _lines(workspace / ".refactory" / "judge_trace.jsonl")
    assert [line["type"] for line in lines] == ["model_call", "model_call", "decision"]
    assert {(c["node"], c["role"]) for c in client.log} == {("judge", "judge")}


def test_a_val_item_is_scored_by_the_val_judge(tmp_path):
    client = Judge(_prefers("dear"))
    scorer = judge_scorer(RUBRIC, reference="baseline", client=lambda: client)
    result, workspace = _verify(tmp_path, scorer, "Hello there, dear reader!", "val")
    assert result.score == 1.0
    assert {(c["node"], c["role"]) for c in client.log} == {("judge_val", "judge")}
    lines = _lines(workspace / ".refactory" / "judge_trace.jsonl")
    assert {line["step_type"] for line in lines} == {"judge_val", "judge_val_ranking"}


def test_a_judgement_with_no_verdict_fails_the_item_loudly(tmp_path):
    scorer = judge_scorer(RUBRIC, reference="baseline",
                          client=Judge(lambda a, b: RuntimeError("down")))
    with no_retry_waits(), pytest.raises(JudgeError, match="no verdict on item 'q1'"):
        _verify(tmp_path, scorer, "Hello", "train")
    missing = judge_scorer(RUBRIC, reference="nothing_here", client=Judge(_prefers("x")))
    with pytest.raises(tasks.TaskError, match="no reference"):
        _verify(tmp_path, missing, "Hello", "val")


def test_a_scorer_that_names_no_part_is_called_as_before(tmp_path):
    """The part reaches only a scorer that names it; one written before takes
    ``(item, output)`` -- with ``**kwargs`` too, or a ``seed`` default of its own -- and is
    called exactly so."""
    seen: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def plain(item, output):
        seen.append(("plain", (item["id"], output.reply), {}))
        return 1.0

    def loose(item, output, **kwargs):
        seen.append(("loose", (item["id"], output.reply), kwargs))
        return 1.0

    def seeded(item, output, seed=42):
        seen.append(("seeded", (item["id"], output.reply), {"seed": seed}))
        return 1.0

    def named(item, output, *, part=None):
        seen.append(("named", (item["id"], output.reply), {"part": part}))
        return 1.0

    for scorer in (plain, loose, seeded, named):
        result, workspace = _verify(tmp_path / scorer.__name__, scorer, "hey", "val")
        assert result.score == 1.0
    assert seen == [("plain", ("q1", "hey"), {}), ("loose", ("q1", "hey"), {}),
                    ("seeded", ("q1", "hey"), {"seed": 42}),
                    ("named", ("q1", "hey"), {"part": "val"})]
