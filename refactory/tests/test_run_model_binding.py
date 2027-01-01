"""A model client the run's own code builds in the walker's process takes the run's model
context (`op_model.running`, `op_model.bound`), as a node command does on the spine.

A Task scorer that asks a judge (`pairwise_judge.judge_scorer`) builds its own client,
``DshModelClient()``, in the walker's process, where no ``REFACTORY_WORKER_CONTEXT`` is set:
it took its route and DSH home from the environment's defaults, not from the run's chosen
route (``--provider``/``--model``) and DSH home. The walker now binds the run's context for
the walk; a client built outside a walk, or with an explicit context in its environment,
resolves as it always did. No model is reached: each client's ``_complete`` is replaced.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import nn, op_model, tasks
from refactory_dsh.model import DshModelClient
from refactory_dsh.nn.executor import execute

#: The environment's default route, as a person's shell or project sets it.
DEFAULT = {"provider": "anthropic", "model": "claude-sonnet-5-5"}
#: Each run's own chosen route (``--provider``/``--model``).
RUN = {"provider": "deepseek-official", "model": "deepseek-flash"}
OTHER = {"provider": "anthropic", "model": "claude-opus-5-5"}


class _Asked(tasks.Dataset):
    inputs = ("question",)

    def __init__(self, tag: str) -> None:
        self.rows = [{"id": f"{tag}{n}", "question": f"Greet {tag}.", "baseline": "hi"}
                     for n in (1, 2)]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:  # type: ignore[type-arg]
        return self.rows[index]


def _task(tag: str) -> str:
    """A Task whose items the pairwise judge scores on its default client; its name."""
    from refactory_dsh.pairwise_judge import judge_scorer
    from refactory_dsh.task import register_task

    class Judged(tasks.Task):
        name = f"judged_on_the_run_s_route_{tag}"

        def __init__(self) -> None:
            super().__init__(_Asked(tag), scorer=judge_scorer(
                "Prefer a warm greeting.", reference="baseline",
                context=lambda item: item["question"]))

    register_task(Judged.name, Judged)
    return Judged.name


def _graph(task: str, parallelism: int = 1) -> nn.Graph:
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                      writes=("current_item.json",), produces=("item_scores",),
                      task_ref=task, parallelism=parallelism))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item", reads=("current_item.json",),
                      writes=("seen.json",), produces=("seen",)))
    return graph


def _client(route: dict[str, str], home: Path) -> DshModelClient:
    return DshModelClient(provider=route["provider"], model=route["model"], dsh_home=home)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, str]]:
    """Every completion a client made, with its route and DSH home: the environment names
    ``DEFAULT`` and a DSH home of its own, and carries no worker context."""
    monkeypatch.setenv("REFACTORY_MODEL_PROVIDER", DEFAULT["provider"])
    monkeypatch.setenv("REFACTORY_MODEL_ID", DEFAULT["model"])
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "env-dsh"))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    made: list[dict[str, str]] = []

    def complete(self, prompt, *, system="", workdir=None, target_workdir=None):  # type: ignore[no-untyped-def]
        made.append({"provider": self._provider, "model": self._model,
                     "home": str(self._dsh_home), "prompt": prompt})
        return '{"winner": "tie"}'

    monkeypatch.setattr(DshModelClient, "_complete", complete)
    return made


def _route(call: dict[str, str]) -> tuple[str, str, str]:
    return call["provider"], call["model"], call["home"]


@pytest.mark.parametrize("parallelism", [1, 2], ids=["in turn", "in parallel"])
def test_a_judge_scorer_s_own_client_calls_on_the_run_s_route_and_dsh_home(
        tmp_path, calls, parallelism):
    """The run's route and DSH home differ from the environment's defaults: every call of
    the judge a scorer builds in the walker's process, on the walker's thread and on the
    threads a data pass starts, is on the run's."""
    home = tmp_path / "run-dsh"
    result = execute(_graph(_task("a"), parallelism), tmp_path / "run", model=_client(RUN, home))
    assert result.exit_ok, result.error
    assert len(calls) == 4, "each item's two comparisons"
    assert {_route(call) for call in calls} == {(RUN["provider"], RUN["model"], str(home))}


def test_outside_a_walk_a_bare_client_resolves_as_before(tmp_path, calls):
    """No walk binds a context: a bare client takes the environment's route and DSH home,
    before a walk and after one ends, and nothing is bound."""
    before = DshModelClient().context()
    assert op_model.bound() == {}
    assert (before["provider"], before["model"], before["dsh_home"]) == (
        DEFAULT["provider"], DEFAULT["model"], str(tmp_path / "env-dsh"))
    with op_model.running(_client(RUN, tmp_path / "run-dsh")):
        assert DshModelClient().context()["provider"] == RUN["provider"]
    assert op_model.bound() == {}
    assert DshModelClient().context() == before


def test_an_explicit_worker_context_wins_over_the_walk_s(tmp_path, calls, monkeypatch):
    """A client whose environment names a worker context (an op handed one, a node command
    on the spine) takes that one, in a walk too."""
    handed = _client(OTHER, tmp_path / "handed-dsh").context()
    monkeypatch.setenv("REFACTORY_WORKER_CONTEXT", json.dumps(handed))
    with op_model.running(_client(RUN, tmp_path / "run-dsh")):
        context = DshModelClient().context()
    assert (context["provider"], context["model"], context["dsh_home"]) == (
        OTHER["provider"], OTHER["model"], str(tmp_path / "handed-dsh"))


def test_two_walks_on_two_threads_each_call_on_their_own_run_s_route(tmp_path, calls, monkeypatch):
    """Two walks at once, on two threads, each with its own run's model: every judge call of
    each is on its own run's route and DSH home, while both are judging."""
    met = threading.Barrier(2, timeout=60)
    first: set[str] = set()
    lock = threading.Lock()
    complete = DshModelClient._complete

    def meeting(self, prompt, **kwargs):  # type: ignore[no-untyped-def]
        tag = "a" if "Greet a." in prompt else "b"
        with lock:
            wait = tag not in first
            first.add(tag)
        if wait:
            met.wait()  # both walks are inside a judge call at once
        return complete(self, prompt, **kwargs)

    monkeypatch.setattr(DshModelClient, "_complete", meeting)
    homes = {"a": tmp_path / "a-dsh", "b": tmp_path / "b-dsh"}
    routes = {"a": RUN, "b": OTHER}
    results: dict[str, Any] = {}

    def walk(tag: str) -> None:
        results[tag] = execute(_graph(_task(tag)), tmp_path / f"run-{tag}",
                               model=_client(routes[tag], homes[tag]))

    threads = [threading.Thread(target=walk, args=(tag,)) for tag in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert all(results[tag].exit_ok for tag in ("a", "b")), results
    for tag in ("a", "b"):
        seen = {_route(call) for call in calls if f"Greet {tag}." in call["prompt"]}
        assert seen == {(routes[tag]["provider"], routes[tag]["model"], str(homes[tag]))}, tag
