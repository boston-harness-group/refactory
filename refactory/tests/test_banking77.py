"""Tests for the Banking77 intent-classification task (refactory_packages.banking77)."""
from __future__ import annotations

from typing import Any

import pytest

from refactory_dsh import nn
from refactory_dsh.task import node_item
from refactory_dsh.tasks import ScorerOutput, answer_match


# ── dataset ───────────────────────────────────────────────────────────


def test_dataset_loads_480_items():
    from refactory_packages.banking77.tasks import Banking77Task

    task = Banking77Task()
    instances = task.instances()
    assert len(instances) == 480


def test_dataset_items_have_expected_fields():
    from refactory_packages.banking77.tasks import Banking77Task

    task = Banking77Task()
    for inst in task.instances():
        item = {"id": inst.id, **inst.metadata}
        assert "message" in item
        assert "answer" in item
        assert item["answer"] in {
            "balance_not_updated_after_bank_transfer",
            "card_not_working",
            "card_payment_not_recognised",
            "compromised_card",
            "contactless_not_working",
            "declined_card_payment",
            "declined_transfer",
            "failed_transfer",
            "pending_card_payment",
            "pending_transfer",
            "transfer_not_received_by_recipient",
            "virtual_card_not_working",
        }


def test_dataset_40_per_intent():
    from refactory_packages.banking77.tasks import Banking77Task

    task = Banking77Task()
    counts: dict[str, int] = {}
    for inst in task.instances():
        label = inst.metadata["answer"]
        counts[label] = counts.get(label, 0) + 1
    assert len(counts) == 12
    for label, count in counts.items():
        assert count == 40, f"{label}: expected 40, got {count}"


# ── splits ────────────────────────────────────────────────────────────


def test_splits_disjoint_and_deterministic():
    from refactory_packages.banking77.tasks import Banking77Task

    task = Banking77Task()
    manifest = task.parts_manifest()
    assert manifest is not None
    train = set(manifest["train"])
    val = set(manifest["val"])
    test = set(manifest["test"])
    assert len(train) + len(val) + len(test) == 480
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0


def test_splits_each_has_items():
    from refactory_packages.banking77.tasks import Banking77Task

    task = Banking77Task()
    manifest = task.parts_manifest()
    for part_name in ("train", "val", "test"):
        assert len(manifest[part_name]) > 0, f"{part_name} split is empty"


# ── answer hidden from nodes ──────────────────────────────────────────


def test_answer_hidden_from_nodes():
    from refactory_packages.banking77.tasks import Banking77Task

    task = Banking77Task()
    for inst in task.instances():
        item = {"id": inst.id, **inst.metadata}
        visible = node_item(item, task)
        assert "answer" not in visible, f"answer leaked in item {inst.id}"
        assert "message" in visible


# ── scorer ────────────────────────────────────────────────────────────


def test_scorer_exact_match():
    item = {"answer": "card_not_working"}
    v = answer_match(item, ScorerOutput(reply="card_not_working", files={}))
    assert v.score == 1.0 and v.passed


def test_scorer_case_insensitive():
    item = {"answer": "card_not_working"}
    v = answer_match(item, ScorerOutput(reply="Card_Not_Working", files={}))
    assert v.score == 1.0 and v.passed


def test_scorer_wrong_intent():
    item = {"answer": "card_not_working"}
    v = answer_match(item, ScorerOutput(reply="declined_card_payment", files={}))
    assert v.score == 0.0 and not v.passed


# ── task check ────────────────────────────────────────────────────────


@pytest.mark.slow
def test_task_check():
    from refactory_dsh.task_check import run_checks

    report = run_checks("refactory_packages.banking77.tasks:Banking77Task")
    for check in report.checks:
        assert check.status in ("PASS", "SKIP"), (
            f"check {check.name!r} {check.status}: {check.message}"
        )


# ── mode validates ────────────────────────────────────────────────────


def test_mode_validates():
    from refactory_packages.banking77.mode import Route

    mode = Route()
    state = mode.state_dict()
    errors = nn.validate_state(state)
    assert not errors, errors


def test_solve_node_tool_policy_none():
    from refactory_packages.banking77.mode import Route

    mode = Route()
    graph = mode.graph()
    assert graph.nodes["solve"].tool_policy == "none"


def test_data_node_parallelism_8():
    from refactory_packages.banking77.mode import Route

    mode = Route()
    graph = mode.graph()
    assert graph.nodes["data"].parallelism_knob == "data_parallelism"
    knobs = mode.parameters()
    assert knobs["data_parallelism"].default == 8


# ── end-to-end walker ────────────────────────────────────────────────


class _FakeModel:
    def __init__(self, answer: str = "wrong_intent") -> None:
        self.answer = answer

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        return self.answer

    def with_tool_policy(self, policy: Any) -> "_FakeModel":
        return self

    def route(self) -> dict[str, Any]:
        return {"model": "fake", "max_turns": 1}


class _CorrectModel:
    def __init__(self) -> None:
        from refactory_packages.banking77.tasks import Banking77Task

        task = Banking77Task()
        self._lookup: dict[str, str] = {}
        for inst in task.instances():
            self._lookup[inst.metadata["message"]] = inst.metadata["answer"]

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        for msg, answer in self._lookup.items():
            if msg in prompt:
                return answer
        return "unknown"

    def with_tool_policy(self, policy: Any) -> "_CorrectModel":
        return self

    def route(self) -> dict[str, Any]:
        return {"model": "fake", "max_turns": 1}


@pytest.fixture
def one_item_per_intent(monkeypatch) -> list[str]:
    """The task cut to its first item of each intent, so a run walks 12 items (more than
    its 8 at a time) and not all 480; the test below takes every item."""
    from refactory_packages.banking77 import tasks

    first: dict[str, dict[str, Any]] = {}
    for row in tasks._load_rows():
        first.setdefault(row["answer"], row)
    monkeypatch.setattr(tasks, "_load_rows", lambda: tuple(first.values()))
    return sorted(row["id"] for row in first.values())


def test_every_item_is_asked_about_and_scored(tmp_path):
    """All 480, through the mode's own prepare step, prompt and scorer in this process:
    the message is in the prompt, its answer scores 1 and a wrong one 0."""
    from refactory_dsh.nn.executor import RunContext, render
    from refactory_packages.banking77 import ops
    from refactory_packages.banking77.mode import Route
    from refactory_packages.banking77.tasks import Banking77Task

    task, model = Banking77Task(), _CorrectModel()
    solve, instruction = Route().graph().nodes["solve"], Route.declare()["instruction"].default
    scores = []
    for inst in task.instances():
        item = {"id": inst.id, **inst.metadata}
        ctx = RunContext(tmp_path, knobs={"instruction": instruction})
        ctx.write_json("current_item.json", node_item(item, task))
        ctx.facts.update(ops.prepare(ctx))
        prompt = render(solve.prompt_template, ctx)
        assert item["message"] in prompt, inst.id
        scores.append([answer_match(item, ScorerOutput(reply=reply, files={})).score
                       for reply in (model.complete(prompt), "wrong_intent")])
    assert scores == [[1.0, 0.0]] * 480


def test_walker_correct_answer(tmp_path, one_item_per_intent):
    from refactory_packages.banking77.mode import Route

    mode = Route()
    model = _CorrectModel()
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error
    scores = [e["score"] for e in result.facts.get("item_scores", [])]
    assert scores == [1.0] * 12, f"not all scores 1.0: {scores}"
    assert sorted(e["id"] for e in result.facts["item_scores"]) == one_item_per_intent


def test_walker_wrong_answer(tmp_path, one_item_per_intent):
    from refactory_packages.banking77.mode import Route

    mode = Route()
    model = _FakeModel("wrong_intent")
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error
    scores = [e["score"] for e in result.facts.get("item_scores", [])]
    assert scores == [0.0] * 12, f"unexpected non-zero scores: {scores}"


def test_instruction_lists_every_intent():
    """The naive instruction names all 12 labels, so a dropped intent can't go unnoticed."""
    from refactory_packages.banking77.mode import Route
    from refactory_packages.banking77.tasks import INTENTS

    instruction = Route.declare()["instruction"].default
    assert len(INTENTS) == 12
    for intent in INTENTS:
        assert intent in instruction, intent


def test_card_keeps_the_qid_ids():
    """The TOML card names `id = "qid"`; its items keep those ids, the same as the class's."""
    from pathlib import Path

    from refactory_dsh.tasks import load_card
    from refactory_packages.banking77.tasks import Banking77Task

    card = load_card(Path(__file__).parents[1] / "refactory_packages" / "banking77" / "task.toml")
    card_ids = [item.id for item in card.instances()]
    class_ids = [item.id for item in Banking77Task().instances()]
    assert card_ids[:3] == ["b77_000", "b77_001", "b77_002"]
    assert sorted(card_ids) == sorted(class_ids)


def test_cache_isolation():
    """Mutating one dataset instance's items must not affect a new instance."""
    from refactory_packages.banking77.tasks import Banking77Dataset

    ds1 = Banking77Dataset()
    ds1[0]["message"] = "MUTATED"
    ds2 = Banking77Dataset()
    assert ds2[0]["message"] != "MUTATED"


def test_splits_balanced_by_intent():
    """Stratified by the answer: every intent has the same count (to within one) in each split."""
    from collections import Counter

    from refactory_packages.banking77.tasks import Banking77Task

    import json
    from pathlib import Path

    task = Banking77Task()
    manifest = task.parts_manifest()
    data = Path(__file__).parents[1] / "refactory_packages" / "banking77" / "data.jsonl"
    answer = {row["qid"]: row["answer"] for row in map(json.loads, data.read_text().splitlines()) if row}
    for part in ("train", "val", "test"):
        counts = Counter(answer[i] for i in manifest[part])
        assert len(counts) == 12, part
        assert max(counts.values()) - min(counts.values()) <= 1, (part, counts)
