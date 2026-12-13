"""The send-back messages a builder sees carry the cause, not just the fact.

Each test fails when its enrichment is reverted:
  - ``_all_failed_detail`` includes per-item error excerpts.
  - ``_strip_pydantic_urls`` keeps the validation message, drops the URL.
  - ``smoke_failure`` appends advice when a Task lies in the builder's own package.
"""
from __future__ import annotations

import pytest

# ── issue 1: all-items-failed with per-item detail ──────────────────────────


def test_all_failed_detail_shows_item_errors():
    from refactory_dsh.items import _all_failed_detail

    records = [
        {"id": "item_a", "error_text": "line1\nTypeError: int is not callable"},
        {"id": "item_b", "error_text": "ValueError: bad input"},
    ]
    msg = _all_failed_detail("data", 2, records)
    assert msg.startswith("data: all 2 items failed")
    assert "item_a: TypeError: int is not callable" in msg
    assert "item_b: ValueError: bad input" in msg


def test_all_failed_detail_limits_to_three_items():
    from refactory_dsh.items import _all_failed_detail

    records = [{"id": f"i{n}", "error_text": f"err{n}"} for n in range(5)]
    msg = _all_failed_detail("node", 5, records)
    assert "i0: err0" in msg
    assert "i2: err2" in msg
    assert "i3" not in msg.split("; and ")[0]
    assert "and 2 more" in msg


def test_all_failed_detail_no_records():
    from refactory_dsh.items import _all_failed_detail

    msg = _all_failed_detail("data", 3, [])
    assert msg == "data: all 3 items failed"


def test_all_failed_detail_trims_long_error():
    from refactory_dsh.items import _all_failed_detail

    records = [{"id": "x", "error_text": "E" * 300}]
    msg = _all_failed_detail("data", 1, records)
    item_part = msg.split("; ", 1)[1]
    assert len(item_part.split(": ", 1)[1]) <= 200


def test_all_failed_walker_includes_item_errors(tmp_path):
    """The walker's all-items-failed error names each item's reason."""
    from refactory_dsh import task as task_module
    from refactory_dsh.nn.executor import CURRENT_ITEM, execute

    class AllFailTask(task_module.Task):
        name = "sendback_all_fail"

        def instances(self):
            return [
                task_module.TaskInstance(id="x"),
                task_module.TaskInstance(id="y"),
            ]

        def setup(self, instance, workspace):
            pass

        def verify(self, instance, workspace):
            raise ValueError(f"{instance.id} broke")

    task_module.register_task("sendback_all_fail", AllFailTask)
    from refactory_dsh import nn

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        task_ref="sendback_all_fail", writes=(CURRENT_ITEM,),
        produces=("item_scores",),
    ))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item",
                       reads=(CURRENT_ITEM,), writes=("seen.json",),
                       produces=("seen",)))
    graph.add(nn.Node("report", "op", call="loop_ops:write_best",
                       writes=("best.json",), produces=("best",)))
    graph.connect("data", "report")

    result = execute(graph, tmp_path / "run")
    assert result.exit_ok is False
    error = (result.error or "").lower()
    assert "all" in error and "failed" in error
    assert "broke" in error


def test_all_failed_spine_cli_includes_item_errors(tmp_path):
    """The items CLI (spine path) all-items-failed includes per-item errors."""
    from refactory_dsh import items, task as task_module
    from refactory_dsh.nn import Graph, Node

    class SpineFail(task_module.Task):
        name = "sendback_spine_fail"

        def instances(self):
            return [
                task_module.TaskInstance(id="a", metadata={"split": "train"}),
                task_module.TaskInstance(id="b", metadata={"split": "train"}),
            ]

        def setup(self, instance, workspace):
            pass

        def verify(self, instance, workspace):
            raise ValueError(f"{instance.id} crashed")

    task_module.register_task("sendback_spine_fail", SpineFail)

    graph = Graph()
    graph.add(Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                    task_ref="sendback_spine_fail", produces=("item_scores",)))
    graph.add(Node("work", "op", call="loop_ops:record_item",
                    reads=("current_item.json",), writes=("seen.json",),
                    produces=("seen",)))
    graph.connect("data", "work")

    state = {"graph": graph.to_state(), "knobs": {}}
    from refactory_dsh.lowering import write_declarations
    write_declarations(state, tmp_path)

    declared = items.data_node(tmp_path, "data")

    items.command_begin(declared, tmp_path, 0)
    items.command_end(declared, tmp_path, 0)

    items.command_begin(declared, tmp_path, 1)
    with pytest.raises(items.AllItemsFailedError, match="crashed"):
        items.command_end(declared, tmp_path, 1)


# ── issue 2: pydantic URL-only errors ───────────────────────────────────────


def test_strip_pydantic_urls_keeps_validation_message():
    from refactory_dsh.sandbox import _strip_pydantic_urls

    lines = [
        "Traceback (most recent call last):",
        '  File "...", line 42, in <module>',
        "pydantic_core._pydantic_core.ValidationError: 2 validation errors for FnNode",
        "command",
        "  Field required [type=missing, input_value={}]",
        "    For further information visit https://errors.pydantic.dev/2.10/v/missing",
        "writes",
        "  Input should be a valid set [type=set_type]",
        "    For further information visit https://errors.pydantic.dev/2.10/v/set_type",
    ]
    result = _strip_pydantic_urls(lines)
    assert "Field required" in result
    assert "Input should be a valid set" in result
    assert "errors.pydantic.dev" not in result
    assert "For further information" not in result


def test_sandbox_problem_strips_pydantic_url():
    from refactory_dsh.sandbox import SandboxResult

    stderr = (
        "Traceback (most recent call last):\n"
        '  File "mode.py", line 10\n'
        "pydantic_core._pydantic_core.ValidationError: 1 validation error for FnNode\n"
        "command\n"
        "  Field required [type=missing]\n"
        "    For further information visit https://errors.pydantic.dev/2.10/v/missing\n"
    )
    result = SandboxResult(ok=False, returncode=1, stderr=stderr)
    msg = result.problem()
    assert "Field required" in msg
    assert "errors.pydantic.dev" not in msg


# ── issue 3: TaskError advice for model-written package ─────────────────────


def test_smoke_failure_adds_task_advice():
    """smoke_failure's detail for a shield refusal includes the Task advice."""
    from refactory_dsh.create_ops import _enrich_shield_refusal

    detail = (
        "ValueError: the new mode did not finish a run with a model: data: "
        "TaskError: the task card /x/y/card.toml lies in a package a model "
        "wrote, so it (and a scorer beside it) is that package's code, which "
        "runs only behind the shield (refactory_dsh.shielded_package)"
    )
    enriched = _enrich_shield_refusal(detail)
    assert "create --task" in enriched
    assert "source_path" in enriched
    assert enriched.startswith(detail)


def test_smoke_failure_no_advice_for_other_errors():
    """The Task advice is not appended to unrelated errors."""
    from refactory_dsh.create_ops import _enrich_shield_refusal

    detail = "ValueError: the new mode did not finish a run: data: all 3 items failed"
    assert _enrich_shield_refusal(detail) == detail
