"""Capability parity tests for the five SpreadsheetBench tasks on the Dataset + Task API.

Each task's capability answers are checked against the literals recorded from origin/main.
A change to any flag, grader_fields, or graded_files in the source is a test failure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from refactory_dsh.task import (
    ToolEnvironment,
    graded_files as graded_files_fn,
    integrity_declaration,
    item_metadata_reader,
    load_task,
    offers_train_feedback,
    reply_judge,
    task_item_files,
    task_tool_environment,
)
from refactory_dsh.tasks import Dataset, Task as DsTask

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures" / "task_parity"

# ── origin/main's answers, recorded once ────────────────────────────────
#
# Every value below was obtained by running the same calls on origin/main's
# code with the fixture data.  A test that fails means the migrated task
# disagrees with origin/main.

EXPECTED = {
    "SpreadsheetBenchTask": {
        "ref": "refactory_packages.spreadsheetbench.tasks:SpreadsheetBenchTask",
        "offers_train_feedback": True,
        "reply_judge": None,
        "graded_files": ("pred.xlsx", "final.json"),
        "item_files": {"input": "item/input.xlsx"},
        "tool_env_private_tmp": False,
        "integrity": {"policy": {}, "allowances": {}},
        "item_meta_keys": ["task_type"],
        "item_context_reader": False,
        "grader_fields": ["exclude", "gold_path", "input_path"],
    },
    "SpreadsheetBenchAgentTask": {
        "ref": "refactory_packages.spreadsheetbench.tasks:SpreadsheetBenchAgentTask",
        "offers_train_feedback": True,
        "reply_judge": None,
        "graded_files": ("pred.xlsx", "final.json"),
        "item_files": {"input": "item/input.xlsx"},
        "tool_env_private_tmp": False,
        "integrity": {"policy": {}, "allowances": {}},
        "item_meta_keys": ["task_type"],
        "item_context_reader": True,
        "grader_fields": ["exclude", "gold_path", "input_path"],
    },
    "SpreadsheetBenchV2Task": {
        "ref": "refactory_packages.spreadsheetbench_v2.tasks:SpreadsheetBenchV2Task",
        "offers_train_feedback": False,
        "reply_judge": None,
        "graded_files": ("pred.xlsx", "final.json"),
        "item_files": {"input": "item/input.xlsx"},
        "tool_env_private_tmp": False,
        "integrity": {"policy": {}, "allowances": {}},
        "item_meta_keys": ["category"],
        "item_context_reader": True,
        "grader_fields": ["gold_path", "input_path"],
    },
    "SpreadsheetBenchV2SweTask": {
        "ref": "refactory_packages.spreadsheetbench_v2.tasks:SpreadsheetBenchV2SweTask",
        "offers_train_feedback": False,
        "reply_judge": None,
        "graded_files": ("pred.xlsx", "final.json"),
        "item_files": {"input": "item/input.xlsx"},
        "tool_env_private_tmp": True,
        "integrity": {"policy": {}, "allowances": {}},
        "item_meta_keys": ["category"],
        "item_context_reader": True,
        "grader_fields": ["gold_path", "input_path"],
    },
    "SpreadsheetBenchV2StepsTask": {
        "ref": "refactory_packages.spreadsheetbench_v2.tasks:SpreadsheetBenchV2StepsTask",
        "offers_train_feedback": False,
        "reply_judge": None,
        "graded_files": ("pred.xlsx", "final.json"),
        "item_files": {"input": "item/input.xlsx"},
        "tool_env_private_tmp": True,
        "integrity": {"policy": {}, "allowances": {}},
        "item_meta_keys": ["category"],
        "item_context_reader": True,
        "grader_fields": ["gold_path", "input_path"],
    },
}

SAMPLE_META = {"task_type": "cell_level", "category": "Debugging", "other": "x"}


def _graph_state(task_ref: str) -> dict:
    from refactory_dsh import nn
    from refactory_dsh.nn.executor import CURRENT_ITEM

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=task_ref,
    ))
    graph.add(nn.Node("work", "op", call="loop_ops:noop", reads=(CURRENT_ITEM,)))
    graph.connect("data", "work")
    return {"graph": graph.to_state()}


def _setup_fake_lo(tmp_path, monkeypatch):
    from sb2_fakes import make_fake_lo
    from refactory_packages.spreadsheetbench import recalc
    folder = make_fake_lo(tmp_path / "fake-lo")
    monkeypatch.setenv(recalc.SOFFICE_ENV, str(folder / "soffice"))


# ---------------------------------------------------------------------------
# Parametrised parity: one test per capability × task
# ---------------------------------------------------------------------------

SB_V1_TASKS = ["SpreadsheetBenchTask", "SpreadsheetBenchAgentTask"]
SB_V2_TASKS = ["SpreadsheetBenchV2Task", "SpreadsheetBenchV2SweTask", "SpreadsheetBenchV2StepsTask"]
ALL_TASKS = SB_V1_TASKS + SB_V2_TASKS


@pytest.fixture(autouse=True)
def _sb_env(request, tmp_path, monkeypatch):
    monkeypatch.setenv("SB_DATA", str(FIXTURES / "spreadsheetbench" / "data"))
    monkeypatch.setenv("SB_MANIFEST", str(FIXTURES / "spreadsheetbench" / "data" / "manifest.json"))
    monkeypatch.setenv("SB_GRADER", "cached")
    monkeypatch.setenv("SB2_DATA", str(FIXTURES / "spreadsheetbench_v2" / "data"))
    monkeypatch.setenv("SB2_MANIFEST", str(FIXTURES / "spreadsheetbench_v2" / "data" / "manifest.json"))
    _setup_fake_lo(tmp_path, monkeypatch)


@pytest.mark.parametrize("task_name", ALL_TASKS)
class TestCapabilityParity:
    """Each capability answer must match origin/main's literal."""

    def test_offers_train_feedback(self, task_name):
        exp = EXPECTED[task_name]
        state = _graph_state(exp["ref"])
        assert offers_train_feedback(state) is exp["offers_train_feedback"]

    def test_reply_judge(self, task_name):
        exp = EXPECTED[task_name]
        state = _graph_state(exp["ref"])
        rj = reply_judge(state)
        if exp["reply_judge"] is None:
            assert rj is None
        else:
            assert rj is not None

    def test_graded_files(self, task_name):
        exp = EXPECTED[task_name]
        state = _graph_state(exp["ref"])
        assert graded_files_fn(state) == exp["graded_files"]

    def test_item_files(self, task_name):
        exp = EXPECTED[task_name]
        assert dict(task_item_files(exp["ref"])) == exp["item_files"]

    def test_tool_environment(self, task_name):
        exp = EXPECTED[task_name]
        env = task_tool_environment(exp["ref"])
        assert env is not None
        assert isinstance(env, ToolEnvironment)
        assert env.private_tmp is exp["tool_env_private_tmp"]

    def test_integrity_declaration(self, task_name):
        exp = EXPECTED[task_name]
        state = _graph_state(exp["ref"])
        assert integrity_declaration(state) == exp["integrity"]

    def test_item_metadata(self, task_name):
        exp = EXPECTED[task_name]
        state = _graph_state(exp["ref"])
        reader = item_metadata_reader(state)
        assert reader is not None
        result = reader({"metadata": SAMPLE_META})
        assert sorted(result.keys()) == exp["item_meta_keys"]

    def test_item_context_reader(self, task_name):
        exp = EXPECTED[task_name]
        state = _graph_state(exp["ref"])
        ctx_reader = item_metadata_reader(state, context=True)
        if exp["item_context_reader"]:
            assert ctx_reader is not None
        else:
            assert ctx_reader is None

    def test_grader_fields(self, task_name):
        exp = EXPECTED[task_name]
        task = load_task(exp["ref"])
        task.instances()
        assert sorted(task.grader_fields) == exp["grader_fields"]

    def test_is_dataset_api(self, task_name):
        exp = EXPECTED[task_name]
        task = load_task(exp["ref"])
        assert isinstance(task, DsTask)
        assert task._dataset_api is True


# ---------------------------------------------------------------------------
# reference_output
# ---------------------------------------------------------------------------


class TestReferenceOutput:

    def test_sb_v1_reference_output(self):
        task = load_task(EXPECTED["SpreadsheetBenchTask"]["ref"])
        for inst in task.instances():
            item = {"id": inst.id, **inst.metadata}
            ref = task._dataset.reference_output(item)
            gold = inst.metadata.get("gold_path", "")
            if gold:
                assert ref is not None
                assert "pred.xlsx" in ref
            else:
                assert ref is None

    def test_sb_v2_reference_output(self):
        task = load_task(EXPECTED["SpreadsheetBenchV2Task"]["ref"])
        for inst in task.instances():
            item = {"id": inst.id, **inst.metadata}
            ref = task._dataset.reference_output(item)
            assert ref is not None
            assert ref["pred.xlsx"] == Path(inst.metadata["gold_path"])

    def test_v2_excluded_accessible(self):
        task = load_task(EXPECTED["SpreadsheetBenchV2Task"]["ref"])
        task.instances()
        assert isinstance(task.excluded, dict)


# ---------------------------------------------------------------------------
# Task check + reference_output integration
# ---------------------------------------------------------------------------


class TestTaskCheckReferenceOutput:

    def test_reference_output_found(self):
        from refactory_dsh.task_check import _get_reference_output

        ref = EXPECTED["SpreadsheetBenchV2Task"]["ref"]
        task = load_task(ref)
        instances = task.instances()
        assert len(instances) > 0
        item = {"id": instances[0].id, **instances[0].metadata}
        output = _get_reference_output(task, item)
        assert output is not None
        assert isinstance(output, dict)
        assert "pred.xlsx" in output

    def test_wrong_gold_fails_task_check(self, tmp_path):
        from refactory_dsh.task import TASKS, register_task
        from refactory_dsh.task_check import run_checks

        ref = EXPECTED["SpreadsheetBenchV2Task"]["ref"]
        task = load_task(ref)
        task.instances()

        wrong_gold = tmp_path / "wrong_gold.xlsx"
        wrong_gold.write_bytes(b"PK\x03\x04not a real xlsx")

        orig_ref_output = type(task._dataset).reference_output

        def wrong_ref_output(self_ds, item):
            return {"pred.xlsx": wrong_gold}

        try:
            type(task._dataset).reference_output = wrong_ref_output
            name = "sb2_wrong_gold_test"
            register_task(name, type(task))
            report = run_checks(name, task=task, items_limit=1)
        finally:
            type(task._dataset).reference_output = orig_ref_output
            TASKS.pop(name, None)

        ref_check = next(c for c in report.checks if c.name == "reference_scoring")
        assert ref_check.status == "FAIL", (
            f"expected FAIL, got {ref_check.status}: {ref_check.message}"
        )
