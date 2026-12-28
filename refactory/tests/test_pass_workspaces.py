"""A finished pass of an outer-loop evaluation gives up its steps' workspaces.

A sealed step's workspace stays where it worked once its files are collected
(``.refactory/workspaces/<step>/scratch-N.collected``): the copies of what it read, its
tool folders and caches. Nothing reads it after the item's record is written, and a
search holds hundreds of megabytes of them. `items.mark_pass_complete` removes them for a
pass of a run the outer loop named a part for (``subset.json``); what the pass keeps is
its files, records, receipts, session logs, earlier visits and handed files, and each
step's dispatch record.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

import test_hand_on as hand_on
import test_spreadsheetbench_v2_steps as steps
from refactory_dsh import items
from refactory_dsh import task as task_module
from refactory_dsh import workspace as workspaces
from refactory_dsh.evaluators import WalkerEvaluator
from refactory_packages.spreadsheetbench_v2 import steps_mode
from test_hand_on import run, sdk  # noqa: F401 - fixtures
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_agent import _claude, needs_adapter
from test_spreadsheetbench_v2 import PARTS, fake_lo, sb2_data, sb2_env  # noqa: F401 - fixtures
from test_spreadsheetbench_v2_steps import needs_linux
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture


def _folders(pass_dir: Path) -> list[str]:
    """The folders left under the pass's step workspaces."""
    base = pass_dir / workspaces.ROOT
    return sorted(str(path.relative_to(base)) for step in base.iterdir()
                  if step.is_dir() and not step.is_symlink()
                  for path in step.iterdir() if path.is_dir() and not path.is_symlink())


def _kept(pass_dir: Path) -> dict[str, int]:
    """Every file of the pass outside its step workspaces' folders, with its size."""
    base = pass_dir / workspaces.ROOT
    return {str(path.relative_to(pass_dir)): path.stat().st_size
            for path in sorted(pass_dir.rglob("*"))
            if path.is_file() and not path.is_symlink()
            and (base not in path.parents or path.parent.parent == base)}


@needs_adapter
@needs_linux
def test_a_finished_pass_holds_no_workspace_and_all_its_records(run, sdk):  # noqa: F811
    """A step sent back once, with a file it hands on: its second visit works as before,
    and when the item is done every step's workspace is gone, on both runtimes."""
    state = hand_on._edited([*hand_on.SUBMITTED["edits"],
                             {"op": "loop", "step": "plan_review", "judge": "code",
                              "text": hand_on._ONCE_MORE}])
    record = sdk({"plan_review": {"1": ["printf first > plan_review.md; printf gone > only_first.md"],
                                  "later": ["printf second > plan_review.md"]},
                  "implement": [hand_on.LISTING, *steps._commands(8, 7)["implement"]]},
                 hand_on._REVIEWER)
    pass_dir = run(state)
    sent = hand_on._sent(record)
    # The second visit ran and the next step got what it left.
    assert ("plan_review", 2) in sent
    assert hand_on._had(sent[("implement", 1)])["plan_review.md"] == hand_on._sha(b"second")
    assert _folders(pass_dir) == []
    kept = _kept(pass_dir)
    for name in (".done", items.PASS_RECORD, "step_visits.json", "output.xlsx", "plan.md",
                 str(workspaces.HANDED / "plan_review" / "files" / "plan_review.md")):
        assert name in kept, (name, sorted(kept))
    assert kept[items.PASS_RECORD] and kept["step_visits.json"] and kept["output.xlsx"]
    # Each sealed step's dispatch record stays where the report reads it.
    steps_run = {step for step, _visit in sent}
    assert {name.split("/")[2] for name in kept
            if name.startswith(str(workspaces.ROOT)) and name.endswith("dispatch.json")} >= steps_run
    finished = items.finished_pass_record(pass_dir)
    assert finished and finished["passed"] is True and finished["score"] == 1.0
    visits = json.loads((pass_dir / "step_visits.json").read_text())
    assert [v["visit"] for v in visits if v["step"] == "plan_review"][:2] == [1, 2]
    assert all(v.get("tool_calls") for v in visits if v["step"] == "plan_review")


@needs_adapter
@needs_linux
def test_the_pass_is_the_same_with_and_without_its_workspaces(sdk, tmp_path, monkeypatch):  # noqa: F811
    sdk({})
    state = steps_mode.Steps().state_dict()

    def walk(name: str) -> Path:
        work = tmp_path / name
        task_module.make_manifest(work, **{f"{p}_ids": ids for p, ids in PARTS.items()})
        task_module.write_subset(work, "val", 0.0)
        result = WalkerEvaluator(model=_claude(tmp_path), project=Path("."), max_steps=400) \
            .evaluate(steps_mode.Steps(state=state), state, work)
        assert result.exit_ok, result.error
        (pass_dir,) = {path.parent for path in work.rglob("final.json")}
        return pass_dir

    removed = walk("removed")
    with monkeypatch.context() as patch:
        patch.setattr(workspaces, "release_pass", lambda pass_dir: None)
        left = walk("left")
    assert _folders(removed) == [] and _folders(left)

    def stable(pass_dir: Path) -> Any:
        record = json.loads((pass_dir / items.PASS_RECORD).read_text())
        visits = json.loads((pass_dir / "step_visits.json").read_text())
        text = json.dumps([{k: v for k, v in record.items() if k != "duration_s"}, visits],
                          sort_keys=True, default=str)
        return text.replace(str(pass_dir), "PASS").replace("removed", "X").replace("left", "X")

    def names(pass_dir: Path) -> list[str]:
        return sorted(re.sub(r"[0-9a-f]{32}|[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", "ID", name)
                      .replace("-removed-", "-X-").replace("-left-", "-X-") for name in _kept(pass_dir))

    assert names(removed) == names(left)
    assert json.loads(stable(removed))[0]["score"] == 1.0
    assert [(v["step"], v["visit"], v["status"]) for v in json.loads(stable(removed))[1]] == [
        (v["step"], v["visit"], v["status"]) for v in json.loads(stable(left))[1]]
    for key in ("passed", "score", "error_text", "fail_reason", "missing_steps"):
        assert json.loads(stable(removed))[0].get(key) == json.loads(stable(left))[0].get(key)


def _pass(tmp_path: Path, name: str = "run", subset: bool = True) -> Path:
    run_dir = tmp_path / name
    run_dir.mkdir()
    if subset:
        task_module.write_subset(run_dir, "val", 0.0)
    pass_dir = items.prepare_pass_dir(run_dir, "data", "item", 0)
    for step in ("plan", "implement"):
        place = pass_dir / workspaces.ROOT / step
        (place / "scratch-1.collected" / ".cache").mkdir(parents=True)
        (place / "scratch-1.collected" / "input.xlsx").write_bytes(b"x" * 1000)
        (place / "dispatch.json").write_text(json.dumps({"path": str(place / "scratch-1.collected")}))
        (place / "lock").write_text("")
    return pass_dir


GRADED = {"id": "item", "passed": False, "score": 0.0}


@pytest.mark.parametrize("record, removed", [
    ({**GRADED, "passed": True, "score": 1.0}, True),
    (GRADED, True),
    # The pipeline's own failure is the item's result.
    ({"id": "item", "score": 0.0, "error_text": "ValueError: no such cell", "error_kind": "ValueError"}, True),
    # What the platform kept from an outcome stays to be looked at.
    ({"id": "item", "score": 0.0, "error_text": "model completion failed on the wire"}, False),
    ({"id": "item", "score": 0.0, "error_kind": "harness_incident", "error_text": "grader"}, False),
    (None, False),
])
def test_which_pass_gives_up_its_workspaces(tmp_path, record, removed):
    pass_dir = _pass(tmp_path)
    items.mark_pass_complete(pass_dir, record)
    assert (pass_dir / ".done").exists()
    assert (_folders(pass_dir) == []) is removed
    for step in ("plan", "implement"):
        assert (pass_dir / workspaces.ROOT / step / "dispatch.json").is_file()


def test_a_run_the_outer_loop_named_no_part_for_keeps_them(tmp_path):
    pass_dir = _pass(tmp_path, subset=False)
    items.mark_pass_complete(pass_dir, {**GRADED, "passed": True})
    assert _folders(pass_dir) == ["implement/scratch-1.collected", "plan/scratch-1.collected"]


def test_nothing_is_removed_through_a_link(tmp_path):
    outside = tmp_path / "outside"
    (outside / "deep").mkdir(parents=True)
    (outside / "deep" / "file").write_text("mine")
    # A link in a step's folder, a step's folder that is a link, and a linked workspaces root.
    pass_dir = _pass(tmp_path)
    os.symlink(outside, pass_dir / workspaces.ROOT / "plan" / "linked")
    os.symlink(outside, pass_dir / workspaces.ROOT / "other")
    items.mark_pass_complete(pass_dir, {**GRADED, "passed": True})
    assert _folders(pass_dir) == [] and (outside / "deep" / "file").read_text() == "mine"
    assert (pass_dir / workspaces.ROOT / "plan" / "linked").is_symlink()
    second = _pass(tmp_path, "second")
    real = tmp_path / "real-workspaces"
    os.rename(second / workspaces.ROOT, real)
    os.symlink(real, second / workspaces.ROOT)
    items.mark_pass_complete(second, {**GRADED, "passed": True})
    assert (real / "plan" / "scratch-1.collected" / "input.xlsx").is_file()


def test_a_workspace_in_use_is_left(tmp_path):
    import fcntl

    pass_dir = _pass(tmp_path)
    with open(pass_dir / workspaces.ROOT / "plan" / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        items.mark_pass_complete(pass_dir, {**GRADED, "passed": True})
    assert _folders(pass_dir) == ["plan/scratch-1.collected"]
