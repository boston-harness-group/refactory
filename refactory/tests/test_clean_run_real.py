"""A clean run of two rounds on the real ``spreadsheetbench_v2/steps`` package, both arms.

The model is scripted and everything else is the product: the driver, its check, the
searches, the adoptions, and each step of each pipeline working sealed in its workspace
on a prepared release (as `test_spreadsheetbench_v2_steps` walks the mode). It takes
some minutes, so it runs only when ``REFACTORY_CLEAN_RUN_REAL`` is set; with
``REFACTORY_CLEAN_RUN_REAL_OUT`` naming a folder, each arm's counts are written there;
``REFACTORY_CLEAN_RUN_REAL_AT_ONCE`` sets how many branches run at once (the default
when unset).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

import test_clean_run as dry
import test_spreadsheetbench_v2 as v2
import test_spreadsheetbench_v2_steps as steps
from refactory_dsh import profiles
from refactory_packages.spreadsheetbench_v2 import prepare
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_v2 import fake_lo, sb2_data, sb2_env  # noqa: F401 - fixtures
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture

clean_run = dry.clean_run
pytestmark = [
    steps.needs_linux,
    pytest.mark.skipif(not os.environ.get("REFACTORY_CLEAN_RUN_REAL"),
                       reason="minutes long: set REFACTORY_CLEAN_RUN_REAL to run it"),
]

#: Items per part, and the number each item's answer is: its part's ten, its place.
SIZES = {"train": 2, "val": 3, "test": 1}
NUMBERS = {part: [10 * tens + place for place in range(1, size + 1)]
           for tens, (part, size) in enumerate(SIZES.items(), 1)}


_READ_B1 = steps._commands(None, None)["verify"][0]


class Model(dry.Model):
    """The scripted model of `test_clean_run`, with the real steps: each works in its
    sealed workspace with the commands of `steps._commands`. `implement` writes the
    item's number when its system prompt names the item's place (``fix:c<place>``, what
    a tuning proposal appends) or when a checker sent it back (``REDO``), else 0. A
    structure request gets, in turn, a checker on `implement` and two checkers that
    never send back."""

    tuned_knob = "implement__system_prompt"
    given: list[str] = []  # the step ids its sessions submitted

    def for_node(self, node_id, role=None):
        view = object.__new__(Model)
        view.__dict__ = {**self.__dict__, "node": node_id}
        return view

    def with_step_route(self, route):
        return self

    def route(self):
        return {"worker_backend": "claude_code", "model": "m", "permission_mode": "skip"}

    def complete(self, prompt, *, system="", cwd=None, seal=None, **more):
        if prompt.startswith("# Improve a pipeline"):
            # A session of the agentic proposer: it submits one structure change, a step
            # id that neither its workspace nor an earlier session of this run names.
            held = prompt + "".join(
                path.read_text(errors="replace") for path in sorted(Path(cwd).rglob("*"))
                if path.is_file() and path.stat().st_size < 400_000 and "tool-bin" not in path.parts)
            edit = self.structure(held + "".join(f"`{name}`" for name in Model.given))
            Model.given.append(edit["id"])
            (Path(cwd) / "submission.json").write_text(json.dumps(
                {"edits": [edit], "rationale": "scripted"}))
            return "submitted"
        if seal is None or prompt.startswith("# Update request"):
            return super().complete(prompt, system=system)
        if dry.Model.die_in is not None:  # a kill in the middle of an item (`Harness`)
            dry.Model.die_in -= 1
            if dry.Model.die_in <= 0:
                dry.Model.die_in = None
                raise dry.Killed()
        def shell(command):
            return subprocess.run([*seal["runner"], "--", "/bin/bash", "-c", command],
                                  cwd=str(cwd), capture_output=True, text=True, timeout=120).stdout

        step = str(self.node or steps._step_of(prompt))
        number = int(re.search(r"Put (\d+) in B1", prompt).group(1))
        if step not in steps.STEPS:  # a checker: it reads the output in its workspace
            wrong = step.startswith("check") and f"B1 IS {number}\n" not in shell(_READ_B1)
            return "reloop\nREDO" if wrong else "proceed\nfine"
        right = f"fix:c{number % 10}" in (system or "") or "REDO" in prompt
        commands = steps._commands(implement=number if right else 0, verify=None)[step]
        for command in commands:
            shell(command)
        return f"{step} done. " + (("OK:" if right else "WRONG:") + str(number)
                                   if step == "implement" else "")

    @staticmethod
    def structure(prompt):
        for n in range(1, 50):
            for name, step in ((f"check{n}", "implement"), (f"idle{n}", "plan"),
                               (f"spare{n}", "inspect")):
                if f"`{name}`" not in prompt and f'id="{name}"' not in prompt:
                    return {"op": "loop", "step": step, "judge": "agent", "id": name,
                            "text": "Is the work right?", "tools": ["bash"]}
        raise AssertionError("no free step id")


def _disk(search: Path) -> dict[str, Any]:
    """What one search holds on disk, by kind, in bytes."""
    import hashlib

    kinds: dict[str, int] = {}
    sheets: dict[str, list[int]] = {}
    for path in search.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        parts, size = path.relative_to(search).parts, path.stat().st_size
        inside = next((n for n in range(len(parts) - 2)
                       if parts[n:n + 2] == (".refactory", "workspaces")), None)
        if inside is not None and len(parts) > inside + 4:
            kind = "step workspaces"
        elif ".refactory" in parts and any(p in parts for p in ("workers", "agent-delivery")):
            kind = "transcripts and receipts"
        elif "passes" in parts:
            kind = "pass files"
            if path.suffix == ".xlsx":
                sheets.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), []).append(size)
        else:
            kind = "search records"
        kinds[kind] = kinds.get(kind, 0) + size
    return {"bytes": kinds, "total": sum(kinds.values()),
            "passes": sum(1 for _ in search.rglob(".item_record.json")),
            "xlsx_in_pass_files": sum(map(sum, sheets.values())),
            "xlsx_in_pass_files_beyond_one_copy_each": sum(sum(sizes[1:]) for sizes in sheets.values())}


@pytest.fixture
def release(monkeypatch):
    """A release of `SIZES` items, each in a group of its own, in place of the four of
    `test_spreadsheetbench_v2` (its fixtures prepare it)."""
    rows, parts = [], {}
    for part, numbers in NUMBERS.items():
        for n in numbers:
            group = f"{n}_group"
            rows.append(("Template", group, f"{n}_01", f"spreadsheet/{group}/{n}_01_input.xlsx",
                         f"spreadsheet/{group}/{n}_01_golden.xlsx", f"Put {n} in B1.", n))
            parts.setdefault(part, []).append(prepare.item_id("Template", f"{n}_01"))
    monkeypatch.setattr(v2, "RELEASE", rows)
    monkeypatch.setattr(v2, "PARTS", parts)
    return parts


@pytest.mark.parametrize("arm", ["structure", "tuning"])
def test_two_rounds_on_the_real_package(arm, release, sb2_env, office, tmp_path, monkeypatch):  # noqa: F811
    dry.patched(monkeypatch)
    import refactory_dsh.model as model_module

    monkeypatch.setattr(model_module, "DshModelClient", Model)
    monkeypatch.setattr(dry.Model, "help_all", 1)  # every tuning search finds the same fix
    monkeypatch.setattr(dry.Model, "requests", [])
    monkeypatch.setattr(Model, "given", [])
    src = tmp_path / "src"
    src.mkdir()
    (src / "parts.json").write_text(json.dumps(release))
    profiles.save(src, "base", {"settings": {
        "optimizer": "autoresearch", "holdout": 0.0, "batch_size": 2, "provider": "fake",
        "model": "m", "parts_manifest": str(src / "parts.json"),
        "provider_config": {"fake": {"baseUrl": "http://proxy.internal:8082/v1"}}}})
    root, harness = tmp_path / "R", dry.Harness()
    args = ["run", "--root", str(root), "--arm", arm, "--seed", "1", "--mode",
            "spreadsheetbench_v2/steps", "--profile", "base", "--from-project", str(src),
            "--rounds", "2",
            # The propose search has the agentic proposer; the tuning searches the base's.
            "--proposer", "agentic", "--proposer-option", "session_s=5400",
            "--proposer-option", "max_tries=4", "--proposer-option", "try_items=2"]
    at_once = os.environ.get("REFACTORY_CLEAN_RUN_REAL_AT_ONCE")
    if at_once:
        args += ["--at-once", at_once]
    if os.environ.get("REFACTORY_CLEAN_RUN_REAL_KEEP_WORKSPACES"):  # to measure what they hold
        from refactory_dsh import workspace

        monkeypatch.setattr(workspace, "release_pass", lambda pass_dir: None)
    # Killed in the middle of an item of a tuning search and of a scoring, and gone on.
    harness.kills = [
        ("during a tune search", dry.is_cmd("optimize", "round-1/tune/start"), "during"),
        ("during a scoring", dry.nth(dry.is_cmd("rescore"), 2), "during")]
    code, kills = dry.drive(args, harness)
    assert code == 0 and not harness.kills and 1 <= kills <= 2
    assert clean_run.main(["test", "--root", str(root)], harness) == 0
    assert not (root / clean_run.VOID).exists()
    asked = json.loads((root / clean_run.SETTINGS).read_text())["asked"]["at_once"]
    assert asked == int(at_once or clean_run.AT_ONCE) and harness.most == min(asked, 4)
    report = json.loads((root / clean_run.REPORT).read_text())
    # Sessions of the agentic proposer in every propose search, in no tuning search.
    sessions = {str(path.parent.relative_to(root)): sum(
        1 for event in clean_run.journal(path.parent) if event.get("event") == "agentic_session")
        for path in root.glob("round-*/**/journal.jsonl")}
    tunes = {name: n for name, n in sessions.items() if "/tune/" in name}
    assert len(tunes) == 8 and not any(tunes.values()), tunes
    proposes = {name: n for name, n in sessions.items() if name.endswith("/propose")}
    assert proposes == ({"round-1/propose": 3, "round-2/propose": 3} if arm == "structure" else {})
    frozen = json.loads((root / clean_run.SETTINGS).read_text())
    assert frozen["proposers"]["tune"] == {"name": "autoresearch", "options": {}}
    tuning = {key: value for key, value in profiles.load(
        root / "project", "clean-run-tune")["settings"].items() if key != "parts_manifest"}
    for path in root.glob("round-*/tune/*/config.json"):
        config = json.loads(path.read_text())
        assert (config["optimizer"], config["optimizer_options"]) == ("autoresearch", {})
    tested = json.loads((root / clean_run.TEST).read_text())
    first, second = (json.loads((root / f"round-{n}" / clean_run.RESULT).read_text()) for n in (1, 2))
    # Tuning fixes one val item of three in every branch alike: the tuned start differs
    # from the start, and no tuned start beats another.
    assert first["tuned_start_differs_from_start"] is True
    assert first["branches"]["start"]["scores"] == [1, 1, 1]
    if arm == "structure":
        # Round 1: the checker on `implement` wins and holds on fresh scorings.
        kept = first["kept"]
        assert kept and first["winner"] == kept
        assert first["branches"][kept]["scores"] == [3, 3, 3]
        assert first["branches"][kept]["confirm"]["scores"] == [3, 3, 3]
        nodes = clean_run.candidates(Path(first["final"]["run"]))[
            first["final"]["candidate"]]["state"]["graph"]["nodes"]
        assert [n for n in nodes if n.startswith(("check", "idle", "spare"))] == ["check1", "check1_judge"]
        # Round 2 starts from it; nothing beats a start that is right everywhere.
        assert second["winner"] is None and second["kept"] is None
        assert second["branches"]["start"]["scores"] == [3, 3, 3]
    else:
        assert first["winner"] is None and second["winner"] is None
        assert second["branches"]["start"]["scores"] == [1, 1, 1]
    # The test item's place is the one tuning fixes: both arms' final pipelines hold the fix.
    assert (tested["original"]["score"], tested["final"]["score"]) == (0.0, 1.0)
    # Each round's next start is what it carried on, pipeline for pipeline.
    for result in (first, second):
        final = result["final"]
        state = clean_run.candidates(Path(final["run"]))[final["candidate"]]["state"]
        assert clean_run.pipeline_hashes(state) == result["next_start_hash"]
    out = os.environ.get("REFACTORY_CLEAN_RUN_REAL_OUT")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{arm}.json").write_text(json.dumps({
            "used_per_round": report["used_per_round"], "test": tested,
            "rounds": [{k: r.get(k) for k in ("winner", "kept", "tuned_start_differs_from_start")}
                       | {"scores": {b: v.get("scores") for b, v in r["branches"].items()}}
                       for r in (first, second)],
            "at_once": asked, "most_commands_out_at_once": harness.most,
            "agentic_sessions": sessions, "tuning_settings": tuning,
            "disk_of_one_tuning_search": _disk(root / "round-1" / "tune" / "start"),
            "commands": {c: harness.count(c) for c in ("optimize", "rescore", "adopt")}}, indent=1))
