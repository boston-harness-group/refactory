"""C18 input protection: links, unreadable inputs, the run folder, and path words."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from refactory_dsh import create_ops, input_guard, registry, sandbox


def _inp(path: Path) -> input_guard.DeclaredInput:
    return input_guard.DeclaredInput(kind="knob", name="input_path", path=path.resolve())


def test_dangling_link_and_link_loop_are_hashed_and_copied(tmp_path):
    data = tmp_path / "data"
    (data / "d").mkdir(parents=True)
    (data / "file.txt").write_text("original")
    os.symlink(tmp_path / "nowhere", data / "stale-link")
    os.symlink(data, data / "d" / "loop")  # a link back into its own ancestor
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    hashes = input_guard.baseline(run_dir, [_inp(data)])
    assert str(data / "file.txt") in hashes
    assert hashes[str(data / "stale-link")] == "symlink:" + str(tmp_path / "nowhere")
    assert not any("/loop/" in key for key in hashes), "a link loop is walked once"

    knobs, _ = input_guard.copy([_inp(data)], tmp_path / "copies", run_dir=run_dir)
    copied = Path(knobs["input_path"])
    assert (copied / "file.txt").read_text() == "original"
    assert not (copied / "stale-link").exists() and not (copied / "stale-link").is_symlink()
    assert not (copied / "d" / "loop").exists()
    input_guard.check(run_dir)  # nothing changed


def test_retargeting_a_dangling_link_counts_as_a_change(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    os.symlink(tmp_path / "nowhere", data / "stale-link")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    input_guard.baseline(run_dir, [_inp(data)])
    (data / "stale-link").unlink()
    os.symlink(tmp_path / "elsewhere", data / "stale-link")
    with pytest.raises(input_guard.InputChanged) as exc:
        input_guard.check(run_dir)
    assert any("stale-link" in change for change in exc.value.changes)


def test_files_in_the_run_folder_inside_the_input_are_not_changes(tmp_path):
    """Input '.' holds the run folder, here not under '.factory': the run's own writes
    must never count as a change to the person's input."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "file.txt").write_text("original")
    run_dir = project / "runs" / "r1"
    run_dir.mkdir(parents=True)
    input_guard.baseline(run_dir, [_inp(project)])
    (run_dir / "smoke.json").write_text("{}")
    (run_dir / "nested").mkdir()
    (run_dir / "nested" / "out.txt").write_text("x")
    input_guard.check(run_dir)


def _gate_smoke(tmp_path, monkeypatch, data_dir: Path, project: Path):
    from refactory_dsh import authoring_evidence as evidence, empty_input as _ei, lowering
    from refactory_dsh.create import CreateMode
    from refactory_dsh.run import run_node
    from refactory_dsh.sandbox import SandboxResult
    from test_sandbox import NAME, _stage
    from tests_support import good_files

    _stage(project, good_files(NAME))
    workdir = tmp_path / "run"
    (workdir / ".refactory").mkdir(parents=True)
    lowering.write_declarations(CreateMode().state_dict(), workdir)
    package = registry.workspace_root(project) / NAME
    (workdir / "facts.json").write_text(json.dumps(
        {"name": NAME, "revision_of": "", "package_path": str(package)}))
    (workdir / "brief.json").write_text(json.dumps({"requires_input": ["input_path"]}))
    calls: list[int] = []
    monkeypatch.setattr(sandbox, "smoke", lambda *a, **k: calls.append(1) or SandboxResult(
        ok=True, payload={"score": None, "iterations": 1}))
    monkeypatch.setattr(sandbox, "describe_package", lambda name, **kw: SandboxResult(
        ok=True, payload={"ids": [f"{name}/mode"], "describe": {}}))
    monkeypatch.setattr(_ei, "describe", lambda *a, **kw: {"values": {"input_path": str(data_dir)}})
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: project)
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})
    monkeypatch.setattr(create_ops, "_agent_nodes", lambda name: [])
    monkeypatch.setattr(evidence, "record", lambda *a, **k: {})
    monkeypatch.setenv(lowering.KNOBS_ENV, json.dumps(
        {"smoke_items": 1, "sample_knobs": json.dumps([f"input_path={data_dir}"])}))
    repaired: list[list[str]] = []
    monkeypatch.setattr(create_ops, "repair",
                        lambda ctx, reasons, **k: repaired.append(reasons) or "repaired")
    monkeypatch.chdir(workdir)
    run = lambda: run_node("refactory_dsh.create_ops:gate_smoke", workdir=workdir, node_id="smoke")
    return run, calls, repaired


@pytest.mark.parametrize("dirname", ["data", "credentials"])
def test_gate_smoke_runs_with_a_dangling_link_in_the_input(tmp_path, monkeypatch, dirname):
    project = tmp_path / "proj"
    data_dir = project / dirname
    data_dir.mkdir(parents=True)
    (data_dir / "file.txt").write_text("original")
    os.symlink(project / "nowhere", data_dir / "stale-link")
    run, calls, repaired = _gate_smoke(tmp_path, monkeypatch, data_dir, project)
    run()
    assert calls, "the smoke must run on the copies"
    assert not any("stale-link" in r for reasons in repaired for r in reasons)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_gate_smoke_unreadable_input_stops_plainly_never_word_scanned(tmp_path, monkeypatch):
    """A copy failure is the person's input, not the mode's code: stop with a plain
    message, never repair, and never classify the path words ('credentials')."""
    project = tmp_path / "proj"
    data_dir = project / "credentials"
    data_dir.mkdir(parents=True)
    secret = data_dir / "keys.json"
    secret.write_text("{}")
    secret.chmod(0)
    try:
        run, calls, repaired = _gate_smoke(tmp_path, monkeypatch, data_dir, project)
        with pytest.raises(ValueError) as exc:
            run()
    finally:
        secret.chmod(0o600)
    text = str(exc.value)
    assert "could not copy your input" in text
    assert "code repair was not attempted" in text
    assert "validation unavailable" not in text
    assert not calls and not repaired


def test_fast_gate_qa_check_failed_branch_keeps_path_words_out(tmp_path, monkeypatch):
    """With the check failed, an input change under 'credentials/' still goes to repair."""
    from refactory_dsh import fast_ops, nn

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    data = tmp_path / "data"
    target = data / "credentials" / "keys.json"
    target.parent.mkdir(parents=True)
    target.write_text("orig")
    (run_dir / "focused-check.json").write_text(json.dumps(
        {"status": "fail", "returncode": 1, "stderr": "assert 1 == 2"}))
    ctx = nn.RunContext(run_dir, facts={"package_path": str(run_dir)},
                        knobs={"repair_attempts": "5"}, enforce_writes=False)
    input_guard.baseline(run_dir, [_inp(data)])
    target.write_text("tampered")
    got: list[list[str]] = []
    monkeypatch.setattr(fast_ops, "_repair",
                        lambda c, f, *, kind="check": got.append(f) or "reloop")
    assert fast_ops.gate_qa(ctx) == "reloop"
    joined = " ".join(got[0])
    assert "modified the person's input" in joined and "credentials" in joined
