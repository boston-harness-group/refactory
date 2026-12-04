"""Tests for the core builder fixes: in-session self-check, session resume, prompt distillation.

Part 1: the shared `probe_script_imports` function is the SAME code path for both
         `design_ops._script_import_probe` and `self_check_command.run_checks`.
Part 2: `fix_tier.cleared()` resumes the builder's session on full send-backs;
         both runtimes call `workers.resumable()` and use the same session id.
Part 3: every emit prompt starts with `BUILDER_CHECKLIST`.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from refactory_dsh import fix_tier, workers
from refactory_dsh.build_loop import BUILDER_CHECKLIST
from refactory_dsh.self_check_command import (
    COMMAND, probe_script_imports, run_checks, _seal_case_detail,
)


# ── Part 1: shared function ─────────────────────────────────────────────────


def test_probe_script_imports_is_the_shared_function_both_paths_use(monkeypatch, tmp_path):
    """Monkeypatch `probe_script_imports` in `self_check_command` and see both
    `design_ops._script_import_probe` and `self_check_command.run_checks` change.
    This kills the mutant where either path has its own copy."""
    from refactory_dsh import base_check, design_ops, self_check_command, worktree

    sentinel = "MONKEYPATCHED: shared import probe fired"
    calls: list[str] = []

    def fake_probe(root, changed):
        calls.append("called")
        return sentinel

    monkeypatch.setattr(self_check_command, "probe_script_imports", fake_probe)

    # Path A: design_ops._script_import_probe delegates to self_check_command.probe_script_imports.
    # Set up a minimal worktree record so _script_import_probe doesn't return None.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(repo), base="abc123")
    monkeypatch.setattr(worktree, "recorded", lambda workdir: found)
    monkeypatch.setattr(base_check, "_all_changed_files", lambda root, base: ["file.py"])
    ctx = SimpleNamespace(workdir=run)
    result_a = design_ops._script_import_probe(ctx)
    assert result_a == sentinel, "design_ops._script_import_probe should delegate to shared function"
    assert len(calls) == 1

    # Path B: self_check_command.run_checks calls probe_script_imports for tests mode.
    context = {
        "acceptance": "tests",
        "path": str(repo),
        "base": "",
    }
    passed, detail, record = run_checks(context)
    assert not passed and detail == sentinel
    assert len(calls) == 2, "both paths should call the same shared function"


def test_probe_script_imports_finds_a_broken_import(tmp_path):
    """A script that imports a package-root module from a subdirectory fails."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    # A script in scripts/ that imports pkg (resolves from root, not from scripts/).
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text("import pkg\n")
    result = probe_script_imports(root, ["scripts/run.py"])
    assert result is not None
    assert "scripts/run.py" in result and "import pkg" in result


def test_probe_script_imports_allows_stdlib_imports(tmp_path):
    """A script importing only stdlib modules passes."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text("import os\nimport json\n")
    result = probe_script_imports(root, ["scripts/run.py"])
    assert result is None


def test_probe_script_imports_allows_sys_path_fix(tmp_path):
    """A script that fixes sys.path before importing passes."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text(
        "import sys, os\n"
        "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
        "import pkg\n"
    )
    result = probe_script_imports(root, ["scripts/run.py"])
    assert result is None


# ── Part 1b: sealed cases ───────────────────────────────────────────────────


def test_sealed_case_detail_strips_case_content():
    """Adversarial case content is never shown to the builder."""
    detail = (
        "adversarial case 'tricky' FAILED\n"
        "case content: very secret stuff\n"
        "input: some malicious data\n"
        "expected: success\n"
        "actual output: crash\n"
        "the mode crashed on the adversarial case"
    )
    sealed = _seal_case_detail(detail)
    assert "very secret stuff" not in sealed
    assert "some malicious data" not in sealed
    assert "adversarial case 'tricky' FAILED" in sealed
    assert "the mode crashed" in sealed


def test_sealed_case_detail_preserves_non_content_lines():
    """When there's no case content, the detail is preserved."""
    detail = "structural check failed: missing __init__.py"
    assert _seal_case_detail(detail) == detail


# ── Part 2: session resume on full send-backs ───────────────────────────────


def test_cleared_resumes_the_builders_session_on_send_back():
    """fix_tier.cleared(resume=True) sets resume_session_of to the builder's node,
    so a full send-back resumes the session instead of starting fresh."""
    facts = fix_tier.cleared(resume=True)
    assert facts["resume_session_of"] == fix_tier.BUILDER
    assert fix_tier.BUILDER == "emit"


def test_cleared_without_resume_clears_everything():
    """fix_tier.cleared() without resume clears all facts including resume_session_of."""
    facts = fix_tier.cleared()
    assert not any(facts.values()), "cleared() should produce all-empty facts"
    assert facts["resume_session_of"] == ""


def test_cleared_with_resume_clears_all_other_fix_facts():
    """Everything except resume_session_of is empty in a send-back's facts."""
    facts = fix_tier.cleared(resume=True)
    for name, value in facts.items():
        if name == "resume_session_of":
            assert value == fix_tier.BUILDER
        else:
            assert value == "", f"{name} should be empty but is {value!r}"


def test_facts_for_also_resumes_the_session():
    """A narrow fix round also resumes the builder's session."""
    facts = fix_tier.facts_for(
        [{"source": "code_reviewer", "where": "pkg/ops.py:12",
          "what": "returns the wrong score", "kind": "defect", "severity": "high"}],
        base="abc123",
    )
    assert facts["resume_session_of"] == fix_tier.BUILDER


def test_self_check_facts_resumes_the_session():
    """A self-check fix-up also resumes the builder's session."""
    facts = fix_tier.self_check_facts(["test_x FAILED"])
    assert facts["resume_session_of"] == fix_tier.BUILDER


def test_resumable_uses_the_same_session_on_both_runtimes(tmp_path, monkeypatch):
    """Both runtimes call workers.resumable() with the same arguments, producing the same
    result: the session id from the last emit receipt. This test verifies the shared
    path at the workers.resumable level."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    # Create a completed session receipt for emit.
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    session_id = "test-session-42"
    receipt = receipt_dir / f"worker-{session_id}-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": session_id,
    }))
    # Create the session store so DSH can find it.
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / session_id).mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / session_id / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    # Simulate facts from a full send-back (cleared(resume=True)).
    facts = fix_tier.cleared(resume=True)
    assert facts["resume_session_of"] == "emit"

    client = DshModelClient(provider="p", model="m").for_node("emit")
    resumed = workers.resumable(client, run, "emit", facts)

    # The client should have been configured to resume the session.
    assert resumed is not client or hasattr(resumed, '_resume_receipt'), (
        "resumable() should have called with_resume on the client")

    # Verify the session id is the one from the receipt.
    found = workers.last_session(run, "emit")
    assert found == receipt
    found_data = json.loads(found.read_text())
    assert found_data["runtime_session_id"] == session_id

    # Verify that the same call with facts that DON'T resume returns the original client.
    no_resume_facts = {**facts, "resume_session_of": ""}
    not_resumed = workers.resumable(client, run, "emit", no_resume_facts)
    assert not_resumed is client


def test_walker_and_spine_both_call_resumable():
    """Both runtimes import and call workers.resumable. This is a structural check
    that neither runtime has its own session-resume logic."""
    import ast

    from refactory_dsh.paths import REPO_ROOT
    walker_path = REPO_ROOT / "refactory" / "refactory_dsh" / "nn" / "executor" / "walker.py"
    spine_path = REPO_ROOT / "refactory" / "refactory_dsh" / "worker_node.py"

    for path in (walker_path, spine_path):
        source = path.read_text()
        tree = ast.parse(source)
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "resumable"
        ]
        assert calls, f"{path.name} does not call resumable()"


# ── Part 3: prompt distillation ──────────────────────────────────────────────


def test_builder_checklist_is_first_in_all_emit_prompts():
    """Every emit prompt starts with BUILDER_CHECKLIST. This kills the mutant where
    a mode's emit prompt forgets to prepend it."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT
    from refactory_dsh.design import DESIGN_EMIT_PROMPT

    assert CREATE_EMIT_PROMPT.startswith(BUILDER_CHECKLIST), "CREATE_EMIT_PROMPT missing checklist"
    assert DESIGN_EMIT_PROMPT.startswith(BUILDER_CHECKLIST), "DESIGN_EMIT_PROMPT missing checklist"


def test_builder_checklist_is_first_in_fast_mode_emit_prompts():
    """Fast mode's inline emit prompts also start with BUILDER_CHECKLIST."""
    from refactory_dsh.fast import CreateFastMode, DesignFastMode, EditFastMode

    for mode_cls in (CreateFastMode, EditFastMode, DesignFastMode):
        graph = mode_cls().build()
        emit_node = graph.nodes["emit"]
        template = emit_node.prompt_template
        assert template.startswith(BUILDER_CHECKLIST), (
            f"{mode_cls.__name__}'s emit prompt doesn't start with BUILDER_CHECKLIST")


def test_builder_checklist_mentions_self_check_command():
    """The checklist tells the builder to run the self-check command."""
    assert COMMAND in BUILDER_CHECKLIST or "refactory-self-check" in BUILDER_CHECKLIST


def test_builder_checklist_mentions_tmpdir():
    """The checklist tells the builder to use $TMPDIR."""
    assert "$TMPDIR" in BUILDER_CHECKLIST or "TMPDIR" in BUILDER_CHECKLIST


def test_builder_checklist_mentions_sealed_cases():
    """The checklist tells the builder not to edit sealed cases."""
    assert "sealed" in BUILDER_CHECKLIST.lower() or "adversarial" in BUILDER_CHECKLIST.lower()


def test_prompt_sizes_are_bounded():
    """Emit prompts stay within reasonable bounds. The checklist adds ~400 chars;
    the total should not exceed 16000 for create or 5000 for design."""
    from refactory_dsh.create import CREATE_EMIT_PROMPT
    from refactory_dsh.design import DESIGN_EMIT_PROMPT

    assert len(CREATE_EMIT_PROMPT) < 16000, f"CREATE_EMIT_PROMPT is {len(CREATE_EMIT_PROMPT)} chars"
    assert len(DESIGN_EMIT_PROMPT) < 5000, f"DESIGN_EMIT_PROMPT is {len(DESIGN_EMIT_PROMPT)} chars"


# ── self-check command install ───────────────────────────────────────────────


def test_self_check_command_is_installed_alongside_targeted_tests(tmp_path):
    """clones.prepare installs refactory-self-check on the builder's PATH."""
    from refactory_dsh import self_check_command

    root = tmp_path / "clone"
    root.mkdir()
    workdir = tmp_path / "run"
    workdir.mkdir()
    prepared = {"path": str(root), "base": "abc123"}
    facts = {"acceptance": "tests", "check": "python -m pytest -q tests"}

    self_check_command.install(workdir, root, prepared, facts)

    script = root / "bin" / COMMAND
    assert script.exists() and script.stat().st_mode & 0o111
    assert "refactory_dsh.self_check_command" in script.read_text()
    context_file = root / self_check_command.CONTEXT
    assert context_file.exists()
    context = json.loads(context_file.read_text())
    assert context["acceptance"] == "tests"
    assert context["path"] == str(root)
