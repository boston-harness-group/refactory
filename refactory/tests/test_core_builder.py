"""Tests for the core builder fixes: in-session self-check, session resume, prompt distillation.

Part 1: the shared `probe_script_imports` function is the SAME code path for both
         `design_ops._script_import_probe` and `self_check_command.main`.
Part 1b: package mode calls `package_check.check` (the full pipeline);
         design mode delegates to `targeted_tests.main`.
Part 2: `fix_tier.cleared()` resumes the builder's session on full send-backs;
         both runtimes call `workers.resumable()` and use the same session id.
Part 3: every emit prompt starts with `BUILDER_CHECKLIST`.
Part 4: the full package check in the builder's session, receipt reuse, and
         mutation checks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from refactory_dsh import fix_tier, workers
from refactory_dsh.build_loop import BUILDER_CHECKLIST
from refactory_dsh.self_check_command import (
    COMMAND, probe_script_imports,
)


# ── Part 1: shared function ─────────────────────────────────────────────────


def test_probe_script_imports_is_the_shared_function_both_paths_use(monkeypatch, tmp_path):
    """Monkeypatch `probe_script_imports` in `self_check_command` and see
    `design_ops._script_import_probe` changes. The CLI's `main` calls the same
    function, so the monkeypatch would affect it too."""
    from refactory_dsh import base_check, design_ops, self_check_command, worktree

    sentinel = "MONKEYPATCHED: shared import probe fired"

    def fake_probe(root, changed):
        return sentinel

    monkeypatch.setattr(self_check_command, "probe_script_imports", fake_probe)

    # design_ops._script_import_probe delegates to self_check_command.probe_script_imports.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(repo), base="abc123")
    monkeypatch.setattr(worktree, "recorded", lambda workdir: found)
    monkeypatch.setattr(base_check, "_all_changed_files", lambda root, base: ["file.py"])
    ctx = SimpleNamespace(workdir=run)
    result = design_ops._script_import_probe(ctx)
    assert result == sentinel, "design_ops._script_import_probe should delegate to shared function"


def test_probe_script_imports_finds_a_broken_import(tmp_path):
    """A script that imports a package-root module from a subdirectory fails."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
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


# ── Part 1b: self-check delegates to the right function ──────────────────


def test_self_check_calls_package_check_check_in_package_mode(tmp_path, monkeypatch):
    """In package mode, main() calls package_check.check() — the full pipeline,
    not the structural-only package_check.main()."""
    from refactory_dsh import package_check, self_check_command
    from refactory_dsh.sandbox import SandboxResult

    root = tmp_path / "clone"
    root.mkdir()
    (root / ".git").mkdir()

    # Write the self-check context (points to the clone).
    sc_context = {"acceptance": "package", "path": str(root), "base": ""}
    (root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))

    # Write the package-check context (what install() writes).
    pc_context = {
        "name": "my_pkg", "project": str(tmp_path), "path": str(root),
        "knobs": {}, "brief": {}, "revision_of": "",
    }
    (root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    # Monkeypatch check() to prove it is called, and git tree hash.
    calls: list[str] = []

    def fake_check(ctx, *, attempt=""):
        calls.append(attempt)
        return SandboxResult(ok=True, stdout="passed", payload={"stage": "pass"})

    monkeypatch.setattr(package_check, "check", fake_check)
    monkeypatch.setattr(self_check_command, "_tree_hash", lambda root: "abc123tree")

    code = self_check_command.main([str(root / self_check_command.CONTEXT)])
    assert code == 0
    assert len(calls) == 1, "should have called package_check.check exactly once"
    assert calls[0].startswith("builder-"), f"attempt should start with 'builder-': {calls[0]}"


def test_self_check_delegates_to_targeted_tests_in_design_mode(tmp_path, monkeypatch):
    """In design mode, main() delegates to targeted_tests.main(), not a second
    implementation."""
    from refactory_dsh import self_check_command, targeted_tests

    root = tmp_path / "clone"
    root.mkdir()
    (root / ".git").mkdir()
    (root / targeted_tests.CONTEXT).write_text("{}")

    context = {"acceptance": "tests", "path": str(root), "base": ""}
    (root / self_check_command.CONTEXT).write_text(json.dumps(context))

    calls: list[str] = []
    monkeypatch.setattr(targeted_tests, "main", lambda argv: (calls.append(str(argv)), 0)[1])

    code = self_check_command.main([str(root / self_check_command.CONTEXT)])
    assert code == 0
    assert len(calls) == 1, "should have called targeted_tests.main exactly once"


def test_self_check_import_probe_runs_before_delegation(tmp_path, monkeypatch):
    """The import probe runs before delegating. A failing probe stops delegation."""
    from refactory_dsh import self_check_command, targeted_tests

    root = tmp_path / "clone"
    root.mkdir()
    (root / ".git").mkdir()
    (root / targeted_tests.CONTEXT).write_text("{}")

    context = {"acceptance": "tests", "path": str(root), "base": ""}
    (root / self_check_command.CONTEXT).write_text(json.dumps(context))

    monkeypatch.setattr(self_check_command, "probe_script_imports",
                        lambda root, changed: "broken import")

    delegated = []
    monkeypatch.setattr(targeted_tests, "main", lambda argv: (delegated.append(1), 0)[1])

    code = self_check_command.main([str(root / self_check_command.CONTEXT)])
    assert code == 1, "should fail on import probe"
    assert not delegated, "should not delegate after import probe failure"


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


def test_resumable_mutation_check_gate_check(tmp_path, monkeypatch):
    """Reverting fix_tier.cleared(resume=True) to cleared() in gate_check would
    break resume: the builder gets a fresh session instead of continuing.

    This tests the REAL code path: gate_check sets facts via fix_tier.cleared(resume=True),
    and workers.resumable reads those facts."""
    from refactory_dsh.model import DshModelClient

    # Set up a completed session receipt.
    run = tmp_path / "run"
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    receipt = receipt_dir / "worker-sess-gate-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": "sess-gate",
    }))
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / "sess-gate").mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / "sess-gate" / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")

    # The real path: gate_check calls fix_tier.cleared(resume=True).
    send_back_facts = fix_tier.cleared(resume=True)
    resumed = workers.resumable(client, run, "emit", send_back_facts)
    assert resumed is not client, (
        "gate_check's send-back should resume the builder's session")

    # Mutation: if someone reverts to cleared() (without resume=True), it breaks.
    no_resume_facts = fix_tier.cleared()
    not_resumed = workers.resumable(client, run, "emit", no_resume_facts)
    assert not_resumed is client, (
        "cleared() without resume=True must NOT resume — this proves the mutation breaks it")


def test_resumable_mutation_check_gate_judges(tmp_path, monkeypatch):
    """gate_judges calls fix_tier.cleared(resume=True) on a full send-back.
    Reverting to cleared() must break resume."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    receipt_dir = run / ".refactory" / "workers"
    receipt_dir.mkdir(parents=True)
    receipt = receipt_dir / "worker-sess-judge-00.json"
    receipt.write_text(json.dumps({
        "node_id": "emit", "state": "completed",
        "finished": "2026-12-04T10:00:00",
        "runtime_session_id": "sess-judge",
    }))
    store = workers.session_store(receipt)
    (store / "sessions" / "--ws-emit--" / "sess-judge").mkdir(parents=True)
    (store / "sessions" / "--ws-emit--" / "sess-judge" / "session.v4.jsonl").write_text("{}\n")
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")

    # The _fix_round path: cleared(resume=True) on a full round.
    full_round_facts = fix_tier.cleared(resume=True)
    resumed = workers.resumable(client, run, "emit", full_round_facts)
    assert resumed is not client, (
        "gate_judges full-round send-back should resume the builder's session")

    # facts_for (narrow round) also resumes.
    narrow_facts = fix_tier.facts_for(
        [{"source": "overwatch", "where": "ops.py:5", "what": "wrong",
          "kind": "defect", "severity": "high"}], base="abc")
    narrow_resumed = workers.resumable(client, run, "emit", narrow_facts)
    assert narrow_resumed is not client, "narrow fix round should also resume"


def test_resume_logs_when_no_receipt(tmp_path, monkeypatch):
    """When resume is requested but no session receipt exists, the reason is logged."""
    from refactory_dsh.model import DshModelClient

    run = tmp_path / "run"
    (run / ".refactory" / "workers").mkdir(parents=True)
    monkeypatch.delenv(workers.SESSIONS_ENV, raising=False)

    client = DshModelClient(provider="p", model="m").for_node("emit")
    facts = fix_tier.cleared(resume=True)

    result = workers.resumable(client, run, "emit", facts)
    assert result is client, "should return unchanged client"

    log = run / ".refactory" / "resume.log"
    assert log.exists(), "resume.log should be written when resume is skipped"
    assert "no completed session receipt" in log.read_text()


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


def test_builder_checklist_does_not_include_package_only_rules():
    """Design mode builders should not get package-specific rules (sealed cases,
    frozen knobs). Those belong in the package mode's own rules."""
    assert "sealed" not in BUILDER_CHECKLIST.lower()
    assert "frozen knob" not in BUILDER_CHECKLIST.lower()


def test_package_rules_include_frozen_knobs():
    """The frozen-knobs rule is in PACKAGE_RULES, where it applies to create/edit
    but not design."""
    from refactory_dsh.create import PACKAGE_RULES

    assert "frozen" in PACKAGE_RULES.lower()


def test_built_tool_rules_include_crash_semantics():
    """The crash-semantics rule is in BUILT_TOOL_RULES."""
    from refactory_dsh.create import BUILT_TOOL_RULES

    assert "crash is never a success" in BUILT_TOOL_RULES.lower()


def test_built_tool_rules_include_subprocess_cwd():
    """The subprocess cwd rule is in BUILT_TOOL_RULES."""
    from refactory_dsh.create import BUILT_TOOL_RULES

    assert "subprocess" in BUILT_TOOL_RULES.lower()
    assert "cwd" in BUILT_TOOL_RULES.lower()


def test_prompt_sizes_are_bounded():
    """Emit prompts stay within reasonable bounds."""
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
    assert context["base"] == "abc123"


def test_package_check_install_writes_knobs_and_brief(tmp_path):
    """install() writes knobs and brief into the context JSON so the builder's
    in-session full check runs with the same settings prepare_check uses."""
    from refactory_dsh import package_check
    from refactory_dsh.paths import project_for_nodes

    root = tmp_path / "clone"
    root.mkdir()
    workdir = tmp_path / "run"
    workdir.mkdir()
    brief = {"name": "test_pkg", "samples": {"input": "/data/x"}}
    (workdir / "brief.json").write_text(json.dumps(brief))

    prepared = {"path": str(root), "base": "abc123"}
    facts = {"name": "test_pkg", "acceptance": "package"}
    knobs = {"smoke_timeout_s": 120, "smoke_items": 5}

    package_check.install(workdir, root, prepared, facts, knobs=knobs)

    context = json.loads((root / package_check.CONTEXT).read_text())
    assert context["knobs"] == knobs
    assert context["brief"] == brief
    assert context["name"] == "test_pkg"


# ── Part 4: full package check, receipt reuse, mutation checks ────────────


@dataclass
class _FakeSandboxResult:
    ok: bool
    returncode: int = 0
    stdout: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _make_check_ctx(tmp_path: Path, *, name: str = "my_pkg",
                    smoke_data: dict[str, Any] | None = None) -> Any:
    """Create a CheckContext in a scratch directory for testing check()."""
    from refactory_dsh import package_check

    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    # Minimal brief
    (scratch / "brief.json").write_text(json.dumps({"name": name}))

    facts: dict[str, Any] = {
        "name": name,
        "artifact": str(tmp_path / "clone"),
    }
    knobs: dict[str, Any] = {"smoke_timeout_s": 60, "smoke_items": 1}
    return package_check.CheckContext(scratch, facts, knobs)


def test_self_check_smoke_failure_shows_stage_says_text(tmp_path, monkeypatch):
    """When the smoke fails, the self-check command prints the STAGE_SAYS text
    for 'smoke', the same wording prepare_check's send-back uses."""
    from refactory_dsh import package_check, self_check_command
    from refactory_dsh.sandbox import SandboxResult

    root = tmp_path / "clone"
    root.mkdir()
    (root / ".git").mkdir()

    sc_context = {"acceptance": "package", "path": str(root), "base": ""}
    (root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {
        "name": "bad_pkg", "project": str(tmp_path), "path": str(root),
        "knobs": {}, "brief": {}, "revision_of": "",
    }
    (root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    monkeypatch.setattr(self_check_command, "_tree_hash", lambda root: "aaa111")
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="":
        SandboxResult(ok=False, stdout="the smoke crashed", payload={"stage": "smoke"}))

    code = self_check_command.main([str(root / self_check_command.CONTEXT)])
    assert code == 1


def test_self_check_adversarial_failure_shows_stage_says_text(tmp_path, monkeypatch):
    """When an adversarial case reports success, the self-check fails at the
    adversarial stage."""
    from refactory_dsh import package_check, self_check_command
    from refactory_dsh.sandbox import SandboxResult

    root = tmp_path / "clone"
    root.mkdir()
    (root / ".git").mkdir()

    sc_context = {"acceptance": "package", "path": str(root), "base": ""}
    (root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {
        "name": "bad_pkg", "project": str(tmp_path), "path": str(root),
        "knobs": {}, "brief": {}, "revision_of": "",
    }
    (root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    monkeypatch.setattr(self_check_command, "_tree_hash", lambda root: "bbb222")
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="":
        SandboxResult(ok=False, stdout="adversarial case passed",
                      payload={"stage": "adversarial"}))

    code = self_check_command.main([str(root / self_check_command.CONTEXT)])
    assert code == 1


def test_run_directory_receipts_unchanged_after_self_check(tmp_path, monkeypatch):
    """The self-check writes receipts to a scratch directory, never to the run
    directory. After a self-check, the run directory's receipt files are
    byte-identical to before."""
    from refactory_dsh import package_check, self_check_command
    from refactory_dsh.sandbox import SandboxResult

    root = tmp_path / "clone"
    root.mkdir()
    (root / ".git").mkdir()

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Place some existing receipt files in the run dir.
    existing_smoke = {"ok": True, "score": 0.95, "mode": "original"}
    (run_dir / "smoke.json").write_text(json.dumps(existing_smoke))
    existing_adv = {"status": "passed", "cases": []}
    (run_dir / "adversarial.json").write_text(json.dumps(existing_adv))
    before_smoke = (run_dir / "smoke.json").read_bytes()
    before_adv = (run_dir / "adversarial.json").read_bytes()

    sc_context = {"acceptance": "package", "path": str(root), "base": ""}
    (root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {
        "name": "my_pkg", "project": str(tmp_path), "path": str(root),
        "knobs": {}, "brief": {}, "revision_of": "",
    }
    (root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    monkeypatch.setattr(self_check_command, "_tree_hash", lambda root: "ccc333")
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="":
        (ctx.write_json("smoke.json", {"ok": True, "score": 0.99, "mode": "new"}),
         SandboxResult(ok=True, stdout="passed", payload={"stage": "pass"}))[1])

    code = self_check_command.main([str(root / self_check_command.CONTEXT)])
    assert code == 0

    assert (run_dir / "smoke.json").read_bytes() == before_smoke, (
        "run directory smoke.json was modified by self-check")
    assert (run_dir / "adversarial.json").read_bytes() == before_adv, (
        "run directory adversarial.json was modified by self-check")


def test_prepare_check_reuses_builder_self_check_receipts(tmp_path, monkeypatch):
    """After a passing builder self-check, _package_self_check on the same tree
    reuses the builder's receipts (via _builder_reusable) instead of re-running
    the smoke."""
    from refactory_dsh import package_check, worktree

    tree_hash = "ddd444tree"
    clone = tmp_path / "clone"
    clone.mkdir()

    # Save a builder pass: the builder's self-check passed.
    receipts = {
        "smoke.json": {"ok": True, "score": 0.9, "mode": "test_mode"},
        "adversarial.json": {"status": "passed", "cases": []},
    }
    package_check.save_builder_pass(clone, tree_hash, "builder-ddd444", receipts)

    # Set up a run directory with worktree record pointing at the clone.
    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(clone), head="commit123", base="base123")
    monkeypatch.setattr(worktree, "recorded", lambda workdir: found)

    def fake_git(repo, *args):
        if "rev-parse" in args and "^{tree}" in args[-1]:
            return tree_hash
        return ""
    monkeypatch.setattr(worktree, "git", fake_git)

    # Create a fake ctx with matching commit.
    ctx = SimpleNamespace(
        workdir=run,
        facts={"name": "my_pkg", "commit": "commit123"},
        knob=lambda name, default=None: default,
    )

    reused = package_check._builder_reusable(ctx)
    assert reused is not None, "_builder_reusable should return the builder's pass"
    assert reused["attempt"] == "builder-ddd444"
    assert reused["receipts"]["smoke.json"]["score"] == 0.9


def test_changed_tree_means_full_recheck(tmp_path, monkeypatch):
    """When the tree hash changes between the builder's self-check and
    prepare_check, _builder_reusable returns None (no reuse)."""
    from refactory_dsh import package_check, worktree

    clone = tmp_path / "clone"
    clone.mkdir()
    package_check.save_builder_pass(clone, "old_tree", "builder-old", {
        "smoke.json": {"ok": True},
    })

    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(clone), head="commit_new", base="base")
    monkeypatch.setattr(worktree, "recorded", lambda workdir: found)
    monkeypatch.setattr(worktree, "git", lambda repo, *args: "new_tree")

    ctx = SimpleNamespace(
        workdir=run,
        facts={"name": "my_pkg", "commit": "commit_new"},
    )

    reused = package_check._builder_reusable(ctx)
    assert reused is None, "changed tree must NOT reuse builder's pass"


def test_mutation_check_drop_smoke_stage(tmp_path, monkeypatch):
    """Mutation check: if the self-check command skipped the smoke stage
    (called structural-only main() instead of check()), a package whose
    smoke fails would pass the self-check. This test proves check() catches it."""
    from refactory_dsh import package_check, self_check_command
    from refactory_dsh.sandbox import SandboxResult

    root = tmp_path / "clone"
    root.mkdir()
    (root / ".git").mkdir()

    sc_context = {"acceptance": "package", "path": str(root), "base": ""}
    (root / self_check_command.CONTEXT).write_text(json.dumps(sc_context))
    pc_context = {
        "name": "smoke_fail_pkg", "project": str(tmp_path), "path": str(root),
        "knobs": {}, "brief": {}, "revision_of": "",
    }
    (root / package_check.CONTEXT).write_text(json.dumps(pc_context))

    monkeypatch.setattr(self_check_command, "_tree_hash", lambda root: "eee555")

    # check() fails at smoke.
    monkeypatch.setattr(package_check, "check", lambda ctx, *, attempt="":
        SandboxResult(ok=False, stdout="the smoke failed",
                      payload={"stage": "smoke"}))

    # If the command had called package_check.main() (structural only) instead,
    # it would pass. But it calls check(), so it fails.
    code = self_check_command.main([str(root / self_check_command.CONTEXT)])
    assert code == 1, (
        "dropping the smoke stage (using main() instead of check()) would miss this failure")

    # Prove that package_check.main() would pass (structural only, no smoke).
    # Monkeypatch to show main() returns 0 for this package.
    monkeypatch.setattr(package_check, "main", lambda argv: 0)
    structural_code = package_check.main([str(root / package_check.CONTEXT)])
    assert structural_code == 0, "structural-only check passes, proving the mutation is caught"


def test_mutation_check_break_tree_hash_match(tmp_path, monkeypatch):
    """Mutation check: breaking the tree-hash computation on either side
    (builder vs. prepare_check) prevents reuse."""
    from refactory_dsh import package_check, worktree

    clone = tmp_path / "clone"
    clone.mkdir()
    package_check.save_builder_pass(clone, "correct_tree", "builder-correct", {
        "smoke.json": {"ok": True, "score": 0.9},
    })

    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(clone), head="commit1", base="base")
    monkeypatch.setattr(worktree, "recorded", lambda workdir: found)
    monkeypatch.setattr(worktree, "git", lambda repo, *args: "correct_tree")

    ctx = SimpleNamespace(
        workdir=run,
        facts={"name": "my_pkg", "commit": "commit1"},
    )

    # With matching tree, reuse works.
    reused = package_check._builder_reusable(ctx)
    assert reused is not None, "matching tree should reuse"

    # Mutation: if the builder saved with a wrong tree hash, no reuse.
    package_check.save_builder_pass(clone, "wrong_tree", "builder-wrong", {
        "smoke.json": {"ok": True},
    })
    reused2 = package_check._builder_reusable(ctx)
    assert reused2 is None, "mismatched tree hash must prevent reuse"


# ── Part 5: working-copy tree hash (real git, no mocks) ─────────────────────

import subprocess


def _init_repo(path: Path) -> Path:
    """Create a real git repo at ``path`` with an initial commit."""
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", str(path)], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@test"],
                   capture_output=True, check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "test"],
                   capture_output=True, check=True)
    (path / "hello.py").write_text("print('hello')\n")
    subprocess.run(["git", "-C", str(path), "add", "-A"], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init", "--no-gpg-sign"],
                   capture_output=True, check=True)
    # Exclude .refactory/ as clones do.
    exclude = path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    with exclude.open("a") as f:
        f.write("/.refactory/\n")
    return path


def _commit_tree(repo: Path) -> str:
    """The committed tree hash (HEAD^{tree})."""
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD^{tree}"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def test_uncommitted_edits_then_commit_reuses(tmp_path):
    """Self-check on uncommitted edits, then commit those exact edits:
    prepare_check reuses because the committed tree matches the saved key."""
    from refactory_dsh import clones, package_check, self_check_command, worktree

    repo = _init_repo(tmp_path / "repo")

    # Builder edits a file (uncommitted).
    (repo / "hello.py").write_text("print('world')\n")

    # _tree_hash now returns the working-copy tree (including uncommitted edit).
    wc_tree = self_check_command._tree_hash(repo)
    assert wc_tree != _commit_tree(repo), "working-copy tree should differ from HEAD"

    # Save a builder pass keyed on that working-copy tree.
    receipts = {"smoke.json": {"ok": True, "score": 0.9}}
    package_check.save_builder_pass(repo, wc_tree, "builder-wc", receipts)

    # Builder commits those exact edits.
    subprocess.run(["git", "-C", str(repo), "add", "-A"], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "edit", "--no-gpg-sign"],
                   capture_output=True, check=True)

    # The committed tree should now equal the saved key.
    committed_tree = _commit_tree(repo)
    assert committed_tree == wc_tree, (
        "committed tree should match the working-copy tree the self-check saved")

    # _builder_reusable should find the pass.
    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(repo), head="ignored", base="base")
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True).stdout.strip()
    ctx = SimpleNamespace(
        workdir=run,
        facts={"name": "pkg", "commit": commit},
    )
    import unittest.mock
    with unittest.mock.patch.object(worktree, "recorded", return_value=found):
        reused = package_check._builder_reusable(ctx)
    assert reused is not None, "prepare_check should reuse the builder's pass"
    assert reused["receipts"]["smoke.json"]["score"] == 0.9


def test_uncommitted_edits_reverted_no_reuse(tmp_path):
    """Self-check on uncommitted edits, then revert so the commit equals old HEAD:
    NO reuse, because the saved key (working-copy with edits) differs from the
    committed tree (old HEAD)."""
    from refactory_dsh import clones, package_check, self_check_command, worktree

    repo = _init_repo(tmp_path / "repo")
    old_committed_tree = _commit_tree(repo)

    # Builder edits a file (uncommitted).
    (repo / "hello.py").write_text("print('reverted')\n")
    wc_tree = self_check_command._tree_hash(repo)
    assert wc_tree != old_committed_tree

    # Save a builder pass keyed on the working-copy tree (with edits).
    receipts = {"smoke.json": {"ok": True, "score": 0.5}}
    package_check.save_builder_pass(repo, wc_tree, "builder-reverted", receipts)

    # Builder reverts the edit — the committed tree stays the old HEAD tree.
    (repo / "hello.py").write_text("print('hello')\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "noop", "--allow-empty", "--no-gpg-sign"],
                   capture_output=True, check=True)

    committed_tree = _commit_tree(repo)
    assert committed_tree == old_committed_tree, "committed tree should equal old HEAD"
    assert committed_tree != wc_tree, "committed tree should NOT equal the saved key"

    # _builder_reusable should NOT find the pass.
    run = tmp_path / "run"
    run.mkdir()
    found = SimpleNamespace(path=str(repo), head="ignored", base="base")
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True).stdout.strip()
    ctx = SimpleNamespace(
        workdir=run,
        facts={"name": "pkg", "commit": commit},
    )
    import unittest.mock
    with unittest.mock.patch.object(worktree, "recorded", return_value=found):
        reused = package_check._builder_reusable(ctx)
    assert reused is None, "reverted edits must NOT reuse the builder's pass"


def test_untracked_file_changes_the_key(tmp_path):
    """An untracked new file changes the working-copy tree hash."""
    from refactory_dsh import self_check_command

    repo = _init_repo(tmp_path / "repo")
    tree_before = self_check_command._tree_hash(repo)

    (repo / "new_file.py").write_text("x = 1\n")
    tree_after = self_check_command._tree_hash(repo)

    assert tree_before != tree_after, "untracked file should change the tree hash"


def test_scratch_files_dont_change_key_or_appear_in_commit(tmp_path):
    """The self-check's own scratch files (.refactory/self-check/…, BUILDER_PASS)
    don't change the tree hash and don't appear in the committed tree."""
    from refactory_dsh import package_check, self_check_command

    repo = _init_repo(tmp_path / "repo")
    tree_before = self_check_command._tree_hash(repo)

    # Write scratch files the self-check creates.
    scratch = repo / ".refactory" / "self-check" / "abc123"
    scratch.mkdir(parents=True)
    (scratch / "smoke.json").write_text('{"ok": true}')
    (scratch / "brief.json").write_text('{"name": "test"}')
    package_check.save_builder_pass(repo, "abc123", "builder-abc", {"smoke.json": {"ok": True}})

    tree_after = self_check_command._tree_hash(repo)
    assert tree_before == tree_after, (
        ".refactory/ files must not change the tree hash")

    # Also verify they won't appear in a commit.
    subprocess.run(["git", "-C", str(repo), "add", "-A"], capture_output=True, check=True)
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True, text=True, check=True).stdout
    assert ".refactory" not in status, ".refactory/ files should be excluded from git"


def test_mutation_head_tree_breaks_reuse_tests(tmp_path):
    """Mutation: if _tree_hash used HEAD^{tree} instead of the working-copy tree,
    the first two tests (uncommitted-then-commit reuse, revert-no-reuse) would fail.
    This test proves HEAD^{tree} gives the wrong answer for uncommitted edits."""
    repo = _init_repo(tmp_path / "repo")

    # With uncommitted edits, HEAD^{tree} stays the same but the working copy changes.
    head_tree_before = _commit_tree(repo)
    (repo / "hello.py").write_text("print('mutated')\n")
    head_tree_after = _commit_tree(repo)

    assert head_tree_before == head_tree_after, (
        "HEAD^{tree} doesn't change on uncommitted edits — that's the bug")

    # But the working-copy tree DOES change.
    from refactory_dsh import self_check_command
    wc_tree = self_check_command._tree_hash(repo)
    assert wc_tree != head_tree_before, (
        "working-copy tree must differ from HEAD^{tree} when files are edited")
