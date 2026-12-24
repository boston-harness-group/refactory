"""Non-workspace agents with tools are confined to workspace-write at the run directory."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import workers
from refactory_dsh.model import DshModelClient


PROJECT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.usefixtures("graph_profile_home")


def _capture_patch(seen: list[list[dict[str, Any]]]):
    """Intercept _run_completion and collect every JSON patch file's rows."""
    def inspect(client, argv, _workdir, _stop_at=None, _budget_s=None, task=None, target_workdir=None):
        for i, arg in enumerate(argv):
            if arg == "--patch" and i + 1 < len(argv):
                path = Path(argv[i + 1])
                if path.exists():
                    try:
                        seen.append(json.loads(path.read_text()))
                    except json.JSONDecodeError:
                        pass
        return subprocess.CompletedProcess(argv, 0, "done", "")
    return inspect


def _policies(patches: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Extract sandbox-policy entries from patch rows."""
    return [row["config"] for rows in patches for row in rows
            if row.get("id") == "sandbox-policy"]


# ── spine path ─────────────────────────────────────────────────────────────────

class TestSpineConfinement:

    def test_non_workspace_agent_gets_workspace_write_at_run_dir(self, tmp_path, monkeypatch):
        """An agent without a workspace, with tools, gets workspace-write rooted at the
        run directory, not danger-full-access."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        seen: list[list[dict[str, Any]]] = []
        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen))
        client = DshModelClient(permission_mode="skip")
        workdir = tmp_path / "run"
        workdir.mkdir()
        client.complete("test prompt", workdir=workdir, cwd=workdir, confine=True)
        policies = _policies(seen)
        assert len(policies) >= 1
        assert policies[0]["mode"] == "workspace-write"
        assert policies[0]["workspaceRoot"] == str(workdir.resolve())

    def test_non_workspace_agent_without_confine_gets_danger(self, tmp_path, monkeypatch):
        """An agent without confine=True still gets danger-full-access (baseline)."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        # Off a shielded platform, as before. On Linux and macOS a call with tools and no
        # workspace now works in its own folder under the credential cover (test_run_confine's
        # test_a_direct_call_with_tools_works_in_its_own_folder_under_the_cover).
        from refactory_dsh import run_confine

        monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
        seen: list[list[dict[str, Any]]] = []
        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen))
        client = DshModelClient(permission_mode="skip")
        workdir = tmp_path / "run"
        workdir.mkdir()
        client.complete("test prompt", workdir=workdir)
        policies = _policies(seen)
        assert len(policies) >= 1
        assert policies[0]["mode"] == "danger-full-access"

    def test_tmpdir_points_inside_run(self, tmp_path, monkeypatch):
        """When a non-workspace agent is confined, TMPDIR is inside the run."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        seen_env: dict[str, str | None] = {}

        def inspect(client, argv, _workdir, _stop_at=None, _budget_s=None, task=None, target_workdir=None):
            seen_env.update(client._environment())
            return subprocess.CompletedProcess(argv, 0, "done", "")

        monkeypatch.setattr(DshModelClient, "_run_completion", inspect)
        client = DshModelClient(permission_mode="skip")
        workdir = tmp_path / "run"
        workdir.mkdir()
        from refactory_dsh import run_confine

        env = run_confine.agent_environment(workdir)
        client.complete("test prompt", workdir=workdir, cwd=workdir, confine=True, env=env)
        for name in ("TMPDIR", "TMP", "TEMP"):
            assert seen_env[name] == str(workdir / ".agent" / "tmp")


# ── worker_node integration ───────────────────────────────────────────────────

class TestWorkerNodeConfinement:

    def test_non_workspace_agent_node_confined_in_built_run(self, tmp_path, monkeypatch):
        """worker_node.execute requests confinement for a non-workspace agent
        with tools in a built-mode run.  The test environment may not have a
        shield, so run_confine.apply can fall back to danger-full-access; what
        we verify is that worker_node passes confine=True (the shield-available
        case is tested at the DshModelClient level in TestSpineConfinement)."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        confine_values: list[bool] = []
        handed: list[dict[str, Any]] = []
        orig_complete = DshModelClient.complete

        def spy_complete(self_client, prompt, **kw):
            confine_values.append(kw.get("confine", False))
            handed.append(dict(kw.get("env") or {}))
            return orig_complete(self_client, prompt, **kw)

        monkeypatch.setattr(DshModelClient, "complete", spy_complete)
        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch([]))

        from refactory_dsh.worker_node import execute

        workdir = tmp_path / "run"
        workdir.mkdir()
        meta = workdir / ".refactory"
        meta.mkdir()
        (meta / "confine.json").write_text('{"package":"test","by":"test"}')
        spec = {
            "schema_version": 1,
            "node_id": "code_reviewer",
            "kind": "agent",
            "prompt_template": "Review the code.",
            "prompt": "Review the code.",
            "reads": (),
            "writes": ("reviews/code-review.md",),
            "produces": ("code_review",),
            "model_context": {"permission_mode": "skip"},
        }
        try:
            execute(spec, workdir)
        except Exception:
            pass
        assert any(confine_values), \
            "worker_node must pass confine=True for non-workspace agent with tools"
        # Its temporary folder is the one a confined agent may write (`run_confine.
        # agent_tmp`), made before the agent starts: never inside the run's
        # ``.refactory``, which the shield makes read only to it.
        from refactory_dsh import run_confine

        tmp = run_confine.agent_tmp(workdir)
        assert handed and all(env == dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(tmp)) for env in handed)
        assert tmp.is_dir() and meta not in tmp.parents
        assert tmp == run_confine.Confinement(workdir, "test", "test").tmp()

    def test_authoring_agent_confined(self, tmp_path, monkeypatch):
        """An authoring-loop agent (no confine.json) IS confined — authoring
        agents get workspace-write at the run directory like built-mode agents."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        seen: list[list[dict[str, Any]]] = []
        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen))

        from refactory_dsh.worker_node import execute

        workdir = tmp_path / "run"
        workdir.mkdir()
        (workdir / ".refactory").mkdir()
        spec = {
            "schema_version": 1,
            "node_id": "code_reviewer",
            "kind": "agent",
            "prompt_template": "Review the code.",
            "prompt": "Review the code.",
            "reads": (),
            "writes": ("reviews/code-review.md",),
            "produces": ("code_review",),
            "model_context": {"permission_mode": "skip"},
        }
        try:
            execute(spec, workdir)
        except Exception:
            pass
        policies = _policies(seen)
        assert any(p["mode"] == "workspace-write" for p in policies), \
            f"authoring agent should get workspace-write, got {policies}"

    def test_tool_policy_none_not_confined(self, tmp_path, monkeypatch):
        """An agent with tool_policy='none' is not confined (no tools to confine)."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        seen: list[list[dict[str, Any]]] = []
        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen))

        from refactory_dsh.worker_node import execute

        workdir = tmp_path / "run"
        workdir.mkdir()
        (workdir / ".refactory").mkdir()
        spec = {
            "schema_version": 1,
            "node_id": "judge",
            "kind": "agent",
            "prompt_template": "Judge the work.",
            "prompt": "Judge the work.",
            "reads": (),
            "writes": ("verdict.md",),
            "produces": ("verdict",),
            "tool_policy": "none",
            "model_context": {"permission_mode": "skip"},
        }
        try:
            execute(spec, workdir)
        except Exception:
            pass
        if seen:
            policies = _policies(seen)
            for p in policies:
                assert p.get("mode") != "workspace-write", \
                    "tool_policy=none should not get workspace-write confinement"


# ── walker path ───────────────────────────────────────────────────────────────

class TestWalkerConfinement:

    def test_ask_model_passes_confinement_params(self):
        """_ask_model forwards confine, cwd and env to the model client."""
        from refactory_dsh.nn.executor.op_child import _ask_model

        received: dict[str, Any] = {}

        class MockClient:
            def complete(self, prompt, *, system="", workdir=None, cwd=None,
                         confine=False, env=None):
                received["confine"] = confine
                received["cwd"] = cwd
                received["env"] = env
                received["workdir"] = workdir
                return "ok"

        run_dir = Path("/tmp/test-run")
        env = {"TMPDIR": "/tmp/test-run/.agent/tmp"}
        result = _ask_model(MockClient(), "prompt", system="", workdir=run_dir,
                            confine=True, cwd=run_dir, env=env)
        assert result == "ok"
        assert received["confine"] is True
        assert received["cwd"] == run_dir
        assert received["env"] == env

    def test_ask_model_without_confinement_unchanged(self):
        """_ask_model without confinement params works as before."""
        from refactory_dsh.nn.executor.op_child import _ask_model

        received: dict[str, Any] = {}

        class MockClient:
            def complete(self, prompt, *, system="", workdir=None):
                received["workdir"] = workdir
                return "ok"

        run_dir = Path("/tmp/test-run")
        result = _ask_model(MockClient(), "prompt", system="", workdir=run_dir)
        assert result == "ok"
        assert received["workdir"] == run_dir
        assert "confine" not in received
        assert "cwd" not in received


# ── mutation checks ──────────────────────────────────────────────────────────

class TestMutationChecks:

    def test_confine_true_required_for_workspace_write(self, tmp_path, monkeypatch):
        """Without confine=True, workspace_root is None → danger-full-access.
        This verifies the mutation: removing confine=True breaks confinement."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        # Off a shielded platform, as before. On Linux and macOS a call with tools and no
        # workspace now works in its own folder under the credential cover (test_run_confine's
        # test_a_direct_call_with_tools_works_in_its_own_folder_under_the_cover).
        from refactory_dsh import run_confine

        monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
        seen_with: list[list[dict[str, Any]]] = []
        seen_without: list[list[dict[str, Any]]] = []

        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen_with))
        client = DshModelClient(permission_mode="skip")
        workdir = tmp_path / "with"
        workdir.mkdir()
        client.complete("test", workdir=workdir, cwd=workdir, confine=True)

        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen_without))
        client2 = DshModelClient(permission_mode="skip")
        workdir2 = tmp_path / "without"
        workdir2.mkdir()
        client2.complete("test", workdir=workdir2, cwd=workdir2, confine=False)

        with_policies = _policies(seen_with)
        without_policies = _policies(seen_without)
        assert with_policies[0]["mode"] == "workspace-write"
        assert without_policies[0]["mode"] == "danger-full-access"

    def test_cwd_required_for_workspace_write(self, tmp_path, monkeypatch):
        """Without cwd, _confine is False even with confine=True."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        # Off a shielded platform, as before. On Linux and macOS a call with tools and no
        # workspace now works in its own folder under the credential cover (test_run_confine's
        # test_a_direct_call_with_tools_works_in_its_own_folder_under_the_cover).
        from refactory_dsh import run_confine

        monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
        seen: list[list[dict[str, Any]]] = []
        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen))
        client = DshModelClient(permission_mode="skip")
        workdir = tmp_path / "run"
        workdir.mkdir()
        client.complete("test", workdir=workdir, confine=True)
        policies = _policies(seen)
        assert policies[0]["mode"] == "danger-full-access", \
            "confine=True without cwd should still produce danger-full-access"

    def test_authoring_agent_confined_without_confine_json(self, tmp_path, monkeypatch):
        """An authoring agent (no confine.json) must still be confined.
        Mutation check: adding a confine.json condition would break this."""
        monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
        from refactory_dsh.worker_node import execute

        seen: list[list[dict[str, Any]]] = []
        monkeypatch.setattr(DshModelClient, "_run_completion", _capture_patch(seen))
        workdir = tmp_path / "authoring"
        workdir.mkdir()
        (workdir / ".refactory").mkdir()
        spec = {
            "schema_version": 1,
            "node_id": "overwatch",
            "kind": "agent",
            "prompt_template": "Run checks.",
            "prompt": "Run checks.",
            "reads": (),
            "writes": ("overwatch.md",),
            "produces": ("overwatch",),
            "model_context": {"permission_mode": "skip"},
        }
        try:
            execute(spec, workdir)
        except Exception:
            pass
        policies = _policies(seen)
        assert any(p["mode"] == "workspace-write" for p in policies), \
            "authoring agent without confine.json must still be confined"

    def test_inputs_originals_inside_run(self, tmp_path):
        """The inputs originals store is inside the run directory, so a confined
        agent can write it (workspace-write allows writes to the run folder)."""
        from refactory_dsh import run_inputs
        store = run_inputs._store(tmp_path / "some-run")
        assert str(store).startswith(str(tmp_path / "some-run")), \
            f"inputs originals store must be inside the run, got {store}"
