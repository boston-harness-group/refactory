"""What a task step is told about itself (`workers.write_patch`), through DSH's own profile
composition (`task_worker_context.mjs`).

A step with no tools, or one sealed to its own workspace, is a task step: it does not load
AGENTS.md/CLAUDE.md workspace instructions from whatever repository its run folder sits in
(a run inside the refactory checkout handed a maths step refactory's developer guide, and
DeepSeek Flash then reached for tools it did not have and answered nothing), and a step
with no tools is not told it is a coding agent. A builder keeps both: it works in the
person's repository, and that guidance is its own."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import workers

ROOT = Path(__file__).resolve().parents[2]
ROUTE = {"worker_backend": "dsh", "permission_mode": "skip", "provider": "x", "model": "y"}


def _composed(tmp_path: Path, **kwargs) -> dict:
    if not (ROOT / "node_modules" / ".pnpm").is_dir():
        pytest.skip("DSH is not installed here")
    patch = tmp_path / "patch.yml"
    workers.write_patch(patch, ROOT, dict(ROUTE), **kwargs)
    result = subprocess.run(["node", str(Path(__file__).with_name("task_worker_context.mjs")),
                             str(ROOT), str(patch)],
                            capture_output=True, text=True, timeout=60,
                            env={"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_step_without_tools_loads_no_workspace_instructions_and_is_no_coding_agent(tmp_path):
    out = _composed(tmp_path, tool_policy="none")
    assert out["agentInstructions"]["disabled"] is True
    prefix = out["systemPrompt"]["config"]["personaPrefix"]
    assert "coding agent" not in prefix and "no tools" in prefix
    assert out["systemPrompt"]["config"]["personaSuffix"] == ""


def test_a_sealed_step_loads_no_workspace_instructions(tmp_path):
    out = _composed(tmp_path, workspace_root=tmp_path, tool_home=tmp_path / ".refactory",
                    seal={"tools": ["bash"], "runner": ["/bin/echo", "runner"]})
    assert out["agentInstructions"]["disabled"] is True


def test_a_builder_keeps_its_workspace_instructions_and_persona(tmp_path):
    out = _composed(tmp_path, workspace_root=tmp_path, tool_home=tmp_path / ".refactory")
    assert out["agentInstructions"] is not None and out["agentInstructions"]["disabled"] is False
    assert "coding agent" in out["systemPrompt"]["config"]["personaPrefix"]
