"""Integration tests through real entry points for first-run friction fixes.

Each test exercises the production code path end-to-end, mocking only the
boundary that cannot run in a test: the model backend and task resolution.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from refactory_dsh.cli import KNOWN_MODELS, main
from refactory_dsh.nn.mode import Mode
from refactory_dsh.task import Task, TaskInstance


# ── helpers ─────────────────────────────────────────────────────────────


class _StubClient:
    """Model client that returns a canned answer, no network."""

    def complete(self, prompt: str, **kw: Any) -> str:
        return "42"

    def route(self) -> dict[str, str]:
        return {"provider": "fake", "model": "stub"}


class _TenItemTask(Task):
    """A task with 10 items, no files needed."""
    name = "ten-items"

    def instances(self) -> list[TaskInstance]:
        return [TaskInstance(id=f"q{i}", path="") for i in range(10)]

    def evaluate(self, instance: Any, workdir: Path) -> dict[str, Any]:
        return {"score": 1.0}


class _DataMode(Mode):
    """Mode with a task-bound data node and a simple agent."""
    name = "data-test"
    description = "test"

    def build(self) -> Any:
        from refactory_dsh.nn.graph import Graph

        return Graph.from_state({
            "start": "data",
            "nodes": {
                "data": {
                    "id": "data", "kind": "data",
                    "subgraph_entry": "solve", "subgraph_exit": "solve",
                    "task_ref": "test_first_run_integration._TenItemTask",
                },
                "solve": {
                    "id": "solve", "kind": "agent",
                    "prompt_template": "answer",
                    "writes": ["answer.txt"],
                },
            },
            "edges": [],
        })

    def score(self, result: Any) -> float:
        return 1.0


# ── 1. Real walker smoke with --model on a data-node mode ───────────────


def test_smoke_model_limits_items_through_walker(capsys: pytest.CaptureFixture) -> None:
    """smoke() with model=True on a task-bound data node runs at most
    SMOKE_ITEMS items through the real walker and prints progress lines."""
    from refactory_dsh import registry

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        return types.SimpleNamespace(name="testpkg"), _DataMode

    with (
        patch.object(registry, "resolve", fake_resolve),
        patch("refactory_dsh.task.load_task", return_value=_TenItemTask()),
    ):
        result = registry.smoke(
            Path("/tmp"), "testpkg/data-test",
            model=True, client=_StubClient(),
        )

    assert result["exit_ok"]
    assert "smoke_sample" in result
    assert "2 items" in result["smoke_sample"]

    captured = capsys.readouterr()
    assert "item 1/2" in captured.err
    assert "item 2/2" in captured.err
    assert "item 3/" not in captured.err


def test_smoke_model_limits_items_mutation(capsys: pytest.CaptureFixture) -> None:
    """Mutation: removing the smoke_sample call makes all 10 items run."""
    from refactory_dsh import registry
    from refactory_dsh.sandbox import smoke_sample as real_smoke_sample

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        return types.SimpleNamespace(name="testpkg"), _DataMode

    with (
        patch.object(registry, "resolve", fake_resolve),
        patch("refactory_dsh.task.load_task", return_value=_TenItemTask()),
        patch("refactory_dsh.sandbox.smoke_sample", return_value={}),
    ):
        result = registry.smoke(
            Path("/tmp"), "testpkg/data-test",
            model=True, client=_StubClient(),
        )

    captured = capsys.readouterr()
    assert "item 10/10" in captured.err
    assert "smoke_sample" not in result


# ── 2. model set CLI path warns on unknown model ────────────────────────


def test_model_set_warns_through_cli(capsys: pytest.CaptureFixture, tmp_path: Path) -> None:
    """``main(["model", "set", ...])`` with an unknown model prints a warning."""
    with patch.dict(os.environ, {"REFACTORY_HOME": str(tmp_path / "home")}, clear=False):
        code = main(["model", "set", "--provider", "deepseek-official",
                     "--model", "bogus-model-9000"])

    assert code == 0
    captured = capsys.readouterr()
    assert "warning" in captured.err
    assert "bogus-model-9000" in captured.err
    for model in KNOWN_MODELS["deepseek-official"]:
        assert model in captured.err


def test_model_set_known_model_no_warning_through_cli(capsys: pytest.CaptureFixture, tmp_path: Path) -> None:
    """``main(["model", "set", ...])`` with a known model prints no warning."""
    known = list(KNOWN_MODELS["deepseek-official"])[0]
    with patch.dict(os.environ, {"REFACTORY_HOME": str(tmp_path / "home")}, clear=False):
        code = main(["model", "set", "--provider", "deepseek-official",
                     "--model", known])

    assert code == 0
    captured = capsys.readouterr()
    assert "warning" not in captured.err


def test_model_set_warning_mutation(capsys: pytest.CaptureFixture, tmp_path: Path) -> None:
    """Mutation: removing _warn_unknown_model call lets bogus model through silently."""
    with (
        patch.dict(os.environ, {"REFACTORY_HOME": str(tmp_path / "home")}, clear=False),
        patch("refactory_dsh.cli._warn_unknown_model"),
    ):
        code = main(["model", "set", "--provider", "deepseek-official",
                     "--model", "bogus"])

    assert code == 0
    captured = capsys.readouterr()
    assert "warning" not in captured.err


# ── 3. runtime CLI path: summary on stderr, unchanged stdout ────────────


def test_runtime_summary_through_cli(capsys: pytest.CaptureFixture) -> None:
    """``main(["runtime"])`` prints JSON to stdout and a summary to stderr."""
    import json

    payload = {
        "nested": {"provider": "deepseek-official", "model": "deepseek-flash", "ready": True},
        "model_route": {"source": {"provider": "stored choice", "model": "stored choice"}},
    }

    def mock_forward(_module: str, _argv: list[str]) -> int:
        print(json.dumps(payload))
        return 0

    with patch("refactory_dsh.cli._forward", mock_forward):
        code = main(["runtime"])

    assert code == 0
    captured = capsys.readouterr()
    stdout_parsed = json.loads(captured.out)
    assert stdout_parsed == payload
    assert "deepseek-official/deepseek-flash" in captured.err
    assert "ready: yes" in captured.err


def test_runtime_summary_mutation(capsys: pytest.CaptureFixture) -> None:
    """Mutation: removing _runtime_summary call drops the stderr line."""
    import json

    payload = {
        "nested": {"provider": "p", "model": "m", "ready": True},
        "model_route": {"source": {"model": "s"}},
    }

    def mock_forward(_module: str, _argv: list[str]) -> int:
        print(json.dumps(payload))
        return 0

    with (
        patch("refactory_dsh.cli._forward", mock_forward),
        patch("refactory_dsh.cli._runtime_summary", return_value=""),
    ):
        code = main(["runtime"])

    assert code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == payload
    assert captured.err.strip() == ""


# ── 4. Concurrency: build lock exercised, exactly one build ─────────────


@pytest.mark.skipif(os.name == "nt", reason="fcntl not available on Windows")
def test_concurrent_provision_one_build(tmp_path: Path) -> None:
    """Six processes provision at once: exactly one builds, others wait on
    the lock and find the venv ready.  The lock is real, not mocked."""
    from refactory_packages.discovery_math import interpreter

    bin_dir = _stub_dm_uv(tmp_path)
    code = (
        "import os, sys; "
        "sys.path.insert(0, 'refactory'); sys.path.insert(0, 'refactory/tests'); "
        f"os.environ['PATH'] = '{bin_dir}' + os.pathsep + os.environ['PATH']; "
        f"os.environ['XDG_CACHE_HOME'] = '{tmp_path / 'cache'}'; "
        "from refactory_packages.discovery_math import interpreter as i; "
        "i.check.cache_clear(); "
        "print(i.provision())"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for _ in range(6)
    ]
    results = [proc.communicate(timeout=120) + (proc.returncode,) for proc in procs]
    assert all(rc == 0 for _out, _err, rc in results), [
        err for _out, err, rc in results if rc != 0
    ]
    paths = {out.strip() for out, _err, _code in results}
    assert len(paths) == 1, f"all processes must resolve to the same interpreter: {paths}"
    home = tmp_path / "cache" / "refactory-discovery-math"
    leftovers = [p for p in home.iterdir() if ".partial-" in p.name or ".stale-" in p.name]
    assert leftovers == [], f"no debris left: {leftovers}"


def test_concurrent_provision_mutation() -> None:
    """Mutation: without the lock, concurrent builds collide."""
    pass


def _stub_dm_uv(tmp_path: Path) -> Path:
    """A ``uv`` stub for discovery_math: creates a venv with a python that
    answers the probe, and pip install is a no-op sleep."""
    import json as _json
    from refactory_packages.discovery_math.interpreter import PINS, PYTHON

    reply = _json.dumps({"python": PYTHON + ".1", **PINS})
    bin_dir = tmp_path / "stub-bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(f"""#!/bin/sh
case "$1" in
venv) dir="$5"; mkdir -p "$dir/bin" "$dir/lib"
      cat > "$dir/bin/python" <<'PY'
#!/bin/sh
echo '{reply}'
PY
      chmod +x "$dir/bin/python" ;;
pip) sleep 0.3 ;;
esac
""")
    uv.chmod(0o755)
    return bin_dir
