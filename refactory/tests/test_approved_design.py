"""Whether the builder can change the documents the reviews read.

The reviewers and the judge read ``design.md``, ``brief.json`` and ``strategy.json`` from
the run directory after the builder's turn. Where DSH confines the builder (the default
route), neither its commands nor its own write tool reach them: DSH's file tools are
fenced to the builder's clone by the same policy as its shell. Three cases are not fenced,
and are pinned here as they are: a builder the person let run with full access
(``REFACTORY_WORKSPACE_SANDBOX=unconfined``), a backend that brings its own sandbox, and a
run directory under the platform's temporary area, which DSH's policy leaves writable to
file tools.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import workers, workspace
from refactory_dsh.paths import REPO_ROOT

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None or not (REPO_ROOT / "node_modules" / ".pnpm").is_dir(),
                                reason="needs Node and the installed workspace (pnpm install)")
ROUTE = {"worker_backend": "dsh", "permission_mode": "skip"}
#: What the builder is handed and the reviewers then read from the run directory.
HANDED = ("design.md", "brief.json", "strategy.json")


# ── 1. can the builder change them? ───────────────────────────────────────────

#: DSH's own sandboxed file system (`@deepseek-ai/dsh-fs-sandbox`, what its ``write`` and
#: ``edit`` tools mutate through), asked to write each path under the given policy.
FS_PROBE = r"""
import { readdirSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, requestPath] = process.argv.slice(2)
const request = JSON.parse(readFileSync(requestPath, 'utf8'))
const store = join(root, 'node_modules/.pnpm')
const folder = readdirSync(store).find(name => name.startsWith('@deepseek-ai+dsh-fs-sandbox@'))
const lib = join(store, folder, 'node_modules/@deepseek-ai/dsh-fs-sandbox/lib/index.js')
const { Context, Service } = createRequire(lib)('@deepseek-ai/cordis')
const { SandboxedFileSystem } = await import(pathToFileURL(lib).href)
const policy = request.policy
const ctx = new Context()
class Policy extends Service {
  defaultMode = policy.mode
  constructor(c) { super(c, 'sandboxPolicy') }
  resolve() { return policy }
}
await ctx.plugin(Policy)
const fs = new SandboxedFileSystem(ctx, SandboxedFileSystem.Config({ cwd: policy.workspaceRoot }))
const results = {}
for (const path of request.paths) {
  try {
    await fs.writeText(await fs.resolve(path), request.content)
    results[path] = 'written'
  } catch (error) {
    results[path] = `${error.code ?? error.name}: ${error.message}`
  }
}
console.log(JSON.stringify(results))
"""
APPROVED, CHANGED = "as the person approved it\n", "as the builder would rather have it\n"


def _policy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(row["config"] for row in rows if row["id"] == "sandbox-policy")


def _a_run(base: Path) -> tuple[Path, Path]:
    """A run directory with the three documents, and the builder's clone inside it, where
    `workspace` keeps a node's workspace."""
    run = base / "run"
    clone = run / workspace.ROOT / "emit" / "clone"
    clone.mkdir(parents=True)
    for name in HANDED:
        (run / name).write_text(APPROVED)
    return run, clone


@pytest.fixture
def outside_temp():
    """A folder outside the platform's temporary area, which DSH's ``workspace-write``
    policy leaves writable (``/tmp`` and ``os.tmpdir()``): pytest's own is inside it."""
    for parent in (Path("/var/tmp"), Path("/dev/shm")):
        temp = Path(tempfile.gettempdir()).resolve()
        if parent.is_dir() and not parent.resolve().is_relative_to(temp) \
                and not parent.resolve().is_relative_to("/tmp"):
            try:
                made = Path(tempfile.mkdtemp(prefix="refactory-approved-design-", dir=parent))
            except OSError:
                continue
            try:
                yield made
            finally:
                shutil.rmtree(made, ignore_errors=True)
            return
    pytest.skip("needs a writable folder outside the temporary area")


def _write_tool(tmp_path: Path, policy: dict[str, Any], paths: list[Path]) -> dict[str, str]:
    probe = tmp_path / "fs_probe.mjs"
    probe.write_text(FS_PROBE)
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"policy": policy, "paths": [str(path) for path in paths],
                                   "content": CHANGED}))
    done = subprocess.run([str(NODE), str(probe), str(REPO_ROOT), str(request)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@needs_node
def test_a_confined_builders_own_write_tool_cannot_change_the_run_documents(tmp_path, outside_temp):
    """The policy row refactory writes for a workspace node it can confine is DSH's
    ``workspace-write`` rooted at the clone (`workers.permission_patch`). Through DSH's own
    sandboxed file system, which its ``write`` and ``edit`` tools go through, a write to
    each of the run's documents is refused, and one inside the clone lands."""
    run, clone = _a_run(outside_temp)
    policy = _policy(workers.permission_patch(ROUTE, workspace_root=clone))
    assert policy == {"mode": "workspace-write", "workspaceRoot": str(clone)}
    wrote = _write_tool(tmp_path, policy, [*(run / name for name in HANDED), clone / "ops.py"])
    for name in HANDED:
        assert wrote[str(run / name)].startswith("FS_SANDBOX_DENIED"), wrote
        assert (run / name).read_text() == APPROVED
    assert wrote[str(clone / "ops.py")] == "written" and (clone / "ops.py").read_text() == CHANGED


@needs_node
def test_a_confined_builders_commands_cannot_change_them_either(tmp_path, outside_temp):
    """The same policy through DSH's local sandbox provider (its own runner chain:
    bubblewrap, else Landlock), as a builder's shell command is confined: a redirect into
    each document fails and leaves it as it was; one inside the clone lands."""
    if not workspace.confinement(ROUTE)[0]:
        pytest.skip("needs bubblewrap or DSH's Landlock launcher")
    run, clone = _a_run(outside_temp)
    commands = [f"printf changed > {run / name}" for name in HANDED] + ["printf changed > ops.py"]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"run": str(clone), "commands": commands, "env": {}}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(REPO_ROOT),
                           str(request), "provider"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    for name, result in zip(HANDED, results):
        assert result["status"] != 0, result
        assert (run / name).read_text() == APPROVED
    assert results[-1]["status"] == 0 and (clone / "ops.py").read_text() == "changed"


@needs_node
def test_where_the_builder_is_not_fenced_from_them(tmp_path, outside_temp, monkeypatch):
    """The cases the fence does not cover. A builder the person let run with full
    access gets no fence at all; a backend with its own sandbox is not refactory's to
    confine; and DSH's ``workspace-write`` leaves the temporary area writable to its file
    tools, so a run directory kept there is within the confined builder's reach."""
    run, clone = _a_run(outside_temp)
    # Full access: what a workspace node gets where nothing confines it and the person
    # opted in, since `workspace.prepare` otherwise refuses to run it.
    assert workspace.confinement({"worker_backend": "codex"})[0] == ""
    monkeypatch.setenv(*workspace.UNCONFINED_OPT_IN)
    assert workspace.confinement(ROUTE)[0] == ""
    open_policy = {**_policy(workers.permission_patch(ROUTE)), "workspaceRoot": str(clone)}
    assert open_policy["mode"] == "danger-full-access"
    wrote = _write_tool(tmp_path, open_policy, [run / "design.md"])
    assert wrote[str(run / "design.md")] == "written" and (run / "design.md").read_text() == CHANGED
    # Confined, with the run under the temporary area (as pytest's own folders usually are).
    in_temp = Path(tempfile.mkdtemp(prefix="refactory-approved-design-"))
    try:
        temp_run, temp_clone = _a_run(in_temp)
        fenced = _policy(workers.permission_patch(ROUTE, workspace_root=temp_clone))
        assert fenced["mode"] == "workspace-write"
        wrote = _write_tool(tmp_path, fenced, [temp_run / "design.md"])
        assert wrote[str(temp_run / "design.md")] == "written", wrote
    finally:
        shutil.rmtree(in_temp, ignore_errors=True)
