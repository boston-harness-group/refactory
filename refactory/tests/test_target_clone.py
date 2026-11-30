"""A built mode's git target is cloned into the run, never written (C40).

A built mode that changes a person's repository used to add a ``refactory/run-<id>``
branch and a linked worktree to it. Now the run clones the repository into its own
folder (``target-snapshot/<name>``), commits the person's working state on top, works
there, and returns the change as a patch and files under ``result/``, as a plain folder's
run does (C31). The person's repository -- every file, ``.git`` included, its branches,
worktrees and stashes -- is byte-identical afterwards. fix_pack (`repo_change`'s example)
runs end to end on the walker, and on the TS spine with ``--run-slow``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import registry, repo_change, target_snapshot
from refactory_dsh.paths import REPO_ROOT
from tests_support import VERIFICATION_ANSWER, FakeModel, git, git_repo

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
DRAIN_AGENT = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/data-drain-agent.mts"
PYTHON_BIN = str(REPO_ROOT / ".venv/bin")

CHECK = 'python -c "from app import answer; assert answer() == 42, answer()"'
FIX = (f"===EDIT: app.py===\n{repo_change.SEARCH}\n    return 41\n{repo_change.DIVIDER}\n"
       f"    return 42\n{repo_change.REPLACE}\n")

RUNTIMES = [
    "walker",
    pytest.param("spine", marks=[pytest.mark.slow, pytest.mark.skipif(
        NODE is None or not (REPO_ROOT / "packages/workflow/workflow-spine/node_modules/"
                             "@deepseek-ai/cordis").exists(),
        reason="the spine drain needs Node and the installed workspace (pnpm install)")])]


def _tree(root: Path) -> dict[str, tuple[int, str]]:
    """Every entry under ``root``, ``.git`` included: its mode and what it holds."""
    found: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        if path.is_symlink():
            held = "link:" + os.readlink(path)
        elif path.is_file():
            held = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            held = "dir"
        found[str(path.relative_to(root))] = (mode, held)
    return found


def _state(repo: Path, linked: Path) -> dict[str, object]:
    """The person's repository as they see it: files, refs, worktrees and stashes."""
    return {"files": _tree(repo), "linked": _tree(linked),
            "branches": git(repo, "branch", "-a", "-v"),
            "worktrees": git(repo, "worktree", "list", "--porcelain"),
            "stashes": git(repo, "stash", "list")}


@pytest.fixture
def person(tmp_path) -> tuple[Path, Path]:
    """A repository with a stash, a linked worktree, and staged, unstaged, untracked,
    deleted and ignored changes."""
    repo = git_repo(tmp_path / "person")
    (repo / "app.py").write_text("def answer():\n    return 40\n")
    (repo / "notes.txt").write_text("a\n")
    (repo / "gone.txt").write_text("x\n")
    (repo / ".gitignore").write_text("build/\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    (repo / "notes.txt").write_text("stashed\n")
    git(repo, "stash", "push", "-q")
    linked = tmp_path / "person-feature"
    git(repo, "worktree", "add", "-q", str(linked), "-b", "feature")
    (repo / "app.py").write_text("def answer():\n    return 41\n")
    git(repo, "add", "app.py")
    (repo / "notes.txt").write_text("b\n")
    (repo / "new.txt").write_text("untracked\n")
    (repo / "gone.txt").unlink()
    (repo / "build").mkdir()
    (repo / "build" / "out.bin").write_bytes(b"\0ignored")
    return repo, linked


def _spine(workdir: Path, target: Path) -> dict:
    """fix_pack through the real TS spine drain, its agents answered by script."""
    from refactory_dsh import lowering

    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    state = mode.state_dict()
    state["knobs"]["check"]["value"] = CHECK
    state["knobs"]["target"]["value"] = str(target)
    workdir.mkdir(parents=True)
    graphs = workdir.parent / "graphs"
    lowering.write_declarations(state, workdir)
    graph_path, _ = lowering.write_mode_graph(state, graphs, name="fix")
    responses = graphs / "responses.json"
    responses.write_text(json.dumps({"emit": FIX, "verifier": VERIFICATION_ANSWER}))
    env = {**os.environ, "REFACTORY_WORKDIR": str(workdir), "PYTHONPATH": str(HERE),
           **lowering.knob_environment(state)}
    env["PATH"] = f"{PYTHON_BIN}:{env.get('PATH', '')}"
    done = subprocess.run([str(NODE), "--import", "tsx/esm", str(DRAIN_AGENT), str(graph_path), str(workdir),
                           f"{PYTHON_BIN}/python", "120000", str(responses)],
                          capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=600, env=env)
    return {"ok": (workdir / "result.json").exists(), "error": done.stderr[-3000:], "stderr": done.stderr}


def _walker(workdir: Path, target: Path) -> dict:
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    result = mode.run(workdir, model=FakeModel([FIX, VERIFICATION_ANSWER]),
                      task={"check": CHECK, "target": str(target)})
    return {"ok": result.exit_ok, "error": result.error}


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_git_target_is_cloned_and_the_repository_left_byte_identical(person, tmp_path, runtime, capsys):
    repo, linked = person
    before = _state(repo, linked)
    run = tmp_path / "run"
    outcome = (_spine if runtime == "spine" else _walker)(run, repo)
    assert outcome["ok"], outcome["error"]
    assert _state(repo, linked) == before, "the person's repository was written"

    payload = json.loads((run / "result.json").read_text())
    clone = Path(payload["target"])
    assert clone == (run / target_snapshot.SNAPSHOTS / "person").resolve()
    assert payload["snapshot_of"] == str(repo.resolve())
    # The run started from the person's working state: staged, unstaged, untracked and
    # deleted, not what the ignores leave out, with their history and branches, no remote.
    base = payload["base"]
    assert git(clone, "show", f"{base}:app.py") == "def answer():\n    return 41"
    assert git(clone, "show", f"{base}:notes.txt") == "b"
    assert sorted(git(clone, "ls-tree", "-r", "--name-only", base).splitlines()) == [
        ".gitignore", "app.py", "new.txt", "notes.txt"]
    assert git(clone, "rev-parse", f"{base}~1") == git(repo, "rev-parse", "HEAD")
    assert "feature" in git(clone, "branch", "--list", "feature") and git(clone, "remote") == ""
    assert payload["changed"] == ["app.py"] and payload["deleted"] == []

    # The patch applies to the person's working state.
    fresh = tmp_path / "fresh"
    shutil.copytree(repo, fresh, symlinks=True)
    subprocess.run(["git", "apply", payload["patch"]], cwd=fresh, check=True, capture_output=True)
    assert (fresh / "app.py").read_text() == "def answer():\n    return 42\n"
    assert (Path(payload["result_files"]) / "app.py").read_text() == "def answer():\n    return 42\n"
    if runtime == "walker":
        said = capsys.readouterr().err
        assert f"refactory: the run changed 1 file(s), in {payload['result_files']}: app.py." in said


def test_with_branch_in_target_the_branch_is_made_in_the_repository(person, tmp_path):
    repo, _ = person
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    # Without include_uncommitted the run starts from the committed HEAD, as design's does.
    from_head = FIX.replace("    return 41\n", "    return 40\n", 1)
    result = mode.run(tmp_path / "run", model=FakeModel([from_head, VERIFICATION_ANSWER]),
                      task={"check": CHECK, "target": str(repo), "branch_in_target": True})
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert payload["target"] == str(repo.resolve()) and "snapshot_of" not in payload
    assert git(repo, "branch", "--list", payload["branch"]).strip()
    assert not (tmp_path / "run" / target_snapshot.SNAPSHOTS).exists()


def test_design_and_create_keep_working_in_the_repository():
    """Design's prepare opens its pull request from the person's repository, at their
    request, so it declares no clone knob; built modes do."""
    from refactory_dsh.design import DesignMode
    from refactory_dsh.fast import DesignFastMode

    assert repo_change.BRANCH_IN_TARGET not in DesignMode().declare()
    assert repo_change.BRANCH_IN_TARGET not in DesignFastMode().declare()
    fix = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    assert fix.declare()[repo_change.BRANCH_IN_TARGET].default is False
