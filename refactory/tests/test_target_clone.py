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


def _tree(root: Path) -> dict[str, tuple[int, str, int, int, int]]:
    """Every entry under ``root``, ``.git`` included, ``root`` itself too: its mode, what
    it holds, its inode and its modification and change times. A write that puts back
    the same bytes, a file replaced by a copy, a hard link to it (``git clone --shared``
    or a hard-linked clone) all show."""
    found: dict[str, tuple[int, str, int, int, int]] = {}
    for path in [root, *sorted(root.rglob("*"))]:
        info = path.lstat()
        if path.is_symlink():
            held = "link:" + os.readlink(path)
        elif path.is_file():
            held = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            held = "dir"
        found[str(path.relative_to(root))] = (info.st_mode, held, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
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

    assert repo_change.BRANCH_IN_TARGET not in DesignMode().declare()
    fix = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    assert fix.declare()[repo_change.BRANCH_IN_TARGET].default is False


def _clone(tmp_path: Path, repo: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return target_snapshot.clone_repository(repo, run)


def test_relative_submodule_urls_resolve_as_in_the_persons_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "maintenance.auto")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    monkeypatch.setenv("GIT_CONFIG_KEY_1", "gc.auto")
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", "0")
    lib = git_repo(tmp_path / "lib")
    repo = git_repo(tmp_path / "person")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", "../lib", "lib")
    git(repo, "commit", "-qm", "lib")
    linked = tmp_path / "unused"
    linked.mkdir()
    before = _state(repo, linked)
    clone = _clone(tmp_path, repo)
    assert _state(repo, linked) == before
    assert git(clone, "config", "submodule.lib.url") == str(lib)
    assert git(clone, "remote") == ""
    git(clone, "-c", "protocol.file.allow=always", "submodule", "update", "-q", "--init")
    assert (clone / "lib" / "app.py").read_text() == "print('app')\n"


#: A required filter like git-lfs's: its clean stores the content in the repository's own
#: store, its smudge can only give back what is there (or it would need a remote).
_STORE = 'd="$(git rev-parse --path-format=absolute --git-common-dir)/fakelfs"; mkdir -p "$d"'
FILTER = {
    "filter.fake.clean": f'{_STORE}; t="$d/tmp.$$"; cat >"$t"; h=$(git hash-object "$t"); '
                         'mv "$t" "$d/$h"; echo "pointer $h"',
    "filter.fake.smudge": f'{_STORE}; read p h; if [ -f "$d/$h" ]; then cat "$d/$h"; '
                          'else echo "no remote to fetch $h from" >&2; exit 1; fi',
    "filter.fake.required": "true",
}


def test_a_required_smudge_filter_never_runs_on_the_clone(tmp_path, monkeypatch):
    """git-lfs's smudge needs the person's remote: the clone never checks HEAD out, it
    copies what the person has on disk and adds it, which runs the clean filter."""
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(FILTER)))
    for index, (key, value) in enumerate(FILTER.items()):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{index}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{index}", value)
    repo = git_repo(tmp_path / "person")
    (repo / ".gitattributes").write_text("*.dat filter=fake\n")
    (repo / "data.dat").write_text("the real content\n")
    (repo / "app.py").write_text("def answer():\n    return 41\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "data")
    assert git(repo, "cat-file", "-p", "HEAD:data.dat").startswith("pointer ")
    outcome = _walker(tmp_path / "run", repo)
    assert outcome["ok"], outcome["error"]
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert payload["changed"] == ["app.py"]
    clone = Path(payload["target"])
    assert git(clone, "show", f"{payload['base']}:data.dat").startswith("pointer ")


def test_a_base_on_a_remote_tracking_branch_resolves_in_the_clone(tmp_path):
    from refactory_dsh import worktree

    repo = git_repo(tmp_path / "person")
    first = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/main", first)
    (repo / "later.py").write_text("x = 1\n")
    git(repo, "add", "later.py")
    git(repo, "commit", "-qm", "later")
    clone = _clone(tmp_path, repo)
    assert worktree.resolve_base(clone, "origin/main") == first


def test_the_persons_fsmonitor_hook_never_runs(person, tmp_path):
    repo, linked = person
    marker = tmp_path / "fsmonitor-ran"
    hook = tmp_path / "fsmonitor-hook"
    hook.write_text(f"#!/bin/sh\necho ran >> {marker}\nexit 1\n")
    hook.chmod(0o755)
    git(repo, "config", "core.fsmonitor", str(hook))
    marker.unlink(missing_ok=True)
    outcome = _walker(tmp_path / "run", repo)
    assert outcome["ok"], outcome["error"]
    assert not marker.exists(), "the person's fsmonitor hook ran"


def test_sparse_and_factory_files_are_kept_and_a_nested_repository_is_named(tmp_path, capsys):
    repo = git_repo(tmp_path / "person")
    for name in ("keep/a.txt", "out/b.txt", ".factory/c.txt"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(f"{name}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "files")
    git(repo, "sparse-checkout", "set", "--no-cone", "/*", "!/out/")
    assert not (repo / "out" / "b.txt").exists()
    git_repo(repo / "vendor")
    (repo / ".factory" / "c.txt").write_text("changed\n")
    (repo / ".factory" / "runs" / "old").mkdir(parents=True)
    (repo / ".factory" / "runs" / "old" / "log.txt").write_text("an earlier run\n")
    clone = _clone(tmp_path, repo)
    tree = set(git(clone, "ls-tree", "-r", "--name-only", "HEAD").splitlines())
    assert {"keep/a.txt", "out/b.txt", ".factory/c.txt"} <= tree
    assert ".factory/runs/old/log.txt" not in tree, "refactory's own runs are no input"
    assert git(clone, "show", "HEAD:.factory/c.txt") == "changed", "a tracked file there is the person's"
    assert "vendor" not in git(clone, "ls-tree", "--name-only", "HEAD").splitlines()
    assert f"{repo / 'vendor'} is a repository of its own" in capsys.readouterr().err


@pytest.mark.parametrize("driver", ["clean", "process"])
def test_the_guard_never_runs_the_persons_clean_filter(tmp_path, driver):
    """git-lfs's filter (a `process`, or a `clean`) writes .git/lfs: the guard's `git
    status`, re-checking a file whose stat changed, would run it in the person's
    repository."""
    repo = git_repo(tmp_path / "person")
    (repo / ".gitattributes").write_text("*.dat filter=fake\n")
    (repo / "data.dat").write_text("the real content\n")
    (repo / "app.py").write_text("def answer():\n    return 41\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "data")
    store = 'mkdir -p "$(git rev-parse --git-dir)/fake-lfs"; '
    if driver == "clean":
        git(repo, "config", "filter.fake.clean",
            store + 'tee "$(git rev-parse --git-dir)/fake-lfs/oid" >/dev/null; echo pointer')
        git(repo, "config", "filter.fake.required", "true")
    else:
        # A long-running filter process: it only has to start to have written.
        git(repo, "config", "filter.fake.process", store + 'touch "$(git rev-parse --git-dir)/fake-lfs/started"; exit 1')
    os.utime(repo / "data.dat", (1, 1))  # its stat no longer matches the index
    linked = tmp_path / "unused"
    linked.mkdir()
    before = _state(repo, linked)
    outcome = _walker(tmp_path / "run", repo)
    assert outcome["ok"], outcome["error"]
    assert not (repo / ".git" / "fake-lfs").exists(), "the person's clean filter ran"
    assert _state(repo, linked) == before


def test_a_repository_that_borrows_objects_is_cloned_without_borrowing(tmp_path):
    """An alternates file in the person's repository is not carried into the clone: its
    objects are copied, so the clone never reads or writes through someone else's store."""
    lender = git_repo(tmp_path / "lender")
    repo = tmp_path / "person"
    git(tmp_path, "clone", "-q", "--shared", str(lender), str(repo))
    assert (repo / ".git" / "objects" / "info" / "alternates").exists()
    clone = _clone(tmp_path, repo)
    assert not (clone / ".git" / "objects" / "info" / "alternates").exists()
    shutil.rmtree(lender)
    git(clone, "cat-file", "-e", "HEAD^{tree}")
    git(clone, "fsck", "--no-progress", "--connectivity-only")


def test_a_filter_configured_after_the_guard_first_looked_is_turned_off_too(tmp_path):
    from refactory_dsh import target_guard

    repo = git_repo(tmp_path / "person")
    (repo / ".gitattributes").write_text("*.dat filter=fake\n")
    (repo / "data.dat").write_text("content\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "data")
    target_guard.state(repo)
    git(repo, "config", "filter.fake.process", 'touch "$(git rev-parse --git-dir)/started"; exit 1')
    os.utime(repo / "data.dat", (1, 1))
    target_guard.state(repo)
    assert not (repo / ".git" / "started").exists(), "the filter the guard had not seen yet ran"
