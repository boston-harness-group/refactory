"""A clone builder's attempt stays in its working tree (`attempt_guard`).

The guard (`attempt_guard_plugin.mjs`) driven as its host drives it, then through DSH's
real bash tool; the patch row `workers.write_patch` gives it; and the backstop at
collection (`attempt_guard.stash_refusal`), whose collect-side tests are in
`test_workspace.py`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import attempt_guard, workers
from tests_support import git, git_repo

ROOT = Path(__file__).resolve().parents[2]

#: Commands a builder ran or might run in its clone, and whether the guard refuses each.
REFUSED = [
    # The live run's revert-and-rerun proof, and every stash that saves.
    "git stash -u -q && uv run pytest tests/test_app.py -q; git stash pop",
    "git stash", "git stash push -m before", "git stash save before", "git stash --include-untracked",
    "git stash -a", "git stash -- app.py",
    # Another commit's tree.
    "git checkout main", "git checkout HEAD~1", "git checkout -", "git checkout -b probe main",
    "git checkout -f", "git switch main", "git switch -c probe main", "git switch --orphan x",
    "git reset --hard", "git reset --hard HEAD~1", "git reset -q --keep HEAD~1",
    # More than named files.
    "git checkout .", "git checkout -- .", "git checkout HEAD~1 -- .", "git checkout src",
    "git restore .", "git restore -SW .", "git restore --source=HEAD~1 .", "git restore ':/'",
    "git clean -fd", "git clean -fdx",
    # However it is spelled.
    "bash -c 'git stash -u'", "sh -ec \"cd . && git stash\"", "eval 'git stash'",
    "env -i FOO=1 git stash", "FOO=1 command git stash", "timeout 60 git stash",
    "/usr/bin/git -C . --no-pager stash", "if true; then git stash; fi", "(cd src && git stash)",
    "x=$(git stash)", "echo `git stash`", "git stash 2>/dev/null",
    "cat <<EOF > notes.md\nsome text\nEOF\ngit stash",
]
ALLOWED = [
    "git diff", "git diff HEAD --stat", "git status", "git log --oneline -5", "git show HEAD",
    "git stash list", "git stash show -p", "git stash pop", "git stash apply", "git stash drop",
    "git -c core.pager=cat stash list", "git status && git stash list | head",
    # A named file, or the index alone.
    "git checkout app.py", "git checkout -- app.py", "git checkout HEAD app.py",
    "git checkout HEAD~1 -- app.py", "git checkout -- deleted.py", "git checkout --theirs .",
    "git restore app.py", "git restore -s HEAD~1 app.py", "git restore --staged .",
    "git reset HEAD app.py", "git reset --soft HEAD~1", "git checkout -b probe", "git switch -c probe",
    "git clean -n", "git clean -fdX", "git clean -f scratch.txt", "git commit -qam wip", "git add -A",
    # Text, not a command.
    "echo \"git stash\"", "echo 'git stash' > notes.md", "cat <<EOF > s.sh\ngit stash\nEOF\necho ok",
    "# git stash\nls", "gitk stash",
]


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    return node


def _guard(clone: Path, calls: list[dict]) -> list[str | None]:
    """What the guard says to each call (``name``, ``arguments``), applied as its host
    applies it, in a session working in ``clone``."""
    driver = clone.parent / "drive.mjs"
    driver.write_text(
        f"import {{ apply }} from {json.dumps(attempt_guard.PLUGIN.as_uri())}\n"
        "let guard\n"
        "apply({ tools: { guard: fn => { guard = fn } } }, JSON.parse(process.argv[2]))\n"
        "const session = { header: { cwd: process.argv[3] } }\n"
        "const said = JSON.parse(process.argv[4]).map(call => guard({ ...call, agent: { session } }) ?? null)\n"
        "process.stdout.write(JSON.stringify(said))\n")
    config = attempt_guard.plugin_row(clone)["insert"][0]["config"]
    result = subprocess.run([_node(), str(driver), json.dumps(config), str(clone), json.dumps(calls)],
                            capture_output=True, text=True, timeout=60, check=True)
    return json.loads(result.stdout)


def _clone(tmp_path: Path) -> Path:
    clone = tmp_path / "workspaces" / "emit" / "repo"
    (clone / "src").mkdir(parents=True)
    (clone / "app.py").write_text("print('app')\n")
    (clone / "src" / "mod.py").write_text("x = 1\n")
    return clone


def test_the_guard_refuses_what_sets_the_attempt_aside_and_lets_reads_run(tmp_path):
    clone = _clone(tmp_path)
    said = _guard(clone, [{"name": "bash", "arguments": {"command": command}} for command in REFUSED + ALLOWED])
    refused = dict(zip(REFUSED + ALLOWED, said))
    assert [command for command in REFUSED if refused[command] is None] == []
    assert [command for command in ALLOWED if refused[command] is not None] == []
    # One sentence: what was refused, why, and what to run instead.
    reason = refused[REFUSED[0]]
    assert reason.startswith("refactory: `git stash -u` is refused in your workspace")
    assert "the run's check compares with the base itself" in reason
    assert "run only the tests of the code you touched" in reason
    assert "`git checkout -- <file>`" in reason


def test_the_guard_reads_paths_from_where_the_command_runs_and_judges_only_the_shell(tmp_path):
    """`app.py` names a file from the clone (a restore) and nothing from its `src` folder,
    where the word is read as a ref; a call that is not the shell is never judged."""
    clone = _clone(tmp_path)
    said = _guard(clone, [
        {"name": "bash", "arguments": {"command": "git checkout app.py"}},
        {"name": "bash", "arguments": {"command": "git checkout app.py", "workdir": "src"}},
        {"name": "bash", "arguments": {"command": "git checkout mod.py", "workdir": "src"}},
        {"name": "read", "arguments": {"file_path": "git stash"}},
        {"name": "bash", "arguments": {}},
    ])
    assert said[0] is None and said[1] is not None and said[2] is None
    assert said[3:] == [None, None]


def test_the_patch_inserts_the_guard_for_a_clone_on_the_dsh_backend_only(tmp_path):
    def rows(route, **kwargs):
        patch = tmp_path / "patch.yml"
        workers.write_patch(patch, tmp_path, {**route, "model": "y"}, **kwargs)
        return [entry for row in json.loads(patch.read_text()) for entry in row.get("insert", [])
                if entry["id"] == attempt_guard.PLUGIN_ID]

    clone = tmp_path / "repo"
    dsh = {"worker_backend": "dsh", "provider": "x"}
    assert rows(dsh, attempt_guard=clone) == [
        {"id": "refactory-attempt-guard", "name": str(attempt_guard.PLUGIN),
         "config": {"workspace": str(clone)}}]
    assert attempt_guard.PLUGIN.is_file()
    assert rows(dsh) == [], "no clone, no guard"
    # An external worker runs its own tools, which no DSH plugin reaches.
    for backend, package in workers.PACKAGES.items():
        (tmp_path / "node_modules" / package).mkdir(parents=True)
        (tmp_path / "node_modules" / package / "package.json").write_text("{}")
        assert rows({"worker_backend": backend}, attempt_guard=clone) == [], backend


def test_dsh_refuses_a_stash_through_its_real_bash_tool_and_the_attempt_stays(tmp_path):
    """Through a real AgentLoop and DSH's real bash tool, with the overlay `write_patch`
    writes for a clone: the stash never runs, the agent reads why, and the working tree
    still holds the change; a read runs as before."""
    if not (ROOT / "node_modules" / ".pnpm").is_dir():
        pytest.skip("DSH is not installed here")
    _node()
    clone = git_repo(tmp_path / "repo")
    (clone / "app.py").write_text("print('changed')\n")
    patch = tmp_path / "patch.yml"
    workers.write_patch(patch, ROOT, {"worker_backend": "dsh", "permission_mode": "skip",
                                      "provider": "x", "model": "y"},
                        workspace_root=clone, tool_home=tmp_path / ".refactory", quiet_command_s=30,
                        attempt_guard=clone)
    commands = ["git stash -u -q && echo stashed", "git stash list; git status --short"]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"patch": str(patch), "cwd": str(clone), "commands": commands}))
    result = subprocess.run(["node", str(Path(__file__).with_name("quiet_commands_test.mjs")),
                             str(ROOT), str(request)], capture_output=True, text=True, timeout=120,
                            env={"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    stash, status = json.loads(result.stdout.splitlines()[-1])["results"]
    assert "`git stash -u` is refused in your workspace" in stash["text"]
    assert "stashed" not in stash["text"]
    assert status["text"].strip().startswith("M app.py"), status
    assert git(clone, "stash", "list") == ""
    assert (clone / "app.py").read_text() == "print('changed')\n"


def test_a_clone_with_stash_entries_says_so_and_names_them(tmp_path):
    repo = git_repo(tmp_path / "repo")
    assert attempt_guard.stash_refusal(repo) == ""
    for n in range(5):
        (repo / "app.py").write_text(f"print({n})\n")
        git(repo, "stash", "push", "-q", "-m", f"try {n}")
    reason = attempt_guard.stash_refusal(repo)
    assert reason.startswith("your workspace holds 5 stash entries (stash@{0}: On main: try 4; ")
    assert "try 2; and 2 more)" in reason and "try 1" not in reason
    assert "`git stash pop`" in reason and "nothing of it was applied" in reason
    with pytest.raises(ValueError, match="git stash list failed"):
        attempt_guard.stash_refusal(tmp_path / "not-a-repo")
