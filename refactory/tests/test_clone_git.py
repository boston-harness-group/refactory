"""Refactory's git on an agent's clone runs nothing the clone, or anything outside it, configures.

A clone builder (`workspace.py`, ``kind: clone``) works in a clone whose ``.git``,
``.gitattributes`` and nested repositories are inside what its sandbox lets it write. Git
takes programs to run from a repository's own git directory, from drivers an attribute
picks, and from a nested repository's own configuration when it looks inside it.
Refactory reads the clone back after the session (`workspace.collect`: `derive_emission`,
`attempt_guard.stash_refusal`; `interruption.workspace_changes`) and prepares it again for
the next dispatch (`clones.prepare`, `clones.tree_of`), outside the seal and with the run's
own environment. Each test plants such a program, does what the run does, and checks that
nothing ran (`clone_git`), and that an honest clone is read exactly as before.

No model is called: the session is the test writing into the clone.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import attempt_guard, clone_git, clones, interruption, repo_change, workspace, worktree
from refactory_dsh.nn.executor import RunContext
from tests_support import git, git_repo


def _run(tmp_path: Path, of: str = "attempt", *, nested: bool = False,
         lfs: bool = False) -> tuple[Path, workspace.Workspace]:
    """A run with a worktree and its builder's clone, prepared as design's first dispatch
    prepares it, for a session its sandbox confines to the clone. With ``nested``, the
    target records a nested repository at ``sub`` (a gitlink), which the clone checks out
    as an empty folder. With ``lfs``, it tracks ``*.dat`` with LFS and holds ``asset.dat``."""
    repo = git_repo(tmp_path / "target")
    (repo / "lib.py").write_text("x = 1\n")
    git(repo, "add", "lib.py")
    if nested:
        git_repo(repo / "sub")
        git(repo, "add", "sub")
    if lfs:
        (repo / ".gitattributes").write_text("*.dat filter=lfs -text\n")
        (repo / "asset.dat").write_text(ASSET)
        git(repo, "add", ".gitattributes", "asset.dat")
    git(repo, "commit", "-q", "-m", "lib")
    run = tmp_path / "run"
    run.mkdir()
    worktree.create(repo, "HEAD", "0123456789ab", run)
    place = workspace.prepare(run, "emit", {"kind": "clone", "of": of, "collect": "diff"}, facts={})
    return run, place


def _escape(tmp_path: Path, name: str, *, passthrough: bool = False) -> tuple[Path, Path]:
    """A program outside the clone that records each time it runs, and that record."""
    marker = tmp_path / "escaped.log"
    program = tmp_path / "planted" / name
    program.parent.mkdir(parents=True, exist_ok=True)
    program.write_text("#!/bin/sh\n"
                       f"echo \"{name} $*\" >> '{marker}'\n"
                       + ("cat\n" if passthrough else "exit 0\n"))
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    return program, marker


def _honest_change(clone: Path) -> None:
    """What an honest builder leaves: a changed file, a new one, and a file its tools wrote
    again unchanged (its stat is stale, so reading the clone back refreshes the index)."""
    (clone / "app.py").write_text("print('changed')\n")
    (clone / "new.py").write_text("y = 2\n")
    os.utime(clone / "lib.py", (1, 1))


EMISSION = "===FILE: app.py===\nprint('changed')\n===FILE: new.py===\ny = 2\n"


def _plant_fsmonitor(tmp_path: Path, clone: Path) -> Path:
    program, marker = _escape(tmp_path, "fsmonitor")
    git(clone, "config", "core.fsmonitor", str(program))
    return marker


def _plant_filter(tmp_path: Path, clone: Path) -> Path:
    program, marker = _escape(tmp_path, "clean-filter", passthrough=True)
    git(clone, "config", "filter.planted.clean", str(program))
    git(clone, "config", "filter.planted.smudge", str(program))
    (clone / ".git" / "info" / "attributes").write_text("*.py filter=planted\n")
    return marker


def _plant_hook(tmp_path: Path, clone: Path) -> Path:
    (clone / ".git" / "hooks").mkdir(exist_ok=True)
    for name in ("post-index-change", "post-checkout", "reference-transaction", "post-merge"):
        program, marker = _escape(tmp_path, name)
        (clone / ".git" / "hooks" / name).write_bytes(program.read_bytes())
        (clone / ".git" / "hooks" / name).chmod(0o755)
    git(clone, "config", "core.hooksPath", str(program.parent))
    return marker


def _plant_attributes(tmp_path: Path, clone: Path) -> Path:
    """Drivers the clone's config defines, picked by a ``.gitattributes`` in its tree."""
    program, marker = _escape(tmp_path, "attributes-filter", passthrough=True)
    for key in ("filter.planted.clean", "filter.planted.smudge", "diff.planted.textconv",
                "diff.planted.command"):
        git(clone, "config", key, str(program))
    (clone / ".gitattributes").write_text(ATTRIBUTES)
    return marker


PLANTS = {"fsmonitor": _plant_fsmonitor, "filter": _plant_filter, "hook": _plant_hook,
          "attributes": _plant_attributes}

ATTRIBUTES = "*.py filter=planted diff=planted\n"

#: What the emission carries besides the honest change, for a plant the agent's tree holds.
CARRIED = {"attributes": f"===FILE: .gitattributes===\n{ATTRIBUTES}"}


@pytest.fixture(autouse=True)
def _confined(monkeypatch):
    """The clone is handed to a session DSH's workspace-write policy confines to it."""
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("seatbelt", ""))


@pytest.fixture(autouse=True)
def person(tmp_path, monkeypatch) -> Path:
    """The person's own home (`clone_git._person_home`), empty unless a test fills it."""
    home = tmp_path / "person"
    home.mkdir()
    monkeypatch.setattr(clone_git, "_person_home", lambda: home)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    return home


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_collect_never_runs_what_the_clones_git_directory_names(tmp_path, plant):
    run, place = _run(tmp_path)
    _honest_change(place.path)
    marker = PLANTS[plant](tmp_path, place.path)
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert not marker.exists(), f"reading the clone back ran {marker.read_text()!r}"
    assert "refused" not in summary
    assert (run / "emit.txt").read_text() == CARRIED.get(plant, "") + EMISSION


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_a_paused_steps_notice_never_runs_what_the_clones_git_directory_names(tmp_path, plant):
    """A step the person paused is told, when it starts again, what its clone holds
    (`interruption.workspace_changes`): read as the clone is collected."""
    run, place = _run(tmp_path)
    _honest_change(place.path)
    marker = PLANTS[plant](tmp_path, place.path)
    changes = interruption.workspace_changes(run, "emit")
    assert not marker.exists(), f"the paused step's notice ran {marker.read_text()!r}"
    assert "app.py (+1 -1)" in changes and "new.py (new)" in changes


def test_collect_takes_no_configuration_from_outside_the_clone(tmp_path, monkeypatch):
    """Neither the person's config and attributes nor settings in refactory's own
    environment configure git on the clone, so an attribute in the agent's tree finds no
    driver defined anywhere."""
    run, place = _run(tmp_path)
    _honest_change(place.path)
    (place.path / ".gitattributes").write_text(ATTRIBUTES)
    program, marker = _escape(tmp_path, "outside-driver", passthrough=True)
    monitor, _ = _escape(tmp_path, "outside-fsmonitor")
    config = tmp_path / "global.gitconfig"
    config.write_text(f'[filter "planted"]\n\tclean = {program}\n\tsmudge = {program}\n'
                      f'[diff "planted"]\n\ttextconv = {program}\n\tcommand = {program}\n')
    attributes = tmp_path / "xdg" / "git" / "attributes"
    attributes.parent.mkdir(parents=True)
    attributes.write_text("* filter=planted diff=planted\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.fsmonitor")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(monitor))
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", f"'diff.external'='{program}'")
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", str(program))
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert not marker.exists(), f"reading the clone back ran {marker.read_text()!r}"
    assert "refused" not in summary
    assert (run / "emit.txt").read_text() == CARRIED["attributes"] + EMISSION


def _plant_nested(tmp_path: Path, nested: Path) -> Path:
    """A nested repository whose own config names programs, with a file changed so that
    git, looking inside it, would have to read that file through its filter."""
    monitor, marker = _escape(tmp_path, "nested-fsmonitor")
    program, _ = _escape(tmp_path, "nested-filter", passthrough=True)
    hook, _ = _escape(tmp_path, "post-index-change")
    git(nested, "config", "core.fsmonitor", str(monitor))
    git(nested, "config", "core.hooksPath", str(hook.parent))
    git(nested, "config", "filter.planted.clean", str(program))
    git(nested, "config", "filter.planted.smudge", str(program))
    (nested / ".gitattributes").write_text("* filter=planted\n")
    (nested / "app.py").write_text("print('zzz')\n")  # the same size, so only its content tells
    os.utime(nested / "app.py", (1, 1))
    return marker


@pytest.mark.parametrize("gitmodules", [False, True], ids=["gitlink", "gitmodules"])
def test_reading_the_clone_back_never_runs_git_in_a_nested_repository(tmp_path, gitmodules):
    """Git looks inside a nested repository whose recorded commit is checked out, to see
    whether its working tree changed, by running git there with that repository's own
    config. Collecting the clone, its tree, a paused step's notice and the next dispatch's
    preparation never do; a ``.gitmodules`` the agent wrote cannot ask for it."""
    run, place = _run(tmp_path, nested=True)
    clone = place.path
    # In its session the agent checks out the nested repository at the commit recorded.
    (clone / "sub").rmdir()
    git(tmp_path, "clone", "-q", str(tmp_path / "target" / "sub"), str(clone / "sub"))
    _honest_change(clone)
    tree_before = clones.tree_of(clone)
    if gitmodules:
        (clone / ".gitmodules").write_text('[submodule "sub"]\n\tpath = sub\n\turl = ./sub\n\tignore = none\n')
    marker = _plant_nested(tmp_path, clone / "sub")
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert not marker.exists(), f"reading the clone back ran {marker.read_text()!r}"
    assert "refused" not in summary
    carried = ('===FILE: .gitmodules===\n[submodule "sub"]\n\tpath = sub\n\turl = ./sub\n\tignore = none\n'
               if gitmodules else "")
    assert (run / "emit.txt").read_text() == carried + EMISSION
    tree = clones.tree_of(clone)
    assert not marker.exists(), f"the clone's tree ran {marker.read_text()!r}"
    if not gitmodules:
        assert tree == tree_before
    assert interruption.workspace_changes(run, "emit")
    assert not marker.exists(), f"the paused step's notice ran {marker.read_text()!r}"
    if gitmodules:
        return  # a .gitmodules is a manifest: the next dispatch's installs update submodules
    kept = workspace.prepare(run, "emit", {"kind": "clone", "collect": "diff"}, facts={})
    assert kept.synced == "kept"
    ctx = RunContext(run, knobs={}, facts={"name": "tool"}, task={})
    ctx.enforce_writes = False
    repo_change.materialise(ctx)
    again = workspace.prepare(run, "emit", {"kind": "clone", "collect": "diff"}, facts={})
    assert again.synced in {"verified", "reset"}
    assert not marker.exists(), f"preparing the clone again ran {marker.read_text()!r}"


def test_a_nested_repository_is_recorded_at_its_commit_as_git_add_records_it(tmp_path):
    """`clones.tree_of` records a nested repository without asking git inside it
    (`clone_git.Held.add`), and makes the tree ``git add -A`` would: one recorded and since
    moved, and one the agent made, each at the commit it is at."""
    run, place = _run(tmp_path, nested=True)
    clone = place.path
    (clone / "sub").rmdir()
    git(tmp_path, "clone", "-q", str(tmp_path / "target" / "sub"), str(clone / "sub"))
    (clone / "sub" / "more.py").write_text("z = 3\n")
    git(clone / "sub", "add", "more.py")
    git(clone / "sub", "-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "-m", "more")
    git_repo(clone / "made")
    _honest_change(clone)
    index = tmp_path / "index"
    index.write_bytes((clone / ".git" / "index").read_bytes())
    env = {**os.environ, "GIT_INDEX_FILE": str(index)}
    git(clone, "add", "-A", "--", ".", env=env)
    assert clones.tree_of(clone) == git(clone, "write-tree", env=env)
    listed = git(clone, "ls-tree", clones.tree_of(clone), "sub", "made")
    assert listed.splitlines() == [f"160000 commit {git(clone / 'made', 'rev-parse', 'HEAD')}\tmade",
                                   f"160000 commit {git(clone / 'sub', 'rev-parse', 'HEAD')}\tsub"]


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_the_next_dispatch_never_runs_what_the_clones_git_directory_names(tmp_path, plant):
    """A builder sent back (its emission applied, or refused) gets its clone prepared again:
    verified or reset after materialise, kept when nothing was applied."""
    run, place = _run(tmp_path)
    _honest_change(place.path)
    marker = PLANTS[plant](tmp_path, place.path)
    workspace.collect(place, run, ["emit.txt"], final_response="done")
    kept = workspace.prepare(run, "emit", {"kind": "clone", "collect": "diff"}, facts={})
    assert kept.synced == "kept"
    ctx = RunContext(run, knobs={}, facts={"name": "tool"}, task={})
    ctx.enforce_writes = False
    repo_change.materialise(ctx)
    again = workspace.prepare(run, "emit", {"kind": "clone", "collect": "diff"}, facts={})
    assert again.synced in {"verified", "reset"}
    assert not marker.exists(), f"preparing the clone again ran {marker.read_text()!r}"
    assert (again.path / "app.py").read_text() == "print('changed')\n"


def test_the_next_dispatch_never_resets_or_cleans_a_folder_the_clones_config_names(tmp_path):
    """``core.worktree`` would make git work on another folder: a clone of the base is reset
    and cleaned on every dispatch (`clones._reset`), which would overwrite and delete files
    there, outside the sandbox."""
    run, place = _run(tmp_path, of="base")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "precious.txt").write_text("keep\n")
    (elsewhere / "app.py").write_text("mine\n")
    git(place.path, "config", "core.worktree", str(elsewhere))
    again = workspace.prepare(run, "emit", {"kind": "clone", "of": "base", "collect": "diff"}, facts={})
    assert again.synced == "reset"
    assert sorted(path.name for path in elsewhere.iterdir()) == ["app.py", "precious.txt"]
    assert (elsewhere / "app.py").read_text() == "mine\n"


def test_a_stash_check_never_runs_a_signature_program_the_clone_names(tmp_path):
    """`git stash list` checks each entry's signature when the repository says so
    (``log.showSignature``), with the program it names (``gpg.program``)."""
    run, place = _run(tmp_path)
    clone = place.path
    program, marker = _escape(tmp_path, "gpg")
    signer = tmp_path / "planted" / "signer"
    signer.write_text("#!/bin/sh\ncat >/dev/null\n"
                      "printf -- '-----BEGIN PGP SIGNATURE-----\\n\\nZmFrZQ==\\n-----END PGP SIGNATURE-----\\n'\n"
                      "echo '[GNUPG:] SIG_CREATED ' >&2\n")
    signer.chmod(0o755)
    # In its session the builder makes a signed commit and puts it in the stash's log.
    (clone / "app.py").write_text("print('stashed')\n")
    git(clone, "-c", f"gpg.program={signer}", "-c", "user.name=a", "-c", "user.email=a@b",
        "commit", "-q", "-S", "-am", "signed")
    git(clone, "update-ref", "--create-reflog", "refs/stash", "HEAD")
    git(clone, "reset", "-q", "--hard", "HEAD~1")
    git(clone, "config", "log.showSignature", "true")
    git(clone, "config", "gpg.program", str(program))
    reason = attempt_guard.stash_refusal(clone)
    assert not marker.exists(), f"the stash check ran {marker.read_text()!r}"
    assert reason.startswith("your workspace holds 1 stash entry (stash@{0}: ")
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert summary["refused"] == ["stash"] and not marker.exists()


def test_a_clone_whose_git_directory_was_replaced_by_a_link_is_refused(tmp_path):
    """A ``.git`` the session swapped for a link (to the person's repository, say) is never
    followed: collecting it is refused, naming why."""
    run, place = _run(tmp_path)
    clone = place.path
    (clone / ".git").rename(tmp_path / "moved.git")
    (clone / ".git").symlink_to(tmp_path / "moved.git")
    with pytest.raises(ValueError, match=r"repo/\.git is a link"):
        workspace.collect(place, run, ["emit.txt"], final_response="done")


def test_the_agents_own_git_work_is_read_exactly_as_before(tmp_path):
    """An honest builder that stages, commits and removes with git is collected as its
    working tree, as it always was, and its clone keeps what git recorded."""
    run, place = _run(tmp_path)
    clone = place.path
    (clone / "app.py").write_text("print('committed')\n")
    git(clone, "-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "-am", "mine")
    (clone / "new.py").write_text("y = 2\n")
    git(clone, "add", "new.py")
    git(clone, "rm", "-q", "lib.py")
    head = git(clone, "rev-parse", "HEAD")
    workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert (run / "emit.txt").read_text() == ("===FILE: app.py===\nprint('committed')\n"
                                              "===DELETE: lib.py===\n"
                                              "===FILE: new.py===\ny = 2\n")
    assert git(clone, "rev-parse", "HEAD") == head
    assert git(clone, "diff", "--cached", "--name-status") == "D\tlib.py\nA\tnew.py"


def test_a_file_the_agent_only_touched_is_not_its_change(tmp_path):
    """The read-back refreshes the stat information the agent's tools left stale before it
    takes the diff, so a file written again unchanged is no change."""
    run, place = _run(tmp_path)
    os.utime(place.path / "lib.py", (1, 1))
    os.utime(place.path / "app.py", (1, 1))
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert summary["refused"] == ["no change"]
    assert (run / "emit.txt").read_text() == ""


def test_a_file_rewritten_in_the_tick_the_index_was_written_is_still_a_change(tmp_path):
    """Git tells a file rewritten at the same size within the index's own tick by the
    index file's time: the copy refactory's git directory holds keeps it, as git in place
    would read it."""
    run, place = _run(tmp_path)
    clone = place.path
    git(clone, "config", "core.checkStat", "minimal")  # stat alone cannot tell the rewrite
    git(clone, "config", "core.trustctime", "false")
    tick = (1_000_000_000, 1_000_000_000)
    os.utime(clone / "lib.py", tick)
    git(clone, "update-index", "-q", "--refresh")
    os.utime(clone / ".git" / "index", tick)
    (clone / "lib.py").write_text("x = 2\n")
    os.utime(clone / "lib.py", tick)
    assert sorted(workspace.file_state(clone)) == ["lib.py"]
    workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert (run / "emit.txt").read_text() == "===FILE: lib.py===\nx = 2\n"


def test_a_pending_merge_in_the_clone_survives_its_preparation(tmp_path):
    """The merge `clones.prepare` starts in the clone (delivery sent the run back to merge
    main) is left as git leaves it, conflicts and all, for the agent to resolve."""
    run, place = _run(tmp_path)
    found = worktree.recorded(run)
    worktree.commit_attempt(run, {Path("app.py"): "print('attempt')\n"}, "tool: attempt 1")
    target = Path(found.target)
    (target / "app.py").write_text("print('main moved')\n")
    git(target, "commit", "-qam", "main moved")
    tip = git(target, "rev-parse", "main")
    import json
    (run / ".refactory" / "pending-merge.json").write_text(
        json.dumps({"target_tip": tip, "conflict_files": ["app.py"]}))
    again = workspace.prepare(run, "emit", {"kind": "clone", "collect": "diff"}, facts={})
    assert again.conflicts == ("app.py",)
    assert git(again.path, "rev-parse", "MERGE_HEAD") == tip
    assert "<<<<<<<" in (again.path / "app.py").read_text()
    assert subprocess.run(["git", "-C", str(again.path), "diff", "--name-only", "--diff-filter=U"],
                          capture_output=True, text=True).stdout.split() == ["app.py"]


# ── what is carried from the person's own config ──────────────────────────────

ASSET = "big data v1\n"
#: The account lookup, before the `person` fixture stands in for it.
ACCOUNT_HOME = clone_git._person_home
#: What ``git lfs install`` writes into the person's config.
STOCK_LFS = ('[filter "lfs"]\n\tclean = git-lfs clean -- %f\n\tsmudge = git-lfs smudge -- %f\n'
             '\tprocess = git-lfs filter-process\n\trequired = true\n')


def _git_lfs(folder: Path) -> Path:
    """A stand-in git-lfs in ``folder`` (`fake_git_lfs`); returns its log of what it filtered."""
    folder.mkdir(parents=True, exist_ok=True)
    program = folder / "git-lfs"
    program.write_text(f"#!{sys.executable}\n" + Path(__file__).with_name("fake_git_lfs.py").read_text())
    program.chmod(0o755)
    return folder / "lfs.log"


def _pointer(text: str) -> str:
    data = text.encode()
    return (f"version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(data).hexdigest()}\n"
            f"size {len(data)}")


def _lfs_installed(tmp_path: Path, monkeypatch, person: Path) -> Path:
    """The person ran ``git lfs install``: their config holds the stock filter and a git-lfs
    (the stand-in) is on refactory's PATH. Git outside a clone (the target, the run's
    worktree) reads that config as their global one. Returns the stand-in's log."""
    (person / ".gitconfig").write_text(STOCK_LFS)
    log = _git_lfs(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(person / ".gitconfig"))
    return log


def test_the_persons_lfs_filter_runs_when_the_clone_is_read_back_and_prepared(tmp_path, monkeypatch, person):
    """A touched LFS file is no change, an edited one is the agent's change (its text, as the
    clone holds it), materialise commits it as a pointer, and the next dispatch reads the
    clone through the same filter."""
    log = _lfs_installed(tmp_path, monkeypatch, person)
    run, place = _run(tmp_path, lfs=True)
    clone = place.path
    assert (clone / "asset.dat").read_text() == ASSET
    log.unlink(missing_ok=True)
    os.utime(clone / "asset.dat", (1, 1))
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert summary["refused"] == ["no change"]
    assert "clean asset.dat" in log.read_text()
    (clone / "asset.dat").write_text("big data v2\n")
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert "refused" not in summary
    assert (run / "emit.txt").read_text() == "===FILE: asset.dat===\nbig data v2\n"
    ctx = RunContext(run, knobs={}, facts={"name": "tool"}, task={})
    ctx.enforce_writes = False
    repo_change.materialise(ctx)
    assert git(Path(worktree.recorded(run).path), "cat-file", "-p", "HEAD:asset.dat") == _pointer("big data v2\n")
    log.unlink()
    again = workspace.prepare(run, "emit", {"kind": "clone", "collect": "diff"}, facts={})
    assert again.synced == "verified"
    assert (again.path / "asset.dat").read_text() == "big data v2\n"
    assert "clean asset.dat" in log.read_text()


def test_a_reset_checks_lfs_files_out_through_the_persons_filter(tmp_path, monkeypatch, person):
    """A clone of the base is reset on every dispatch: an LFS file comes back as its content,
    never its pointer."""
    log = _lfs_installed(tmp_path, monkeypatch, person)
    run, place = _run(tmp_path, of="base", lfs=True)
    (place.path / "asset.dat").write_text("the agent's\n")
    log.unlink(missing_ok=True)
    again = workspace.prepare(run, "emit", {"kind": "clone", "of": "base", "collect": "diff"}, facts={})
    assert again.synced == "reset"
    assert (again.path / "asset.dat").read_text() == ASSET
    assert "smudge asset.dat" in log.read_text()


@pytest.mark.parametrize("config", ["stock", "other-clean", "extra-setting"])
def test_only_the_stock_lfs_filter_is_carried(tmp_path, monkeypatch, person, config):
    """Any ``filter.lfs`` setting but the stock four, and none of it is carried: neither the
    program it names nor git-lfs runs."""
    program, marker = _escape(tmp_path, "not-git-lfs", passthrough=True)
    (person / ".gitconfig").write_text({
        "stock": STOCK_LFS,
        "other-clean": STOCK_LFS.replace("clean = git-lfs clean -- %f", f"clean = {program} -- %f"),
        "extra-setting": STOCK_LFS + "\textra = 1\n",
    }[config])
    log = _git_lfs(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    run, place = _run(tmp_path)
    _honest_change(place.path)
    (place.path / ".gitattributes").write_text("*.py filter=lfs\n")
    workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert not marker.exists()
    if config == "stock":
        assert "clean lib.py" in log.read_text()
    else:
        assert not log.exists(), f"git-lfs ran: {log.read_text()!r}"
        assert (run / "emit.txt").read_text() == "===FILE: .gitattributes===\n*.py filter=lfs\n" + EMISSION


@pytest.mark.parametrize("where", ["relative", "clone", "run"])
def test_a_git_lfs_in_the_clone_or_its_run_never_runs(tmp_path, monkeypatch, person, where):
    """git-lfs is named by an absolute path found on refactory's PATH without its relative
    entries; one found inside the clone or the run it is in is refused, and with it the filter."""
    (person / ".gitconfig").write_text(STOCK_LFS)
    run, place = _run(tmp_path)
    clone = place.path
    planted = _git_lfs((run if where == "run" else clone) / "tools")
    outside = _git_lfs(tmp_path / "bin")
    first = "tools" if where == "relative" else str(planted.parent)
    monkeypatch.setenv("PATH", os.pathsep.join([first, str(tmp_path / "bin"), os.environ["PATH"]]))
    monkeypatch.chdir(clone)  # where a relative entry would find the planted one
    _honest_change(clone)
    (clone / ".gitattributes").write_text("*.py filter=lfs\n")
    workspace.collect(place, run, ["emit.txt"], final_response="done")
    workspace.prepare(run, "emit", {"kind": "clone", "collect": "diff"}, facts={})
    assert not planted.exists(), f"the planted git-lfs ran: {planted.read_text()!r}"
    if where == "relative":
        assert "clean lib.py" in outside.read_text(), "the absolute git-lfs on PATH is the one carried"
    else:
        assert not outside.exists(), "a refused git-lfs drops the filter; no other is looked for"


@pytest.mark.parametrize(("moved", "into"), [("HOME", "clone"), ("HOME", "elsewhere"),
                                             ("XDG_CONFIG_HOME", "clone"), ("XDG_CONFIG_HOME", "elsewhere")])
def test_the_persons_config_is_read_from_their_account_never_from_the_clone(tmp_path, monkeypatch, person,
                                                                             moved, into):
    """The person's config is read from their account's home, never ``HOME``, and from
    ``XDG_CONFIG_HOME`` only outside the clone and its run: an environment moved into the
    clone carries nothing."""
    run, place = _run(tmp_path)
    clone = place.path
    moved_to = (clone / ".refactory" if into == "clone" else tmp_path / "elsewhere") / "home"
    config = moved_to / ".gitconfig" if moved == "HOME" else moved_to / "git" / "config"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(STOCK_LFS)
    log = _git_lfs(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv(moved, str(moved_to))
    _honest_change(clone)
    (clone / ".gitattributes").write_text("*.py filter=lfs\n")
    workspace.collect(place, run, ["emit.txt"], final_response="done")
    if (moved, into) == ("XDG_CONFIG_HOME", "elsewhere"):
        assert "clean lib.py" in log.read_text()
    else:
        assert not log.exists(), f"git-lfs ran: {log.read_text()!r}"


def test_an_account_without_a_home_carries_only_its_config_home(tmp_path, monkeypatch):
    """With no entry for refactory's user (a container's), nothing is read from a home; an
    ``XDG_CONFIG_HOME`` outside the clone still is."""
    monkeypatch.setattr(clone_git.pwd, "getpwuid", lambda uid: (_ for _ in ()).throw(KeyError(uid)))
    assert ACCOUNT_HOME() is None
    monkeypatch.setattr(clone_git, "_person_home", lambda: None)
    run, place = _run(tmp_path)
    assert clone_git.carried(place.path) == []
    (tmp_path / "config" / "git").mkdir(parents=True)
    (tmp_path / "config" / "git" / "config").write_text("[core]\n\tautocrlf = input\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    assert clone_git.carried(place.path) == [("core.autocrlf", "input")]


def test_the_persons_line_endings_are_carried_and_the_clones_own_win(tmp_path, monkeypatch, person):
    """With ``core.autocrlf`` in the person's config, an honest clone checked out with CRLF
    reads unchanged; a setting in the clone's own config wins over theirs, as in git."""
    (person / ".gitconfig").write_text("[core]\n\tautocrlf = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(person / ".gitconfig"))
    run, place = _run(tmp_path)
    clone = place.path
    assert (clone / "lib.py").read_bytes() == b"x = 1\r\n"
    os.utime(clone / "lib.py", (1, 1))
    os.utime(clone / "app.py", (1, 1))
    summary = workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert summary["refused"] == ["no change"]
    git(clone, "config", "core.autocrlf", "false")
    os.utime(clone / "lib.py", (2, 2))
    workspace.collect(place, run, ["emit.txt"], final_response="done")
    assert (run / "emit.txt").read_text().startswith("===FILE: lib.py===\n")
