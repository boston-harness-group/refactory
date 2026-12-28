"""The QA director's live runs (X29, C62): QA chooses the inputs, the check runs them.

An agent's shell has no model and no DSH profile, so `refactory run` and `sandbox.smoke`
refuse there with one plain line (`workspace.in_tool_shell`). QA writes its cases in the
run directory (`qa_cases.FOLDER`); the package check beside the reviews runs them through
`create_ops.run_adversarial`, the call the success author's cases take, behind the shield,
and writes `qa_cases.RECEIPT` for QA to read and judge.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import (create_ops, dsh_profile, nn, package_check, qa_cases, run_confine,
                           sandbox, workspace)
from refactory_dsh.create import CreateMode
from refactory_dsh.design import DesignMode
from refactory_dsh.edit import EditMode
from test_empty_input_check import REFUSES, plate_files
from test_package_check import NAME, _run, plates, project  # noqa: F401 - fixtures

REFACTORY = Path(__file__).resolve().parents[1]


def _tool_home(base: Path, *, package_run: bool = True) -> Path:
    """An agent's shell home in ``base/workspace``: a package run's own folder (its
    ``facts.json`` says ``acceptance`` ``package``, where QA's shell is), or a builder's
    workspace clone (no facts)."""
    home = base / "workspace" / workspace.OWN / "dsh-home"
    home.mkdir(parents=True)
    if package_run:
        (base / "workspace" / "facts.json").write_text(json.dumps({"acceptance": "package"}))
    return home


# ── an agent's shell ──────────────────────────────────────────────────────────

def test_a_workspace_home_is_a_tool_shell_and_no_other_home_is(tmp_path):
    tool = _tool_home(tmp_path)
    assert tool == workspace.tool_dsh_home(tmp_path / "workspace")
    assert workspace.in_tool_shell({"DSH_HOME": str(tool)})
    assert not workspace.in_tool_shell({"DSH_HOME": str(tmp_path / ".dsh")})
    assert not workspace.in_tool_shell({})
    confined = tmp_path / "run" / run_confine.AGENT / "dsh-home"
    confined.mkdir(parents=True)
    assert not workspace.in_tool_shell({"DSH_HOME": str(confined)})
    # A nested command told only the model home is in the shell too.
    assert workspace.in_tool_shell({"DSH_HOME": str(tmp_path / ".dsh"),
                                    "REFACTORY_MODEL_DSH_HOME": str(tool)})


def _refusal_checks(done: subprocess.CompletedProcess[str], line: str) -> None:
    assert done.returncode != 0
    assert done.stderr.strip() == line, done.stderr
    assert "dsh plugin" not in done.stderr and "profiles" not in done.stderr
    assert "does not exist" not in done.stderr and "Traceback" not in done.stderr


@pytest.mark.parametrize("command", [
    ["-m", "refactory_dsh.cli", "run", f"{NAME}/count", "--knob", "input_dir=in"],
    ["-c", "from refactory_dsh import sandbox; sandbox.smoke('plate_pkg/count', 'w')"],
], ids=["refactory-run", "sandbox-smoke"])
@pytest.mark.parametrize("package_run", [True, False], ids=["package-qa", "other-shell"])
def test_a_mode_run_in_an_agents_shell_refuses_with_one_plain_line(tmp_path, command,
                                                                    package_run):
    """`refactory run` and a direct `sandbox.smoke`, as QA called them in c2_g1 and
    d1_w19a: one line, no profile path, no command that makes a profile; only a package
    run's QA is told about `qa-cases/`, any other shell (a builder's) is not."""
    env = {**os.environ, "DSH_HOME": str(_tool_home(tmp_path, package_run=package_run)),
           "PYTHONPATH": str(REFACTORY)}
    env.pop("REFACTORY_MODEL_DSH_HOME", None)
    done = subprocess.run([sys.executable, *command], cwd=tmp_path / "workspace", env=env,
                          capture_output=True, text=True, timeout=120)
    _refusal_checks(done, workspace.TOOL_SHELL_REFUSAL if package_run
                    else workspace.TOOL_SHELL_REFUSAL_ANY)
    assert ("qa-cases" in done.stderr) is package_run


def _wrapper(tmp_path: Path, *, package_run: bool) -> tuple[Path, Path]:
    """A run's ``in-worktree`` wrapper as the platform writes it, and its worktree."""
    from types import SimpleNamespace

    from refactory_dsh import worktree

    run, tree = tmp_path / "run", tmp_path / "worktree"
    run.mkdir()
    tree.mkdir()
    if package_run:
        (run / "facts.json").write_text(json.dumps({"acceptance": "package"}))
    return worktree.write_wrapper(SimpleNamespace(path=str(tree)), run), run


@pytest.mark.parametrize("command", [
    ["-m", "refactory_dsh.cli", "run", f"{NAME}/count", "--knob", "input_dir=in"],
    ["-c", "from refactory_dsh import sandbox; sandbox.smoke('plate_pkg/count', 'w')"],
], ids=["refactory-run", "sandbox-smoke"])
@pytest.mark.parametrize("package_run", [True, False], ids=["package-qa", "other-shell"])
def test_a_mode_run_through_the_runs_wrapper_refuses_with_the_same_one_line(tmp_path, command,
                                                                            package_run):
    """QA ran ``<run>/.refactory/in-worktree refactory run <pkg>/<mode>`` (c1, rc5). The
    wrapper starts a command with ``env -i``, so the DSH home that says "an agent's shell"
    is gone, and the run was told to set a machine up ("the DSH profile 'graph' does not
    exist at <run>/.refactory/check-home/.dsh/…"), which stops a create run. The wrapper
    now marks its commands as an agent's (`workspace.AGENT_SHELL_ENV`, the run's folder),
    and they get the one line: the QA line in a package run, the other anywhere else.

    Mutation: drop the mark from `worktree.write_wrapper` → the machine-setup text."""
    wrapper, run = _wrapper(tmp_path, package_run=package_run)
    assert f"{workspace.AGENT_SHELL_ENV}={run}" in wrapper.read_text()
    # As QA's shell has it: its own DSH home, which the wrapper takes away.
    env = {**os.environ, "DSH_HOME": str(_tool_home(tmp_path, package_run=package_run)),
           "REFACTORY_PROJECT": str(tmp_path)}
    env.pop("REFACTORY_MODEL_DSH_HOME", None)
    done = subprocess.run([str(wrapper), "env", f"PYTHONPATH={REFACTORY}", sys.executable, *command],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    _refusal_checks(done, workspace.TOOL_SHELL_REFUSAL if package_run
                    else workspace.TOOL_SHELL_REFUSAL_ANY)
    seen = subprocess.run([str(wrapper), "env"], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=60).stdout
    assert "DSH_HOME=" not in seen and f"{workspace.AGENT_SHELL_ENV}={run}" in seen.splitlines()


def test_the_mark_is_read_first_and_a_persons_own_shell_has_none(tmp_path, monkeypatch):
    """The mark alone makes a shell an agent's; it names the run whose QA is told about
    ``qa-cases/``. It is handed on to a sandboxed run and to a check an agent's command
    starts. A person's own shell has no mark and runs modes as before.

    Mutation: read only the DSH homes in `in_tool_shell` → the marked shell is a person's."""
    from refactory_dsh import sandbox, worktree

    run = tmp_path / "run"
    run.mkdir()
    assert workspace.in_tool_shell({workspace.AGENT_SHELL_ENV: str(run)})
    assert workspace.in_tool_shell({workspace.AGENT_SHELL_ENV: "1"})
    assert not workspace.in_tool_shell({}) and not workspace.in_tool_shell({workspace.AGENT_SHELL_ENV: " "})
    assert not workspace.in_tool_shell({"DSH_HOME": str(tmp_path / ".dsh"), "HOME": str(tmp_path)})
    assert workspace.tool_shell_refusal({workspace.AGENT_SHELL_ENV: str(run)}) == workspace.TOOL_SHELL_REFUSAL_ANY
    (run / "facts.json").write_text(json.dumps({"acceptance": "package"}))
    assert workspace.tool_shell_refusal({workspace.AGENT_SHELL_ENV: str(run)}) == workspace.TOOL_SHELL_REFUSAL
    assert workspace.tool_shell_refusal({workspace.AGENT_SHELL_ENV: "1"}) == workspace.TOOL_SHELL_REFUSAL_ANY
    assert sandbox.scrub({workspace.AGENT_SHELL_ENV: str(run), "PATH": "/bin"})[workspace.AGENT_SHELL_ENV] == str(run)
    assert workspace.AGENT_SHELL_ENV not in sandbox.scrub({"PATH": "/bin"})
    monkeypatch.setenv(workspace.AGENT_SHELL_ENV, str(run))
    assert worktree.check_environment(tmp_path, tmp_path / "home")[workspace.AGENT_SHELL_ENV] == str(run)
    monkeypatch.delenv(workspace.AGENT_SHELL_ENV)
    assert workspace.AGENT_SHELL_ENV not in worktree.check_environment(tmp_path, tmp_path / "home")


def test_the_profile_requirement_names_no_profile_in_an_agents_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_HOME", str(_tool_home(tmp_path, package_run=False)))
    said = dsh_profile.requirement()
    assert said == workspace.TOOL_SHELL_REFUSAL_ANY
    with pytest.raises(dsh_profile.ProfileError) as raised:
        dsh_profile.require()
    assert "dsh plugin" not in str(raised.value) and "profiles" not in str(raised.value)


# ── QA's case folders ─────────────────────────────────────────────────────────

def _case(run: Path, name: str, knobs: dict | None = None, files: dict | None = None) -> Path:
    folder = run / qa_cases.FOLDER / name
    for rel, text in (files if files is not None else {"input/plates/p1.csv": "well,value\n"}).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    (folder / "case.json").write_text(json.dumps({
        "id": name, "knobs": knobs if knobs is not None else {"input_dir": "input/plates"},
        "expect": "one row per plate"}))
    return folder


def _loaded(run: Path, *, since: float = 0.0) -> list[dict]:
    return qa_cases.load(qa_cases.snapshot(run, run.parent / "platform-copy", since=since))


def test_cases_load_from_the_platforms_copy_with_their_inputs_made_absolute(tmp_path):
    run = tmp_path / "run"
    _case(run, "readme", {"input_dir": "input/plates", "limit": 3})
    [case] = _loaded(run)
    copy = (tmp_path / "platform-copy" / "readme").resolve()
    assert case["name"] == "readme" and case["expect"] == "one row per plate"
    assert case["knobs"] == {"input_dir": str(copy / "input" / "plates"), "limit": "3"}
    assert (copy / "input" / "plates" / "p1.csv").read_text() == "well,value\n"


def test_a_third_case_is_refused(tmp_path):
    for name in ("one", "two", "three"):
        _case(tmp_path / "run", name)
    with pytest.raises(qa_cases.CaseError, match="at most 2"):
        _loaded(tmp_path / "run")


@pytest.mark.parametrize("value", ["/etc", "../../plates", "input/../../x", "~/.dsh"])
def test_a_knob_outside_the_cases_input_is_refused(tmp_path, value):
    _case(tmp_path / "run", "out", {"input_dir": value})
    with pytest.raises(qa_cases.CaseError, match="input"):
        _loaded(tmp_path / "run")


@pytest.mark.parametrize("value", ["Python's // operator divides and rounds down",
                                   "uses a/b syntax", "https://example.com", "12/17",
                                   "$5.00 per run"])
def test_knob_inline_text_with_slashes_is_not_a_path(tmp_path, value):
    """Text with '/' inside a sentence, a URL or a date stays a plain value (#1029).

    Mutation: back to ``"/" in text`` → refused as a path → fails."""
    _case(tmp_path / "run", "textval", {"input_dir": value})
    [case] = _loaded(tmp_path / "run")
    assert case["knobs"]["input_dir"] == value


@pytest.mark.parametrize("value", ["//etc/passwd", "~root/.ssh/id_ed25519", "..", ".",
                                   ".dsh/credentials", "sub/../../../etc/passwd",
                                   "$HOME/.dsh/credentials", " /etc/passwd",
                                   "/home/u/my docs/key.pem", "/etc/passwd extra",
                                   "../../accept/hidden.json please", "'/etc/passwd'",
                                   "data/plates", "src/main.py", "accept/hidden.json",
                                   "'data/plates'"])
def test_a_value_that_starts_or_climbs_like_a_path_is_still_a_path(tmp_path, value):
    """What #1029 must not let through as text: a value that starts like a path or climbs,
    or one word holding a "/", which would resolve onto the person's own project.

    Mutation: drop ``one_word_path`` → "data/plates" passes as text → fails."""
    _case(tmp_path / "run", "pathval", {"input_dir": value})
    with pytest.raises(qa_cases.CaseError):
        _loaded(tmp_path / "run")


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_a_link_in_a_case_is_refused_wherever_it_points(tmp_path, where):
    folder = _case(tmp_path / "run", "linked")
    target = folder / "input" / "plates" / "p1.csv" if where == "inside" else tmp_path / "key"
    target.write_text("secret\n" if where == "outside" else target.read_text())
    (folder / "input" / "plates" / "more.csv").symlink_to(target)
    with pytest.raises(qa_cases.CaseError, match="is a link"):
        _loaded(tmp_path / "run")


def test_a_hard_link_in_a_case_is_refused(tmp_path):
    folder = _case(tmp_path / "run", "hard")
    (tmp_path / "key").write_text("secret\n")
    os.link(tmp_path / "key", folder / "input" / "plates" / "key.csv")
    with pytest.raises(qa_cases.CaseError, match="hard link"):
        _loaded(tmp_path / "run")


@pytest.mark.parametrize("swap", ["hard-link", "other-file"])
def test_a_file_swapped_between_listing_and_copying_is_refused(tmp_path, monkeypatch, swap):
    """The copy opens each file without following a link and checks, on the opened file,
    that it is the one listed, with one link: a file replaced between listing and opening
    (`qa_cases._BEFORE_OPEN`, so the swap lands exactly there) is refused, and nothing of
    the replacement is copied. The original stays in place under another name, so its
    inode number cannot be reused by the replacement (ext4 reuses a freed one at once,
    which is how CI's run 48470370783 saw an unlink-then-create swap as no change at all:
    a new plain file of QA's own, nothing to leak)."""
    _case(tmp_path / "run", "raced")
    secret = tmp_path / "secret.key"
    secret.write_text("SECRET-TOKEN\n")

    def swap_in(dir_fd: int, name: str) -> None:
        if name != "p1.csv":
            return
        os.rename(name, name + ".kept", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        if swap == "hard-link":
            os.link(secret, name, dst_dir_fd=dir_fd)
        else:
            with open(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=dir_fd),
                      "w") as handle:
                handle.write("SECRET-TOKEN, written in place\n")

    monkeypatch.setattr(qa_cases, "_BEFORE_OPEN", swap_in)
    copy = tmp_path / "platform-copy"
    with pytest.raises(qa_cases.CaseError, match="changed while it was copied"):
        qa_cases.snapshot(tmp_path / "run", copy)
    assert not [path for path in copy.rglob("*")
                if path.is_file() and "SECRET-TOKEN" in path.read_text(errors="ignore")]


def test_a_file_swapped_for_a_fifo_at_opening_is_refused_without_hanging(tmp_path, monkeypatch):
    """The reviewer's attack D2 (#970): a plain file at listing, a FIFO when opened
    (`qa_cases._BEFORE_OPEN`). Opened without O_NONBLOCK the copy blocked forever; now it
    is refused at once."""
    import threading

    folder = _case(tmp_path / "run", "fifo")
    planted = folder / "input" / "plates" / "p1.csv"

    def swap_in(dir_fd: int, name: str) -> None:
        if name == "p1.csv":
            os.unlink(name, dir_fd=dir_fd)
            os.mkfifo(name, dir_fd=dir_fd)

    monkeypatch.setattr(qa_cases, "_BEFORE_OPEN", swap_in)
    said: dict = {}

    def copy() -> None:
        try:
            _loaded(tmp_path / "run")
            said["result"] = "copied"
        except qa_cases.CaseError as exc:
            said["result"] = str(exc)

    worker = threading.Thread(target=copy, daemon=True)
    worker.start()
    worker.join(10)
    if worker.is_alive():  # free the blocked open before failing
        os.close(os.open(planted, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(5)
        pytest.fail("the copy blocked on a FIFO")
    assert "changed while it was copied" in said["result"], said


def test_a_file_gone_while_copied_makes_the_cases_invalid_not_a_crash(tmp_path, monkeypatch):
    """The reviewer's race (5 of 200): a raw OSError from the copy is QA's doing, so the
    cases are refused (``invalid`` in the receipt), never the check's failure."""
    _case(tmp_path / "run", "racing")
    real_stat = os.stat

    def gone(path, *args, **kwargs):
        if path == "p1.csv":
            raise FileNotFoundError(2, "No such file or directory", path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(qa_cases.os, "stat", gone)
    with pytest.raises(qa_cases.CaseError, match="changed while it was copied"):
        _loaded(tmp_path / "run")


def test_the_second_copy_from_the_platforms_copy_follows_no_link(tmp_path):
    """The reviewer's attack E (#970): a file of the platform's copy swapped for a link to
    a key before a run copies it in. The run's copy (`qa_cases.copy_own`) refuses the
    link, and the key's text reaches no copy."""
    run = tmp_path / "run"
    _case(run, "readme")
    [case] = _loaded(run)
    key = tmp_path / "outside" / "secret.key"
    key.parent.mkdir()
    key.write_text("SECRET-TOKEN")
    copied_file = Path(case["knobs"]["input_dir"]) / "p1.csv"
    copied_file.unlink()
    copied_file.symlink_to(key)
    with pytest.raises(qa_cases.CaseError, match="is a link"):
        qa_cases.copy_own(Path(case["knobs"]["input_dir"]), tmp_path / "run-copy")
    assert not any("SECRET" in f.read_text() for f in (tmp_path / "run-copy").rglob("*")
                   if f.is_file())
    # A folder on the way swapped for a link is not followed either.
    plates = Path(case["knobs"]["input_dir"])
    moved = plates.with_name("moved")
    plates.rename(moved)
    plates.symlink_to(key.parent)
    with pytest.raises(qa_cases.CaseError, match="changed while it was copied"):
        qa_cases.copy_own(plates / "secret.key", tmp_path / "run-copy-2")


def test_the_platforms_copy_is_its_own_users_alone(tmp_path):
    """0700, even when the folder was there already, open to others."""
    (tmp_path / "platform-copy").mkdir(mode=0o755)
    (tmp_path / "platform-copy").chmod(0o755)
    copy = qa_cases.snapshot(tmp_path / "run", tmp_path / "platform-copy")
    assert copy.stat().st_mode & 0o777 == 0o700


def test_snapshot_preserves_the_owner_execute_bit(tmp_path):
    """An executable script (build.sh, gradlew, mvnw) in a case's input keeps its
    execute bit in the platform's copy: without it, ``./build.sh compile`` fails."""
    folder = _case(tmp_path / "run", "java",
                   knobs={"input_dir": "input/project"},
                   files={"input/project/build.sh": "#!/bin/sh\necho ok\n"})
    script = folder / "input" / "project" / "build.sh"
    script.chmod(0o755)
    [case] = _loaded(tmp_path / "run")
    copied = Path(case["knobs"]["input_dir"]) / "build.sh"
    assert copied.exists()
    mode = copied.stat().st_mode
    assert mode & 0o100, f"owner-execute lost: {oct(mode)}"
    assert mode & 0o200, f"owner-write lost: {oct(mode)}"


def test_copy_own_preserves_the_owner_execute_bit(tmp_path):
    """The run's own copy of QA's input (``copy_own``) keeps the execute bit too."""
    folder = _case(tmp_path / "run", "mvn",
                   knobs={"input_dir": "input/repo"},
                   files={"input/repo/mvnw": "#!/bin/sh\necho ok\n"})
    (folder / "input" / "repo" / "mvnw").chmod(0o755)
    [case] = _loaded(tmp_path / "run")
    dest = tmp_path / "run-copy"
    qa_cases.copy_own(Path(case["knobs"]["input_dir"]), dest)
    copied = dest / "mvnw"
    assert copied.exists()
    mode = copied.stat().st_mode
    assert mode & 0o100, f"owner-execute lost: {oct(mode)}"
    assert mode & 0o200, f"owner-write lost: {oct(mode)}"


def test_snapshot_does_not_add_setuid_or_setgid(tmp_path):
    """A setuid or setgid bit on the original must not reach the copy."""
    import stat
    folder = _case(tmp_path / "run", "suid",
                   knobs={"input_dir": "input/tool"},
                   files={"input/tool/run.sh": "#!/bin/sh\n"})
    script = folder / "input" / "tool" / "run.sh"
    script.chmod(0o4755)
    [case] = _loaded(tmp_path / "run")
    copied = Path(case["knobs"]["input_dir"]) / "run.sh"
    assert not copied.stat().st_mode & (stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX)


def test_snapshot_keeps_a_private_file_private(tmp_path):
    """A 0o600 file in a case stays unreadable to group/other in the copy."""
    folder = _case(tmp_path / "run", "private",
                   knobs={"input_dir": "input/repo"},
                   files={"input/repo/secret.cfg": "x=1\n"})
    (folder / "input" / "repo" / "secret.cfg").chmod(0o600)
    [case] = _loaded(tmp_path / "run")
    copied = Path(case["knobs"]["input_dir"]) / "secret.cfg"
    assert copied.stat().st_mode & 0o077 == 0, oct(copied.stat().st_mode)


def test_cases_over_the_size_cap_are_refused(tmp_path, monkeypatch):
    _case(tmp_path / "run", "big", files={"input/plates/p1.csv": "x" * 4096})
    monkeypatch.setattr(qa_cases, "SNAPSHOT_MAX_BYTES", 1024)
    with pytest.raises(qa_cases.CaseError, match="more than"):
        _loaded(tmp_path / "run")


def test_a_past_rounds_case_is_not_this_rounds(tmp_path):
    folder = _case(tmp_path / "run", "old")
    os.utime(folder / "case.json", (1000, 1000))
    assert _loaded(tmp_path / "run", since=2000) == []


# ── the check's job ───────────────────────────────────────────────────────────

class _Clock:
    """An injected clock: `sleep` moves it on, and nothing really waits."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _ctx(tmp_path: Path, **facts) -> nn.RunContext:
    return nn.RunContext(tmp_path / "run", facts=facts, knobs={"smoke_timeout_s": 120})


@pytest.fixture
def shielded(monkeypatch):
    """The shield is there, and no mode runs other than through `run_adversarial`."""
    monkeypatch.setattr(run_confine, "shield_unavailable", lambda route, root=None: "")
    monkeypatch.setattr(create_ops, "_model_context", lambda ctx: {})

    def no_other_runner(*args, **kwargs):
        raise AssertionError("a mode ran outside run_adversarial")

    monkeypatch.setattr(sandbox, "smoke", no_other_runner)
    monkeypatch.setattr(create_ops, "smoke", no_other_runner)


def _job(ctx, clock: _Clock, **kwargs):
    return qa_cases.run(ctx, project=None, guard=ctx.workdir / "g", identifier=f"{NAME}/count",
                        described=None, agent_nodes=[], clock=clock, sleep=clock.sleep,
                        **kwargs)


def test_qas_report_without_ready_ends_the_wait_at_once(tmp_path, shielded):
    ctx = _ctx(tmp_path)
    ctx.write_text(qa_cases.REPORT, "# QA\n")
    clock = _Clock()
    receipt = _job(ctx, clock)
    assert receipt["status"] == "none" and "without" in receipt["reason"]
    assert clock.slept == [] and ctx.read_json(qa_cases.RECEIPT) == receipt


def test_no_ready_within_the_cap_is_none(tmp_path, shielded):
    ctx = _ctx(tmp_path)
    clock = _Clock()
    receipt = _job(ctx, clock)
    assert receipt["status"] == "none"
    assert f"{qa_cases.QA_CASES_WAIT_S} s" in receipt["reason"]
    assert clock.now >= qa_cases.QA_CASES_WAIT_S and len(clock.slept) > 1


def test_a_fix_round_with_no_qa_item_waits_for_nothing(tmp_path, shielded):
    ctx = _ctx(tmp_path, fix_round=True, fix_for_qa_director="")
    clock = _Clock()
    assert _job(ctx, clock)["status"] == "none" and clock.slept == []


def _fake_runs(given: list, *, ok: bool = True, read: dict | None = None):
    """`create_ops.run_adversarial` as QA's job calls it: each case "runs" in a folder of
    its own, and the knob file it would read is read here (``read``)."""
    def run_adversarial(ctx_, **kwargs):
        given.append(kwargs)
        planned, outcomes, results = [], [], []
        for number, case in enumerate(kwargs["cases"]):
            workdir = Path(kwargs["output_root"]) / f"r{number}"
            (workdir / run_confine.RECORD).parent.mkdir(parents=True)
            (workdir / run_confine.RECORD).write_text("{}")
            if read is not None:
                folder = Path(case["knobs"]["input_dir"])
                read[case["name"]] = {f.name: f.read_text() for f in sorted(folder.iterdir())}
            result = (sandbox.SandboxResult(ok=True, payload={"exit_ok": True, "score": 1.0})
                      if ok else sandbox.SandboxResult(
                          ok=False, returncode=1, stderr="KeyError: 'plates'",
                          payload={"exit_ok": False, "error": "KeyError: 'plates'"}))
            planned.append({"case": case, "workdir": workdir})
            outcomes.append({"result": result, "written": []})
            results.append({"name": case["name"], "mode": f"{NAME}/count",
                            "workdir": str(workdir), "elapsed_s": 2.0})
        return {"planned": planned, "outcomes": outcomes, "results": results}
    return run_adversarial


def _ready(ctx) -> None:
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")


def test_ready_cases_run_through_run_adversarial_from_the_platforms_copy(tmp_path, shielded,
                                                                          monkeypatch):
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    _ready(ctx)
    given: list = []
    monkeypatch.setattr(create_ops, "run_adversarial", _fake_runs(given))
    receipt = _job(ctx, _Clock())
    [call] = given
    assert call["output_root"] == ctx.workdir / qa_cases.RUNS
    assert call["receipt_name"] == qa_cases.RECEIPT and call["check_input"] is False
    assert call["guard"] == ctx.workdir / "g" / "qa"
    assert [case["name"] for case in call["cases"]] == ["readme"]
    # The runs read the platform's copy, outside the run directory, kept out of the
    # person's input guard, and gone once they are done.
    copy = Path(call["own_inputs"])
    assert not copy.resolve().is_relative_to(ctx.workdir.resolve()) and not copy.exists()
    assert copy.parent.stat().st_mode & 0o777 == 0o700
    # Under refactory's own store, outside the temporary area an agent's workspace policy
    # may write (in a test, the store itself lies in pytest's temporary folder).
    assert copy.is_relative_to(run_confine.inputs_store())
    assert call["copy_own"] is qa_cases.copy_own
    assert Path(call["cases"][0]["knobs"]["input_dir"]).is_relative_to(copy)
    assert receipt["status"] == "ran"
    [row] = receipt["cases"]
    assert row["status"] == "ran" and row["ok"] is True and row["confined"] is True
    assert row["folder"] == str(ctx.workdir / qa_cases.RUNS / "r0")


def test_a_case_swapped_for_a_link_after_ready_runs_as_it_was(tmp_path, shielded, monkeypatch):
    """The reviewer's probe (#970): once the receipt says ``running``, QA swaps its input
    for a link to a file outside (a key, say). The run reads the platform's copy, taken
    before, so the key never reaches the run's input."""
    ctx = _ctx(tmp_path)
    folder = _case(ctx.workdir, "readme")
    _ready(ctx)
    key = tmp_path / "protected-key"
    key.write_text("SECRET-VALUE\n")
    write = qa_cases._write

    def swap_when_running(ctx_, receipt):
        if receipt.get("status") == "running":
            planted = folder / "input" / "plates" / "p1.csv"
            planted.unlink()
            planted.symlink_to(key)
        return write(ctx_, receipt)

    monkeypatch.setattr(qa_cases, "_write", swap_when_running)
    read: dict = {}
    monkeypatch.setattr(create_ops, "run_adversarial", _fake_runs([], read=read))
    assert _job(ctx, _Clock())["status"] == "ran"
    assert (folder / "input" / "plates" / "p1.csv").is_symlink()  # the swap happened
    assert read == {"readme": {"p1.csv": "well,value\n"}}


def test_a_case_with_unresolved_input_that_ran_stays_as_ran(tmp_path, shielded, monkeypatch):
    """When resolve drops a declared input (bad path, duplicate folder), the mode still
    ran: its failure is a real finding, not hidden behind not_run."""

    def run_unresolved_input(ctx_, **kwargs):
        planned, outcomes, results = [], [], []
        for number, case in enumerate(kwargs["cases"]):
            workdir = Path(kwargs["output_root"]) / f"r{number}"
            (workdir / run_confine.RECORD).parent.mkdir(parents=True)
            (workdir / run_confine.RECORD).write_text("{}")
            result = sandbox.SandboxResult(
                ok=False, returncode=1,
                stderr="dsh: prepare exited with code 1: ValueError: "
                       "target 'input' is missing or empty",
                payload={"exit_ok": False})
            planned.append({"case": case, "workdir": workdir})
            outcomes.append({"result": result, "written": []})
            results.append({"name": case["name"], "mode": f"{NAME}/count",
                            "workdir": str(workdir), "elapsed_s": 1.0})
        return {"planned": planned, "outcomes": outcomes, "results": results}

    ctx = _ctx(tmp_path)
    ctx.write_json("brief.json", {"requires_input": ["target", "defect"]})
    _case(ctx.workdir, "sample")
    _ready(ctx)
    monkeypatch.setattr(create_ops, "run_adversarial", run_unresolved_input)
    receipt = _job(ctx, _Clock())
    [row] = receipt["cases"]
    assert row["status"] == "ran", f"expected ran, got {row['status']}"
    assert row["ok"] is False


def test_a_case_that_failed_on_the_mode_stays_as_ran(tmp_path, shielded, monkeypatch):
    """When a QA case ran the mode and the mode failed, the case stays as 'ran' — a
    real product failure that becomes an un-dismissable L*."""

    def run_failed_mode(ctx_, **kwargs):
        planned, outcomes, results = [], [], []
        for number, case in enumerate(kwargs["cases"]):
            workdir = Path(kwargs["output_root"]) / f"r{number}"
            (workdir / run_confine.RECORD).parent.mkdir(parents=True)
            (workdir / run_confine.RECORD).write_text("{}")
            result = sandbox.SandboxResult(
                ok=False, returncode=1,
                stderr="dsh: prepare exited with code 1: ValueError: "
                       "data_dir input does not exist",
                payload={"exit_ok": False})
            planned.append({"case": case, "workdir": workdir})
            outcomes.append({"result": result, "written": []})
            results.append({"name": case["name"], "mode": f"{NAME}/count",
                            "workdir": str(workdir), "elapsed_s": 1.0})
        return {"planned": planned, "outcomes": outcomes, "results": results}

    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "sample")
    _ready(ctx)
    monkeypatch.setattr(create_ops, "run_adversarial", run_failed_mode)
    receipt = _job(ctx, _Clock())
    [row] = receipt["cases"]
    assert row["status"] == "ran", f"expected ran, got {row['status']}"
    assert row["ok"] is False


def test_a_live_run_that_failed_is_recorded_and_goes_back_through_the_judge(
        tmp_path, shielded, monkeypatch):
    """A genuine failure of the built mode on QA's own input (ok false) is a finding QA
    reports and the judge sends back: never a stop, never a pass."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    _ready(ctx)
    monkeypatch.setattr(create_ops, "run_adversarial", _fake_runs([], ok=False))
    receipt = _job(ctx, _Clock())
    [row] = receipt["cases"]
    assert (receipt["status"], row["status"], row["ok"]) == ("ran", "ran", False)
    assert "KeyError" in row["error"]
    finding = f"BLOCKING: ops.py: the README command fails on QA's case readme: {row['error']}"
    judged = _judged(tmp_path / "judged", f"# QA\n{finding}\n", overwatch_judgment(
        "redo", must_fix=[{"what": f"QA's live run readme failed: {row['error']}",
                           "where": "ops.py", "severity": "high"}]))
    verdict = design_ops.gate_judges(judged)
    assert verdict == "reloop" and "QA's live run readme failed" in verdict.reason


@pytest.mark.parametrize("raised", ["copy", "reach"])
def test_a_live_run_writing_its_input_copy_or_reaching_out_goes_back(tmp_path, shielded,
                                                                    monkeypatch, raised):
    """As for every other run of the check: re-raised, not recorded as advice."""
    from refactory_dsh import input_guard, reach_scan

    error = (input_guard.InputCopyChanged(["added: knob-input_dir/x"]) if raised == "copy"
             else reach_scan.ReachedOutside(["/home/someone/.ssh"]))

    def run_adversarial(*args, **kwargs):
        raise error

    monkeypatch.setattr(create_ops, "run_adversarial", run_adversarial)
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    _ready(ctx)
    with pytest.raises(type(error)):
        _job(ctx, _Clock())


def test_without_the_shield_nothing_runs_and_the_receipt_says_refused(tmp_path, shielded,
                                                                       monkeypatch):
    monkeypatch.setattr(run_confine, "shield_unavailable",
                        lambda route, root=None: "no bubblewrap and no Landlock here")
    monkeypatch.setattr(create_ops, "run_adversarial",
                        lambda *a, **k: pytest.fail("a QA case ran without the shield"))
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")
    from refactory_dsh import target_guard

    warned: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)
    receipt = _job(ctx, _Clock())
    assert receipt["status"] == "refused" and receipt["cases"] == []
    assert "no bubblewrap and no Landlock here" in receipt["reason"]
    # Said to the person too, at once: C62 skipped is never silent.
    assert any("QA's live runs did not happen" in line for line in warned), warned


def test_a_setup_failed_case_is_not_run_and_produces_no_L_finding(tmp_path):
    """A QA live run whose case setup failed before the mode ran has status 'not_run'
    so it does not become an L* finding the judge cannot dismiss."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\nsetup error\n", overwatch_judgment("pass"))
    ctx.write_json(qa_cases.RECEIPT, {"status": "ran", "cases": [{
        "id": "sample", "status": "not_run", "ok": False,
        "error": "inconclusive: case could not be set up: permission denied",
        "folder": "/runs/r1", "expect": "Score 1.0"}]})
    assert design_ops._live_run_findings(ctx) == []


def test_a_failed_live_run_with_unresolved_input_produces_L_finding(tmp_path):
    """A mode that ran and crashed is a real finding even when resolve dropped an input
    (bad path, duplicate folder): the receipt says 'ran', and the judge must account."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\nThe live run crashed.\n",
                  overwatch_judgment("pass"))
    ctx.write_json(qa_cases.RECEIPT, {"status": "ran", "cases": [{
        "id": "sample", "status": "ran", "ok": False,
        "error": "ValueError: target 'input' is missing or empty",
        "folder": "/runs/r1", "expect": "Score 1.0"}]})
    assert [f["id"] for f in design_ops.design_findings(ctx)] == ["L1"]
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop", verdict


def test_a_failed_live_run_with_a_passing_judge_goes_back(tmp_path):
    """The reviewer's probe (#970): QA's live run crashed (ok false) and the judge said
    pass. The failed row is a finding of the round the judge must account for, so its
    silence sends the change back."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\nThe live run crashed: KeyError A1.\n",
                  overwatch_judgment("pass"))
    ctx.write_json(qa_cases.RECEIPT, {"status": "ran", "cases": [{
        "id": "readme", "status": "ran", "ok": False, "error": "KeyError: 'A1' in report.py",
        "folder": "/runs/r1", "expect": "a CSV row per plate"}]})
    assert [f["id"] for f in design_ops.design_findings(ctx)] == ["L1"]
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop", verdict
    assert "QA's live run readme failed (ran): KeyError: 'A1' in report.py" in verdict.reason


def test_a_live_run_on_the_pull_request_is_short_and_names_run_paths_relative(tmp_path):
    """A receipt's reason and a failed row reach the pull request on one line each: paths
    inside the run folder relative to it, each case's error cut at about 300 characters."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\nran\n", overwatch_judgment("pass"))
    run = str(ctx.workdir)
    long_error = f"Traceback at {run}/qa-live-runs/r1/ops.py: " + "boom " * 400
    error = qa_cases.brief(long_error, ctx.workdir)
    ctx.write_json(qa_cases.RECEIPT, {"status": "error", "cases": [],
                                      "reason": f"no case ran to its end: {long_error}"})
    assert design_ops.gate_judges(ctx) == "proceed"
    line = next(line for line in ctx.read_text("reviews/qa-gate.txt").splitlines()
                if "QA's live run did not happen" in line)
    assert run not in line and "qa-live-runs/r1/ops.py" in line
    assert len(error) <= qa_cases.BRIEF_LIMIT + 2 and " … " in error
    assert len(line) < 1200
    # A failed row the judge must account for is as short.
    ctx.write_json(qa_cases.RECEIPT, {"status": "ran", "cases": [{
        "id": "case1", "status": "ran", "ok": False, "error": long_error,
        "folder": f"{run}/qa-live-runs/r1", "expect": "rows"}]})
    [finding] = design_ops.design_findings(ctx)
    assert run not in finding["text"] and len(finding["text"]) < 800


def test_a_timed_out_live_runs_reason_keeps_its_cause_on_one_line(tmp_path, shielded,
                                                                  monkeypatch):
    """The real `run` reason for a timed-out case: its text is many lines, stdout first
    and the cause last on stderr (`sandbox.SandboxResult.problem`); the reason is one line,
    short, and keeps the cause."""
    ctx = _ctx(tmp_path)
    _case(ctx.workdir, "readme")
    _ready(ctx)
    run = str(ctx.workdir)

    def run_adversarial(ctx_, **kwargs):
        workdir = Path(kwargs["output_root"]) / "r0"
        (workdir / run_confine.RECORD).parent.mkdir(parents=True)
        (workdir / run_confine.RECORD).write_text("{}")
        result = sandbox.SandboxResult(
            ok=False, returncode=1, timed_out=True, timeout_kind="inactivity", timeout_s=60,
            stdout="\n".join(f"step {i}: reading {run}/qa-live-runs/r0/input-copies/plate{i}.csv "
                             + "x" * 40 for i in range(8)),
            stderr="Traceback (most recent call last):\n  File \"ops.py\", line 9\n"
                   "ValueError: the plates folder is empty")
        return {"planned": [{"case": kwargs["cases"][0], "workdir": workdir}],
                "outcomes": [{"result": result, "written": []}],
                "results": [{"name": "readme", "workdir": str(workdir), "elapsed_s": 61.0}]}

    monkeypatch.setattr(create_ops, "run_adversarial", run_adversarial)
    receipt = _job(ctx, _Clock())
    assert receipt["status"] == "timed_out"
    reason = receipt["reason"]
    assert "\n" not in reason and run not in reason, reason
    assert "ValueError: the plates folder is empty" in reason, reason
    assert "timed out (inactivity" in reason and len(reason) < qa_cases.BRIEF_LIMIT + 80


def test_paths_outside_the_run_name_the_home_folder_as_a_tilde(tmp_path, monkeypatch):
    home = tmp_path / "home" / "someone"
    monkeypatch.setenv("HOME", str(home))
    said = qa_cases.brief(f"could not read {home}/.dsh/config.json\nnor {home}/x",
                          tmp_path / "run")
    assert said == "could not read ~/.dsh/config.json nor ~/x"


def test_a_refused_live_run_is_on_the_pull_request(tmp_path):
    """C62 skipped is never silent: the judge passed, the run goes on, and the gate lists
    QA's live run that did not happen, from the platform's receipt."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\nran what I could\n", overwatch_judgment("pass"))
    ctx.write_json(qa_cases.RECEIPT, {"status": "refused", "cases": [],
                                      "reason": "nothing ran: no shield here"})
    assert design_ops.gate_judges(ctx) == "proceed"
    gate = ctx.read_text("reviews/qa-gate.txt")
    assert "QA's live run did not happen (qa-live-runs.json: refused: nothing ran" in gate


# ── in the package check, on a real package ──────────────────────────────────

def _qa_wrote(ctx: nn.RunContext, plates_dir: Path) -> None:
    files = {f"input/plates/{path.name}": path.read_text() for path in plates_dir.iterdir()}
    _case(ctx.workdir, "readme", {"input_dir": "input/plates"}, files)
    (ctx.workdir / qa_cases.FOLDER / qa_cases.READY).write_text("")


def test_beside_the_reviews_qas_case_runs_the_built_mode_behind_the_shield(
        tmp_path, project, plates, monkeypatch):  # noqa: F811 - fixtures
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _qa_wrote(ctx, plates)
    # Whatever this machine's shield, the job is asked as the run asks it; the record of
    # the run's confinement is the sandbox's own.
    monkeypatch.setattr(run_confine, "shield_unavailable", lambda route, root=None: "")
    result = package_check.check(ctx, attempt="a1", beside_reviews=True)
    assert result.ok, result.stdout
    receipt = ctx.read_json(qa_cases.RECEIPT)
    assert receipt["status"] == "ran", receipt
    [row] = receipt["cases"]
    assert row["status"] == "ran" and row["ok"] is True, row
    folder = Path(row["folder"])
    assert folder.is_relative_to(ctx.workdir / qa_cases.RUNS)
    assert (folder / run_confine.RECORD).is_file() and row["confined"] is True
    guard = Path(result.payload["view"]).parent / "a1.guard"
    assert (guard / "qa").is_dir()


def test_a_link_planted_in_the_platforms_copy_never_reaches_a_real_run(
        tmp_path, project, plates, monkeypatch):  # noqa: F811 - fixtures
    """Attack E through the real call path: the platform's copy is changed after it is
    loaded (a file swapped for a link to a key); `run_adversarial` copies it with
    `qa_cases.copy_own`, which refuses the link, so the case does not run and the key's
    text is in no run folder."""
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _qa_wrote(ctx, plates)
    monkeypatch.setattr(run_confine, "shield_unavailable", lambda route, root=None: "")
    key = tmp_path / "secret.key"
    key.write_text("well,value\nSECRET-TOKEN,1\n")
    real_load = qa_cases.load

    def load_then_plant(cases):
        found = real_load(cases)
        for path in Path(found[0]["knobs"]["input_dir"]).iterdir():
            path.unlink()
            path.symlink_to(key)
        return found

    monkeypatch.setattr(qa_cases, "load", load_then_plant)
    result = package_check.check(ctx, attempt="a1", beside_reviews=True)
    assert result.ok, result.stdout
    [row] = ctx.read_json(qa_cases.RECEIPT)["cases"]
    assert row["status"] == "not_run" and "is a link" in row["error"], row
    assert not any("SECRET-TOKEN" in f.read_text(errors="replace")
                   for f in (ctx.workdir / qa_cases.RUNS).rglob("*")
                   if f.is_file() and not f.is_symlink())


@pytest.mark.parametrize("swap", ["", "file", "folder"], ids=["no-swap", "swap-file", "swap-folder"])
@pytest.mark.parametrize("linked_home", [False, True], ids=["home", "linked-home"])
def test_the_platforms_copy_is_the_platforms_however_its_home_is_spelled(
        tmp_path, project, plates, monkeypatch, linked_home, swap):  # noqa: F811 - fixtures
    """The reviewer's real-path test (#970, at 6f02382599): refactory's home behind a link.
    Its paths arrive resolved; compared by spelling they were taken for the person's
    input, so (no swap) the copy's cleanup failed the build as a write into the person's
    input, and (swap) the link-following copy brought the key in. Now neither: the copy is
    never `input_guard.copy`'s, and a swapped link is refused."""
    from refactory_dsh import input_guard

    home = tmp_path / ("linkhome" if linked_home else "rhome")
    if linked_home:
        (tmp_path / "realhome").mkdir()
        home.symlink_to(tmp_path / "realhome")
    monkeypatch.setenv("REFACTORY_HOME", str(home))
    monkeypatch.setattr(run_confine, "shield_unavailable", lambda route, root=None: "")
    secret = tmp_path / "outside" / "secret.key"
    secret.parent.mkdir()
    secret.write_text("SECRET-TOKEN\n")
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _qa_wrote(ctx, plates)
    real_load = qa_cases.load

    def load(cases):
        found = real_load(cases)
        if swap == "file":
            for path in Path(cases).rglob("*.csv"):
                path.unlink()
                path.symlink_to(secret)
        elif swap == "folder":  # the knob's own folder, which resolving would follow
            folder = Path(found[0]["knobs"]["input_dir"])
            shutil.rmtree(folder)
            (secret.parent / "p1.csv").write_text("well,value\nSECRET-TOKEN,1\n")
            folder.symlink_to(secret.parent)
        return found

    monkeypatch.setattr(qa_cases, "load", load)
    real_copy, guarded = input_guard.copy, []

    def copy(inputs, dest, **kwargs):
        guarded.extend(str(inp.path) for inp in inputs)
        return real_copy(inputs, dest, **kwargs)

    monkeypatch.setattr(input_guard, "copy", copy)
    result = package_check.check(ctx, attempt="a1", beside_reviews=True)
    assert result.ok, result.stdout
    store = run_confine.inputs_store()
    assert not [path for path in guarded
                if Path(path).is_relative_to(store) or Path(path).is_relative_to(store.resolve())]
    [row] = ctx.read_json(qa_cases.RECEIPT)["cases"]
    if swap:
        assert row["status"] == "not_run" and "is a link" in row["error"], row
    else:
        assert (row["status"], row["ok"]) == ("ran", True), row
    assert not [path for path in (ctx.workdir / qa_cases.RUNS).rglob("*")
                if path.is_file() and "SECRET-TOKEN" in path.read_text(errors="ignore")]


@pytest.mark.parametrize(("attempt", "beside"), [("a1" + package_check.SELF_CHECK, True),
                                                  ("a1", False)])
def test_no_qa_job_in_a_self_check_or_a_check_not_beside_the_reviews(
        tmp_path, project, plates, monkeypatch, attempt, beside):  # noqa: F811 - fixtures
    ctx = _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES), plates)
    _qa_wrote(ctx, plates)
    monkeypatch.setattr(qa_cases, "run", lambda *a, **k: pytest.fail("QA's job ran"))
    result = package_check.check(ctx, attempt=attempt, beside_reviews=beside)
    assert result.ok, result.stdout
    assert not ctx.exists(qa_cases.RECEIPT)


# ── the prompts ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", [CreateMode, EditMode])
def test_a_packages_qa_writes_cases_and_never_runs_the_mode_itself(mode):
    graph = mode().build()
    qa = graph.nodes["qa_director"].prompt_template
    assert "qa-cases/<id>/case.json" in qa and "qa-cases/ready" in qa
    assert "Do not call `refactory run` or `sandbox.smoke`" in qa
    assert "run the built pipeline end to end at least once yourself" not in qa
    fix_round = qa.split("{% if fix_round %}")[1].split("{% endif %}{% else %}")[0]
    assert "qa-cases/ready" in fix_round
    review = graph.nodes["code_reviewer"].prompt_template
    assert "run it exactly as the README gives it" not in review
    assert "is not yours to run or re-check" in review and "sample_knobs" not in review
    assert "qa-live-runs.json" in graph.nodes["overwatch"].prompt_template
    assert "QA's live run did not happen" in graph.nodes["overwatch"].prompt_template
    assert "qa-live-runs.json" in graph.nodes["check"].writes


def test_designs_reviewers_keep_their_own_live_run():
    graph = DesignMode().build()
    assert "qa-cases" not in graph.nodes["qa_director"].prompt_template
    assert "run it exactly as the README gives it" in graph.nodes["code_reviewer"].prompt_template
    assert "qa-live-runs.json" not in graph.nodes["overwatch"].prompt_template


# ── an UNAVAILABLE from refactory's own runner never halts the run (d1_g1_1209_1710) ──

#: QA's report in d1_g1_1209_1710, which halted the run at gate_judges, as it was written.
D1_G1_UNAVAILABLE = (
    "UNAVAILABLE: DSH graph profile — the `refactory run` command and `sandbox.smoke()` both "
    "fail with `ProfileError: the DSH profile 'graph' does not exist`. The two beyond-smoke "
    "end-to-end runs required by the review protocol could not be performed. To unblock: "
    "create the graph profile with `dsh plugin --profile graph add <bundle>/graph` in the "
    "canary DSH home at `/tmp/create-rg/canary-dsh-home`.")
D1_G1_FINDING = ("BLOCKING: mode.py: the `target` knob declared on line 33 with `required=True` "
                 "is silently overridden by `**repo_change.knobs()` on line 48")
D1_G1_QA = ("# QA Director Review\n\n## Summary\n\nThe smoke run passes with score 1.0.\n\n"
            + D1_G1_UNAVAILABLE + "\n\n## Findings\n\n" + D1_G1_FINDING + "\n")


def _judged(tmp_path: Path, qa: str, judgment: str) -> nn.RunContext:
    from refactory_dsh import design_ops, judges

    ctx = nn.RunContext(tmp_path / "run", facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text("reviews/qa.md", qa)
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    return ctx


def test_d1_g1s_runner_unavailable_is_said_not_a_halt(tmp_path):
    """The exact d1_g1 shape, with a judge that passed: the run goes on, and the pull
    request says QA's live run did not happen."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, D1_G1_QA, overwatch_judgment("pass"))
    assert design_ops.gate_judges(ctx) == "proceed"
    gate = ctx.read_text("reviews/qa-gate.txt")
    assert "QA's live run did not happen" in gate and "ProfileError" in gate


def test_d1_g1s_mode_finding_still_goes_back_and_no_blocking_item_is_dropped(tmp_path):
    """QA's finding about the mode stays a send-back, and a judge's blocking item is never
    dropped, the runner's UNAVAILABLE in its must-fix list included."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    judgment = overwatch_judgment("redo", must_fix=[
        {"what": "the target knob is not required", "where": "mode.py", "severity": "high"},
        {"what": D1_G1_UNAVAILABLE, "severity": "high"}])
    ctx = _judged(tmp_path, D1_G1_QA, judgment)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop", verdict
    assert "the target knob is not required" in verdict.reason
    assert "ProfileError: the DSH profile" in verdict.reason


#: The reviewer's probes (#970): an UNAVAILABLE that mentions a live run but is not the
#: runner's own text is a real failure, never "our runner was unavailable".
DEPENDENCY_401 = ("UNAVAILABLE: the ChemSpider API key (CHEMSPIDER_KEY) - the mode needs it; "
                  "my case in qa-live-runs.json failed with 401 Unauthorized. Unblock: set "
                  "CHEMSPIDER_KEY.")


def test_a_review_dependency_line_mentioning_qa_live_runs_still_stops(tmp_path):
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "# QA\n" + DEPENDENCY_401 + "\n", overwatch_judgment("pass"))
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: the ChemSpider"):
        design_ops.gate_judges(ctx)


def test_a_judges_live_run_crash_phrased_unavailable_goes_back(tmp_path):
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    judgment = overwatch_judgment("redo", must_fix=[{
        "what": "UNAVAILABLE: refactory run of QA case1 crashed: ModuleNotFoundError: No "
                "module named 'rdkit' (the package does not declare it)",
        "where": "pyproject", "severity": "high"}])
    ctx = _judged(tmp_path, "# QA\ncase1 crashed\n", judgment)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "No module named 'rdkit'" in verdict.reason


def test_the_runs_own_machine_setup_problem_still_stops_and_d1_g1_still_proceeds(tmp_path):
    """The RC's agent-facing profile text ("does not exist at ... This is machine setup ...
    stop and report it", `dsh_profile.NOT_A_RUNS_FIX`) is not the runner's refusal: it
    stops the run. d1_g1's "ProfileError: the DSH profile ..." line still does not."""
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    setup = ("UNAVAILABLE: the DSH profile 'graph' does not exist at /home/someone/.dsh/"
             f"profiles/graph. {dsh_profile.NOT_A_RUNS_FIX}")
    ctx = _judged(tmp_path / "setup", f"# QA\n{setup}\n", overwatch_judgment("pass"))
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: the DSH profile"):
        design_ops.gate_judges(ctx)
    assert design_ops.gate_judges(_judged(tmp_path / "d1_g1", D1_G1_QA,
                                          overwatch_judgment("pass"))) == "proceed"


def test_an_unavailable_dependency_of_the_artifact_still_stops_the_run(tmp_path):
    from refactory_dsh import design_ops
    from tests_support import overwatch_judgment

    ctx = _judged(tmp_path, "ran what I could\nUNAVAILABLE: no display; run under xvfb\n",
                  overwatch_judgment("pass"))
    with pytest.raises(ValueError, match="validation unavailable: UNAVAILABLE: no display"):
        design_ops.gate_judges(ctx)
