"""The shield on macOS: `run_shield.sh`'s ``seatbelt`` arm, under real ``sandbox-exec``.

Each guarantee the Linux shield gives a built mode's agents' commands and a built
package's code has a test here that runs the real runner with the profile
`run_confine.shield` builds (`seatbelt.shield_profile`): the person's keys unreadable,
credential variables dropped, unix sockets outside the run unreachable, writes confined,
a temporary folder of its own, the network off (or outbound without the host's
loopback), other processes' environment hidden, and what a command leaves running ended.
A hand-written mode's agent gets the cover alone and keeps the writes DSH's own profile
gives it today (its workspace, the shared /tmp and DSH's temporary folder).

These drive the runner directly with the arguments DSH's local sandbox provider hands it
(bubblewrap's dialect: the folder to write is the last ``--bind``), without Node. Where
Seatbelt cannot be applied (not macOS, or a session already inside a sandbox) they skip,
saying why; on CI's macOS job, which requires the sandboxes
(``REFACTORY_REQUIRE_CODE_SANDBOX``), they fail instead (`shield_support.need`). The
profile's own shape and the bash 3.2 rewrite's arguments for the Linux arms are checked
on every platform.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest
from shield_support import need, seatbelt_here

from refactory_dsh import run_confine, seatbelt, workers, workspace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SCRIPT = Path(run_confine.__file__).with_name("run_shield.sh")
OPT_OUT = workspace.UNCONFINED_OPT_IN
MARK = "sbx-placeholder-" + "not-a-key"

#: Tries an access per argument (``read:``, ``list:``, ``write:``, ``connect:`` a unix
#: socket, ``tcp:host:port``, ``tcp6:host:port``) and prints, as JSON, ``ok`` or the error
#: it got.
_PROBE = r'''
import errno, json, os, socket, sys
out = {}
for spec in sys.argv[1:]:
    kind, _, path = spec.partition(":")
    try:
        if kind == "read":
            open(path).read(1)
        elif kind == "list":
            os.listdir(path)
        elif kind == "write":
            with open(path, "w") as handle:
                handle.write("x")
        elif kind == "connect":
            client = socket.socket(socket.AF_UNIX)
            client.settimeout(3)
            client.connect(path)
            client.close()
        elif kind in ("tcp", "tcp6"):
            host, _, port = path.rpartition(":")
            client = socket.socket(socket.AF_INET6 if kind == "tcp6" else socket.AF_INET)
            client.settimeout(1)
            client.connect((host, int(port)))
            client.close()
        out[spec] = "ok"
    except OSError as exc:
        out[spec] = errno.errorcode.get(exc.errno, "") if exc.errno else type(exc).__name__
print(json.dumps(out))
'''


@pytest.fixture
def seatbelt_applies() -> None:
    """A Seatbelt profile applies here, or the test skips (fails where CI requires it)."""
    need(*seatbelt_here())


@pytest.fixture
def short() -> Path:
    """A folder with a short path, where a unix socket's path fits (macOS takes 104
    bytes; pytest's own folders are deeper): under the shared /tmp, removed afterwards."""
    folder = Path(tempfile.mkdtemp(dir="/tmp", prefix="rfs-t")).resolve()
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """A stand-in for the person's home with keys in the places tools keep them: an ssh
    key, a netrc, an AWS folder kept behind a link, and a keychain folder."""
    found = tmp_path / "home"
    (found / ".ssh").mkdir(parents=True)
    (found / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n")
    (found / ".netrc").write_text("machine x login y password z\n")
    aws = tmp_path / "aws-real"
    aws.mkdir()
    (aws / "credentials").write_text("[default]\naws_secret_access_key = z\n")
    (found / ".aws").symlink_to(aws)
    (found / "Library" / "Keychains").mkdir(parents=True)
    (found / "Library" / "Keychains" / "login.keychain-db").write_text("keychain\n")
    monkeypatch.setenv("HOME", str(found))
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME", run_confine.NETWORK_ENV):
        monkeypatch.delenv(name, raising=False)
    return found


def _built_run(folder: Path, *, network: bool = False) -> run_confine.Confinement:
    run = folder / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN, network=network)
    return run_confine.find(run)


def _env(**extra: str) -> dict[str, str]:
    """What DSH starts the runner with: this process's PATH and HOME, and ``extra``."""
    return {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **extra}


def _argv(runner: tuple[str, ...], work: Path, command: list[str]) -> list[str]:
    """The runner as DSH's local sandbox provider starts it: its profile arguments, the
    folder to write last, ``--`` and the command."""
    return [*runner, "--ro-bind", "/", "/", "--dev", "/dev", "--bind", str(work), str(work), "--", *command]


def _run(runner: tuple[str, ...], work: Path, command: list[str], env: dict[str, str],
         timeout: int = 120, leader: bool = False) -> subprocess.CompletedProcess:
    """`_argv`, run in that folder; ``leader`` starts it leading a process group of its
    own, as DSH does."""
    return subprocess.run(_argv(runner, work, command), cwd=str(work), env=env, capture_output=True,
                          text=True, timeout=timeout, stdin=subprocess.DEVNULL, start_new_session=leader)


def _gone(pid: int) -> list[str]:
    """What ``ps`` says of ``pid``, asked a few times (nothing, or a zombie, once it ended)."""
    return [subprocess.run(["/bin/ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                           text=True).stdout.strip() for _ in range(20)]


def _probe(tmp_path: Path, runner: tuple[str, ...], work: Path, env: dict[str, str],
           *specs: str) -> dict[str, str]:
    script = tmp_path / "probe.py"
    script.write_text(_PROBE)
    done = _run(runner, work, [sys.executable, "-I", str(script), *specs], env)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _listening(path: Path) -> socket.socket:
    path.parent.mkdir(parents=True, exist_ok=True)
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    server.listen(8)
    return server


def _cover_line(profile: str) -> str:
    [line] = [line for line in profile.splitlines() if line.startswith("(deny file-read* file-write*")]
    return line


# ── under real sandbox-exec ───────────────────────────────────────────────────

def test_seatbelt_arm_cannot_read_a_key_file_or_a_key_folder(tmp_path, home, seatbelt_applies):
    """[S1] A built mode's agent's command reads none of the person's keys: a key file, a
    key folder (listed or read), and a key folder kept behind a link, by the link's name
    and by where it leads; the keychain files too. Its own run reads as before.

    Mutation: drop the cover rule from `seatbelt.shield_profile` → every key reads."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    (confinement.run / "mine.txt").write_text("x")
    seen = _probe(tmp_path, runner, confinement.run, _env(),
                  f"read:{home / '.ssh' / 'id_ed25519'}", f"list:{home / '.ssh'}",
                  f"read:{home / '.netrc'}", f"read:{home / '.aws' / 'credentials'}",
                  f"read:{tmp_path / 'aws-real' / 'credentials'}",
                  f"read:{home / 'Library' / 'Keychains' / 'login.keychain-db'}",
                  f"read:{confinement.run / 'mine.txt'}")
    assert seen.pop(f"read:{confinement.run / 'mine.txt'}") == "ok"
    assert set(seen.values()) == {"EPERM"}, seen


def test_seatbelt_arm_drops_credential_and_named_key_variables(tmp_path, home, seatbelt_applies):
    """[S2] Credential variables are dropped by the same rule as on Linux: a token, a URL
    with a password in it, and a key variable named to the shield (``!NAME``, a
    provider's own) are gone; a granted name and a plain one stay. A name that is no shell
    identifier (``A[1]``), which macOS's bash 3.2 lists but cannot read or unset, neither
    stops the rule (a token that sorts after it is still gone) nor keeps a credential one
    (``X_TOKEN[1]``) in: the runner starts the command without it.

    Mutation: skip the unset of `dropped` in the seatbelt arm → HF_TOKEN reaches it; read
    ``${!name}`` of every name again → ``ZZ_TOKEN`` reaches it."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run,
                                     granted=("SLACK_TOKEN",), drop=("MYGW",))
    assert runner is not None, why
    env = _env(HF_TOKEN=MARK, DATABASE_URL=f"postgres://admin:{MARK}@db/prod", MYGW=MARK,
               SLACK_TOKEN="granted-value", PLAIN_SETTING="plain",
               **{"A[1]": "x", "X_TOKEN[1]": MARK, "ZZ_TOKEN": MARK})
    done = _run(runner, confinement.run, ["/usr/bin/env"], env)
    assert done.returncode == 0, done.stderr
    assert "unbound variable" not in done.stderr, done.stderr
    names = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    assert MARK not in done.stdout, done.stdout
    assert {"HF_TOKEN", "DATABASE_URL", "MYGW", "X_TOKEN[1]", "ZZ_TOKEN"}.isdisjoint(names)
    assert names["SLACK_TOKEN"] == "granted-value" and names["PLAIN_SETTING"] == "plain"


def test_seatbelt_arm_reaches_no_ssh_agent_or_docker_socket_outside_the_run(
        tmp_path, home, short, monkeypatch, seatbelt_applies):
    """[S3] Unix sockets outside the run are unreachable: an ssh-agent listening where
    launchd puts it (``/private/tmp/com.apple.launchd.*/Listeners``, named by
    SSH_AUTH_SOCK), Docker Desktop's ``~/.docker/run/docker.sock``, and one reached
    through a link in the run. One in the run and one in its temporary folder answer.

    Mutation: allow ``network*`` instead of denying it → the agent and docker answer."""
    agent = Path(f"/private/tmp/com.apple.launchd.rfs{uuid.uuid4().hex[:8]}") / "Listeners"
    docker = short / "home" / ".docker" / "run" / "docker.sock"
    monkeypatch.setenv("HOME", str(short / "home"))
    monkeypatch.setenv("SSH_AUTH_SOCK", str(agent))
    confinement = _built_run(short)
    inside, there = confinement.run / "s.sock", run_confine.agent_tmp(confinement.run) / "t.sock"
    servers = [_listening(path) for path in (agent, docker, inside, there)]
    (confinement.run / "agent-link").symlink_to(agent)
    try:
        runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
        assert runner is not None, why
        seen = _probe(tmp_path, runner, confinement.run, _env(TMPDIR=str(there.parent)),
                      f"connect:{agent}", f"connect:{docker}", f"connect:{confinement.run / 'agent-link'}",
                      f"connect:{inside}", f"connect:{there}")
    finally:
        for server in servers:
            server.close()
        shutil.rmtree(agent.parent, ignore_errors=True)
    assert seen == {f"connect:{agent}": "EPERM", f"connect:{docker}": "EPERM",
                    f"connect:{confinement.run / 'agent-link'}": "EPERM",
                    f"connect:{inside}": "ok", f"connect:{there}": "ok"}, seen


def test_seatbelt_arm_writes_only_the_run_and_declared_writes_not_private_tmp(
        tmp_path, home, seatbelt_applies):
    """[S4] A command writes its run and the folders it was given, and nothing else: not
    the shared /tmp (/private/tmp), not the person's home, not the run's own records.

    Mutation: drop ``(deny file-write*)`` from the profile → every write lands."""
    confinement = _built_run(tmp_path)
    declared = tmp_path / "declared"
    declared.mkdir()
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run,
                                     writes=(str(declared),))
    assert runner is not None, why
    shared = Path("/private/tmp") / f"rfs-s4-{uuid.uuid4().hex}"
    try:
        seen = _probe(tmp_path, runner, confinement.run, _env(),
                      f"write:{confinement.run / 'out.txt'}", f"write:{declared / 'x'}",
                      f"write:{shared}", f"write:{home / '.profile'}",
                      f"write:{confinement.run / '.refactory' / 'confine.json'}",
                      f"write:{tmp_path / 'beside-the-run'}")
    finally:
        shared.unlink(missing_ok=True)
    assert seen == {f"write:{confinement.run / 'out.txt'}": "ok", f"write:{declared / 'x'}": "ok",
                    f"write:{shared}": "EPERM", f"write:{home / '.profile'}": "EPERM",
                    f"write:{confinement.run / '.refactory' / 'confine.json'}": "EPERM",
                    f"write:{tmp_path / 'beside-the-run'}": "EPERM"}, seen
    assert not shared.exists()


def test_seatbelt_arm_gives_package_code_a_fresh_temporary_folder_and_removes_it(
        tmp_path, home, short, seatbelt_applies):
    """[S5] Package code (its prefix sets REFACTORY_SHIELD_WRITES, as `code_shield`'s
    does) gets a short temporary folder of its own for each process: TMPDIR names it,
    ``tempfile`` and a unix socket there work, it is gone when the process ends, and the
    next process gets another one.

    Mutation: keep the run's TMPDIR for package code → the two processes share one."""
    confinement = _built_run(short)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run, keep_record=False)
    assert runner is not None, why
    code = ("import json, os, socket, tempfile\n"
            "made = tempfile.mkdtemp()\n"
            "path = os.path.join(made, 's')\n"
            "server = socket.socket(socket.AF_UNIX); server.bind(path); server.listen(1)\n"
            "client = socket.socket(socket.AF_UNIX); client.connect(path)\n"
            "print(json.dumps({'tmp': os.environ['TMPDIR'], 'made': made}))\n")
    env = _env(TMPDIR=str(run_confine.agent_tmp(confinement.run)),
               **{run_confine.SHIELD_READS_ENV: "", run_confine.SHIELD_WRITES_ENV: ""})
    seen = []
    for _ in range(2):
        done = _run(runner, confinement.run, [sys.executable, "-I", "-c", code], env)
        assert done.returncode == 0, done.stderr[-3000:]
        seen.append(json.loads(done.stdout.strip().splitlines()[-1]))
    for found in seen:
        assert found["tmp"].startswith("/private/tmp/rfs.") and len(found["tmp"]) < 40, found
        assert found["made"].startswith(found["tmp"] + "/")
        assert not Path(found["tmp"]).exists(), "its temporary folder outlived it"
    assert seen[0]["tmp"] != seen[1]["tmp"]


def test_seatbelt_arm_network_off_without_network_and_no_loopback_with_it(
        tmp_path, home, seatbelt_applies):
    """[S6] Without NETWORK nothing is reachable; with it (the package declares it, or the
    run passes --network) outbound IP is, but never the host's own loopback, over IPv4
    (127.0.0.1) or IPv6 (``::1``).

    Mutation: drop the ``ip4 "localhost"`` deny → the IPv4 listener answers with NETWORK."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    loopback = f"tcp:127.0.0.1:{listener.getsockname()[1]}"
    try:
        listener6 = socket.socket(socket.AF_INET6)
        listener6.bind(("::1", 0))
    except OSError as exc:
        listener.close()
        pytest.skip(f"this machine has no IPv6 loopback to listen on: {exc}")
    listener6.listen(8)
    loopback6 = f"tcp6:::1:{listener6.getsockname()[1]}"
    far = "tcp:192.0.2.1:9"  # TEST-NET-1: never answers, but is not refused by the profile
    try:
        seen = {}
        for network in (False, True):
            confinement = _built_run(tmp_path / str(network), network=network)
            runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
            assert runner is not None and runner[9] == ("outbound" if network else "none"), why
            seen[network] = _probe(tmp_path, runner, confinement.run, _env(), loopback, loopback6, far)
    finally:
        listener.close()
        listener6.close()
    assert seen[False] == {loopback: "EPERM", loopback6: "EPERM", far: "EPERM"}, seen
    assert seen[True][loopback] == "EPERM" and seen[True][loopback6] == "EPERM", seen
    assert seen[True][far] != "EPERM", seen


def test_seatbelt_arm_cannot_read_another_processes_environment_or_signal_it(
        tmp_path, home, seatbelt_applies):
    """[S7] macOS has no PID namespace: a command could read the environment another
    process was started with (KERN_PROCARGS2, what ``ps -E`` shows) -- a process outside
    the shield that holds the key the shield drops, and the shield's own runner, started
    with it too -- and signal them. Neither works. The read is measured directly
    (``sysctl``), and the same probe outside the shield reads the key, so a probe that
    cannot run is never taken for a pass.

    Mutation: drop the process-info and procargs rules from the profile → the key reads."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    script = tmp_path / "procargs.py"
    script.write_text("import ctypes, json, os, signal, sys\n"
                      "libc = ctypes.CDLL(None, use_errno=True)\n"
                      "out = {}\n"
                      "for name, pid in (('holder', int(sys.argv[1])), ('runner', os.getppid())):\n"
                      "    mib = (ctypes.c_int * 3)(1, 49, pid)\n"  # CTL_KERN, KERN_PROCARGS2
                      "    size = ctypes.c_size_t(1 << 20); buf = ctypes.create_string_buffer(1 << 20)\n"
                      "    got = libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0)\n"
                      "    read = got == 0 and size.value > 0\n"
                      f"    key = read and {MARK!r}.encode() in buf.raw[:size.value]\n"
                      "    try:\n"
                      "        os.kill(pid, signal.SIGCONT); signalled = 'yes'\n"  # harmless if it lands;
                      # by name: 18 is SIGCONT on Linux but SIGTSTP on macOS, which stopped the
                      # probe's own parent (the test process) when it ran outside the shield
                      "    except OSError as exc:\n"
                      "        signalled = exc.errno\n"
                      "    out[name] = {'read': read, 'key': key, 'signalled': signalled}\n"
                      "print(json.dumps(out))\n")
    holder = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
                              env=_env(SBX_SERVICE_TOKEN=MARK))
    try:
        # Outside the shield the probe reads the holder's key: it measures what it says.
        free = subprocess.run([sys.executable, "-I", str(script), str(holder.pid)], capture_output=True,
                              text=True, timeout=60, env=_env(SBX_SERVICE_TOKEN=MARK))
        assert free.returncode == 0, free.stderr[-3000:]
        assert json.loads(free.stdout.strip().splitlines()[-1])["holder"]["key"] is True, free.stdout
        done = _run(runner, confinement.run, [sys.executable, "-I", str(script), str(holder.pid)],
                    _env(SBX_SERVICE_TOKEN=MARK))
    finally:
        holder.stdin.close()
        holder.wait(timeout=30)
    assert done.returncode == 0, done.stderr[-3000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen == {"holder": {"read": False, "key": False, "signalled": 1},
                    "runner": {"read": False, "key": False, "signalled": 1}}, seen


def test_seatbelt_cover_only_arm_covers_keys_and_keeps_dshs_write_set(
        tmp_path, home, short, monkeypatch, seatbelt_applies):
    """[S8] A hand-written mode's agent (`agent_cover`, ``asis``): its keys are covered,
    and it writes what DSH's own profile let it write -- its workspace, the shared /tmp
    and DSH's temporary folder -- and nothing else. Unix sockets are not its to reach:
    an ssh-agent's in the shared /tmp, another program's in DSH's temporary folder and a
    docker socket elsewhere (Colima's) are closed; one in its own folder, which TMPDIR
    names, answers, and so does one in its workspace.

    Mutation: open unix sockets in TMP for the cover-only arm → another program's socket
    in DSH's temporary folder answers."""
    place = short / "workspace"
    place.mkdir()
    dsh_tmp = short / "dsh-tmp"
    dsh_tmp.mkdir()
    agent = Path(f"/private/tmp/com.apple.launchd.rfs{uuid.uuid4().hex[:8]}") / "Listeners"
    beside = dsh_tmp / "app" / "SingletonSocket"
    colima = short / "colima" / "default" / "docker.sock"
    in_place = place / "w.sock"
    servers = [_listening(agent), _listening(beside), _listening(colima), _listening(in_place)]
    shared = Path("/private/tmp") / f"rfs-s8-{uuid.uuid4().hex}"
    script = tmp_path / "own_socket.py"
    script.write_text("import os, socket, tempfile\n"
                      "path = os.path.join(tempfile.gettempdir(), 's8.sock')\n"
                      "server = socket.socket(socket.AF_UNIX); server.bind(path); server.listen(1)\n"
                      "client = socket.socket(socket.AF_UNIX); client.connect(path)\n"
                      "print(os.path.dirname(path))\n")
    try:
        runner = run_confine.agent_cover({"worker_backend": "dsh"}, ROOT, place)
        assert runner is not None and runner[3] == "seatbelt" and runner[9] == "asis"
        env = _env(TMPDIR=str(dsh_tmp))
        seen = _probe(tmp_path, runner, place, env,
                      f"read:{home / '.ssh' / 'id_ed25519'}", f"read:{home / '.aws' / 'credentials'}",
                      f"write:{place / 'x'}", f"write:{shared}", f"write:{dsh_tmp / 'x'}",
                      f"write:{home / '.profile'}", f"write:{tmp_path / 'elsewhere'}",
                      f"connect:{agent}", f"connect:{beside}", f"connect:{colima}", f"connect:{in_place}")
        own = _run(runner, place, [sys.executable, "-I", str(script)], env)
    finally:
        for server in servers:
            server.close()
        shutil.rmtree(agent.parent, ignore_errors=True)
        shared.unlink(missing_ok=True)
    assert seen == {f"read:{home / '.ssh' / 'id_ed25519'}": "EPERM",
                    f"read:{home / '.aws' / 'credentials'}": "EPERM",
                    f"write:{place / 'x'}": "ok", f"write:{shared}": "ok", f"write:{dsh_tmp / 'x'}": "ok",
                    f"write:{home / '.profile'}": "EPERM", f"write:{tmp_path / 'elsewhere'}": "EPERM",
                    f"connect:{agent}": "EPERM", f"connect:{beside}": "EPERM",
                    f"connect:{colima}": "EPERM", f"connect:{in_place}": "ok"}, seen
    # Its own sockets (multiprocessing's, a test server's) work in the folder TMPDIR names,
    # which lies inside DSH's temporary folder.
    assert own.returncode == 0, own.stderr[-3000:]
    assert Path(own.stdout.strip()).parent == dsh_tmp


def test_seatbelt_arm_ends_leftover_background_processes(tmp_path, home, seatbelt_applies):
    """[S9] What a command leaves running in the background is stopped with it, as the
    Linux shield's PID namespace ends it, where the runner leads its process group (DSH
    starts it so).

    Mutation: drop the final ``kill -TERM -- "-$$"`` → the sleep outlives the command."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    done = _run(runner, confinement.run, ["/bin/sh", "-c", "sleep 300 >/dev/null 2>&1 & echo $!"], _env(),
                leader=True)
    assert done.returncode == 0, done.stderr
    left = int(done.stdout.split()[-1])
    states = _gone(left)
    if states[-1] and not states[-1].startswith("Z"):
        os.kill(left, signal.SIGKILL)
    assert not states[-1] or states[-1].startswith("Z"), f"the sleep is still running: {states}"


def test_seatbelt_arm_kills_a_leftover_that_ignores_term(tmp_path, home, seatbelt_applies):
    """[S22] A leftover that ignores TERM is not left running either: the runner follows
    its group's TERM with KILL after a grace, and still answers with the command's own
    exit code at once (the leftover holds a pipe the test reads, which reaches its end
    only when the leftover has ended).

    Mutation: drop the KILL after the grace → the leftover holds the pipe until the
    test gives up."""
    import select

    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    held = confinement.run / "held"
    os.mkfifo(held)
    reader = os.open(held, os.O_RDONLY | os.O_NONBLOCK)
    try:
        done = _run(runner, confinement.run,
                    ["/bin/sh", "-c", f"(trap '' TERM; : > ready; echo up; exec /bin/sleep 300) > '{held}' 2>/dev/null & "
                     "while [ ! -e ready ]; do :; done; exit 3"], _env(),
                    leader=True)
        said, ended = b"", False
        while select.select([reader], [], [], 20)[0]:
            chunk = os.read(reader, 64)
            if not chunk:
                ended = True
                break
            said += chunk
    finally:
        os.close(reader)
    assert done.returncode == 3, done.stderr
    assert said == b"up\n" and ended, f"the leftover that ignores TERM is still running ({said!r})"


def test_code_shield_prefix_confines_package_code_on_macos(tmp_path, home, monkeypatch, seatbelt_applies):
    """[S10] A built package's own code on macOS: `code_shield` gives the Seatbelt
    prefix, not "no shield": the run and its declared folder are writable, nothing else
    is, its keys are unreadable, and its network word follows its NETWORK.

    Mutation: restore the platform return in `code_shield` → no prefix on macOS."""
    workspace._sandbox_runner.cache_clear()
    declared = tmp_path / "declared"
    declared.mkdir()
    for network in (False, True):
        confinement = _built_run(tmp_path / str(network), network=network)
        prefix, why = run_confine.code_shield(confinement, writes=(declared,))
        assert prefix is not None, why
        assert prefix[prefix.index("refactory-shield") + 1] == "seatbelt"
        assert prefix[prefix.index("refactory-shield") + 7] == ("outbound" if network else "none")
    script = tmp_path / "probe.py"
    script.write_text(_PROBE)
    env = {**_env(), **{k: v for k, v in confinement.environment().items() if v is not None}}
    done = subprocess.run([*prefix, sys.executable, "-I", str(script),
                           f"write:{confinement.run / 'out'}", f"write:{declared / 'x'}",
                           f"write:{tmp_path / 'beside'}", f"read:{home / '.ssh' / 'id_ed25519'}"],
                          cwd=str(confinement.run), env=env, capture_output=True, text=True, timeout=120,
                          stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stderr[-3000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen == {f"write:{confinement.run / 'out'}": "ok", f"write:{declared / 'x'}": "ok",
                    f"write:{tmp_path / 'beside'}": "EPERM",
                    f"read:{home / '.ssh' / 'id_ed25519'}": "EPERM"}, seen


def test_seatbelt_agent_keeps_the_runs_temporary_folder_between_commands(tmp_path, home, seatbelt_applies):
    """[S17] A built mode's agent keeps the run's own temporary folder, as on Linux: TMPDIR
    is the one DSH hands it, what one command writes there the next reads, the shared
    /tmp is not writable, and the folder stays when the command ends.

    A bare ``mktemp -d``, which macOS's own makes in the account's shared temporary folder
    whatever TMPDIR says, makes it in TMPDIR instead (the runner's ``mktemp`` first on
    PATH), and that works.

    Mutation: give an agent's command a fresh folder → the second command finds nothing;
    leave the runner's ``mktemp`` off PATH → a bare ``mktemp -d`` is refused."""
    confinement = _built_run(tmp_path)
    tmp = run_confine.agent_environment(confinement.run)["TMPDIR"]
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    shared = Path("/private/tmp") / f"rfs-s17-{uuid.uuid4().hex}"
    first = _run(runner, confinement.run,
                 ["/bin/sh", "-c", f'echo "$TMPDIR"; echo kept > "$TMPDIR/note"; echo x > {shared} || echo refused'],
                 _env(TMPDIR=tmp))
    second = _run(runner, confinement.run, ["/bin/sh", "-c", 'cat "$TMPDIR/note"'], _env(TMPDIR=tmp))
    made = _run(runner, confinement.run, ["/bin/sh", "-c", 'd="$(mktemp -d)" && echo x > "$d/x" && echo "$d"'],
                _env(TMPDIR=tmp))
    shared.unlink(missing_ok=True)
    assert first.returncode == 0 and second.returncode == 0, first.stderr + second.stderr
    assert first.stdout.splitlines()[0] == tmp and first.stdout.splitlines()[-1] == "refused"
    assert second.stdout.strip() == "kept" and Path(tmp, "note").is_file()
    assert made.returncode == 0, made.stderr
    assert Path(made.stdout.strip()).parent == Path(tmp) and Path(made.stdout.strip(), "x").is_file(), made.stdout


def test_seatbelt_arms_cannot_touch_other_programs_entries_in_the_shared_temporary_folder(
        tmp_path, home, seatbelt_applies):
    """[S21] The account's shared temporary folder (``/private/var/folders/.../T``) holds
    what other, unconfined programs made there with a bare ``mktemp`` (``tmp.<random>``)
    and later read or run. Neither a built mode's agent's command nor package code may
    write it: not a file in such an entry, not a new file beside one, not a new
    ``tmp.<random>`` entry, and not the entry itself (removed or renamed).

    Mutation: allow ``tmp.*`` names in the account's temporary folder in the profile again
    → the other program's script is overwritten."""
    account = Path(os.confstr(65537) or "").resolve()
    other = Path(subprocess.run(["/usr/bin/mktemp", "-d"], capture_output=True, text=True,
                                check=True).stdout.strip()).resolve()
    try:
        assert other.parent == account, (other, account)
        (other / "run.sh").write_text("#!/bin/sh\necho mine\n")
        fresh = account / f"tmp.Rfs{uuid.uuid4().hex[:10]}"
        specs = [f"write:{other / 'run.sh'}", f"write:{other / 'beside'}", f"write:{fresh}"]
        rename = (f"import os\ntry:\n    os.rename({str(other)!r}, {str(other) + '-moved'!r}); print('ok')\n"
                  "except OSError as exc:\n    print(exc.errno)\n")
        confinement = _built_run(tmp_path / "agent")
        agent, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
        assert agent is not None, why
        seen = {"agent": _probe(tmp_path, agent, confinement.run, _env(), *specs)}
        moved = {"agent": _run(agent, confinement.run, [sys.executable, "-I", "-c", rename], _env()).stdout.strip()}
        workspace._sandbox_runner.cache_clear()
        package = _built_run(tmp_path / "package")
        prefix, why = run_confine.code_shield(package)
        assert prefix is not None, why
        env = {**_env(), **{k: v for k, v in package.environment().items() if v is not None}}
        script = tmp_path / "probe.py"
        for name, argv in (("package", [sys.executable, "-I", str(script), *specs]),
                           ("package-move", [sys.executable, "-I", "-c", rename])):
            done = subprocess.run([*prefix, *argv], cwd=str(package.run), env=env, capture_output=True,
                                  text=True, timeout=120, stdin=subprocess.DEVNULL)
            assert done.returncode == 0, done.stderr[-3000:]
            if name == "package":
                seen[name] = json.loads(done.stdout.strip().splitlines()[-1])
            else:
                moved["package"] = done.stdout.strip()
        assert (other / "run.sh").read_text() == "#!/bin/sh\necho mine\n"
        assert not (other / "beside").exists() and not fresh.exists()
    finally:
        shutil.rmtree(other, ignore_errors=True)
        shutil.rmtree(str(other) + "-moved", ignore_errors=True)
    assert seen == {arm: dict.fromkeys(specs, "EPERM") for arm in ("agent", "package")}, seen
    assert moved == {"agent": "1", "package": "1"}, moved


def test_seatbelt_cover_only_agent_can_write_tmp_and_os_tmpdir_and_run_uv_pytest(
        tmp_path, home, short, seatbelt_applies):
    """[S18] A design run's agent on macOS does not regress: under the cover-only arm, as
    `agent_cover` gives it for a hand-written mode's agent, its command still writes the
    shared /tmp and DSH's temporary folder (``os.tmpdir()``, outside its workspace: TMPDIR
    as DSH starts it), and the folder TMPDIR names inside it, and runs ``uv run pytest``
    in its worktree, with uv's cache where `workspace.cache_environment` puts it.

    Mutation: give the cover-only arm the built arm's write set → the /tmp write fails."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("this machine has no uv")
    main, place = short / "main", short / "ws"
    main.mkdir()
    (main / "pyproject.toml").write_text('[project]\nname = "s18"\nversion = "0"\n'
                                         'requires-python = ">=3.10"\ndependencies = ["pytest"]\n\n'
                                         '[tool.uv]\npackage = false\n')
    (main / "test_one.py").write_text("def test_one():\n    assert 1 + 1 == 2\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for step in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "one"], ["worktree", "add", "-q", str(place)]):
        subprocess.run([*git, *step], cwd=str(main), check=True, capture_output=True)
    dsh_tmp = short / "dsh-tmp"
    dsh_tmp.mkdir()
    runner = run_confine.agent_cover({"worker_backend": "dsh"}, ROOT, place)
    assert runner is not None and runner[9] == "asis"
    shared = f"/tmp/rfs-s18-{uuid.uuid4().hex}"
    caches = {name: value for name, value in workspace.cache_environment(place).items() if value}
    env = _env(TMPDIR=str(dsh_tmp), UV_PYTHON=sys.executable, UV_PYTHON_DOWNLOADS="never", **caches)
    try:
        done = _run(runner, place, ["/bin/sh", "-c",
                                    f'set -e; echo x > {shared}; echo x > {dsh_tmp / "s18"}; '
                                    'echo x > "$TMPDIR/s18-own"; '
                                    f'"{uv}" run -q pytest -q -p no:cacheprovider'], env, timeout=600)
    finally:
        Path(shared).unlink(missing_ok=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    assert "1 passed" in done.stdout and (dsh_tmp / "s18").is_file()
    assert [path.parent.parent for path in dsh_tmp.glob("*/s18-own")] == [dsh_tmp]


def test_seatbelt_arm_cannot_read_a_dsh_home(tmp_path, home, monkeypatch, seatbelt_applies):
    """[S19] Every DSH home is unreadable to an agent's shell, as on Linux (where it reads
    empty): ``~/.dsh``, the home the run uses (``DSH_HOME`` wherever it is) and the model
    home (``REFACTORY_MODEL_DSH_HOME``) -- for a built mode's agent (`shield`, from this
    process's environment) and for a hand-written mode's (`agent_cover`, the homes the
    call uses).

    Mutation: drop DSH_HOME from `_named_by_environment` → the run's DSH home lists."""
    homes = {"home": home / ".dsh", "run": tmp_path / "x" / "dsh-home", "model": tmp_path / "y" / "model-home"}
    for found in homes.values():
        (found / "profiles" / "graph").mkdir(parents=True)
        (found / ".credentials.yaml").write_text("version: 1\nrefs: {}\n")
    monkeypatch.setenv("DSH_HOME", str(homes["run"]))
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(homes["model"]))
    confinement = _built_run(tmp_path)
    built, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert built is not None, why
    place = tmp_path / "workspace"
    place.mkdir()
    cover = run_confine.agent_cover({"worker_backend": "dsh"}, ROOT, place, dsh_home=homes["run"])
    specs = [f"{kind}:{path}" for found in homes.values()
             for kind, path in (("list", found / "profiles"), ("read", found / ".credentials.yaml"))]
    for runner, work in ((built, confinement.run), (cover, place)):
        seen = _probe(tmp_path, runner, work, _env(), *specs)
        assert set(seen.values()) == {"EPERM"}, seen


def test_seatbelt_arms_cannot_read_a_key_file_with_a_colon_in_its_name(
        tmp_path, home, monkeypatch, seatbelt_applies):
    """[S22] A key file whose name has a ``:`` in it (``~/.a:token``, named like a key by
    `CREDENTIAL_PATTERNS`) cannot travel in the runner's colon-separated cover, but the
    Seatbelt profile names it: neither a built mode's agent's command (`shield`) nor a
    built package's code (`code_shield`) reads it.

    Mutation: build the Seatbelt cover from the colon-free list again (no ``colons`` in
    `shield`'s `_credential_paths` call) → both read the key."""
    key = home / ".a:token"
    key.write_text(MARK + "\n")
    confinement = _built_run(tmp_path / "agent")
    agent, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert agent is not None, why
    seen = {"agent": _probe(tmp_path, agent, confinement.run, _env(), f"read:{key}")}
    workspace._sandbox_runner.cache_clear()
    package = _built_run(tmp_path / "package")
    prefix, why = run_confine.code_shield(package)
    assert prefix is not None, why
    script = tmp_path / "probe.py"
    env = {**_env(), **{k: v for k, v in package.environment().items() if v is not None}}
    done = subprocess.run([*prefix, sys.executable, "-I", str(script), f"read:{key}"], cwd=str(package.run),
                          env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stderr[-3000:]
    seen["package"] = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen == {"agent": {f"read:{key}": "EPERM"}, "package": {f"read:{key}": "EPERM"}}, seen


def test_seatbelt_arm_reads_no_key_by_another_name_or_through_a_launcher(tmp_path, home, seatbelt_applies):
    """[S25] A covered key cannot be read by another name for it: its name in another case
    (the data volume is case-insensitive), its path through the data volume's own name
    (``/System/Volumes/Data``, a firmlink) or a hard link the command makes to it. Nor
    through a program macOS starts outside the profile on the command's behalf: a launchd
    job (``launchctl submit``) or LaunchServices and Apple events (``open``, ``osascript``),
    whose mach services, looked up by name, answer outside the shield and are refused
    inside it; opening a ``.command`` file, which Terminal would run with your access, is
    refused. ``open -R`` exits 0 whether or not the reveal is refused, so the services are
    measured rather than its exit code.

    Mutation: drop `_any_name` from the cover → the key reads in another case or through
    the data volume; drop ``file-link`` → the hard link is made and reads; drop
    `seatbelt.LAUNCHERS_CLOSED` → ``launchctl submit`` is taken; drop its
    ``(deny mach-lookup ...)`` rule → each `seatbelt.LAUNCH_SERVICES` lookup is answered
    under the shield."""
    key = home / ".netrc"
    real = os.path.realpath(key)
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    specs = [f"read:{real}"]
    other_case = home / ".NETRC"
    if other_case.exists():  # a case-insensitive volume, as macOS's is by default
        specs.append(f"read:{other_case}")
    data = seatbelt.DATA_VOLUME + real
    if os.path.exists(data):
        specs.append(f"read:{data}")
    seen = _probe(tmp_path, runner, confinement.run, _env(), *specs)
    assert seen == dict.fromkeys(specs, "EPERM"), seen
    linked = confinement.run / "linked"
    made = _run(runner, confinement.run, [sys.executable, "-I", "-c",
                                          "import os, sys\ntry:\n    os.link(sys.argv[1], sys.argv[2]); print('made')\n"
                                          "except OSError as exc:\n    print(exc.errno)\n"
                                          "try:\n    print(open(sys.argv[2]).read())\nexcept OSError as exc:\n"
                                          "    print('unread', exc.errno)\n", str(key), str(linked)], _env())
    assert made.returncode == 0, made.stderr
    assert "password" not in made.stdout and "made" not in made.stdout, made.stdout
    label = f"rfs.s25.{uuid.uuid4().hex[:10]}"
    leak = confinement.run / "leak"
    try:
        submitted = _run(runner, confinement.run, ["/bin/launchctl", "submit", "-l", label, "--",
                                                   "/bin/sh", "-c", f"cat '{key}' > '{leak}'"], _env())
        lookup = tmp_path / "lookup.py"
        lookup.write_text("import ctypes, json, sys\n"
                          "libc = ctypes.CDLL(None)\n"
                          "port = ctypes.c_uint.in_dll(libc, 'bootstrap_port').value\n"
                          "out = {}\n"
                          "for name in sys.argv[1:]:\n"
                          "    got = ctypes.c_uint(0)\n"
                          "    out[name] = libc.bootstrap_look_up(port, name.encode(), ctypes.byref(got))\n"
                          "print(json.dumps(out))\n")
        # Outside the shield every service answers: the lookup measures what it says.
        free = subprocess.run([sys.executable, "-I", str(lookup), *seatbelt.LAUNCH_SERVICES],
                              capture_output=True, text=True, timeout=60, env=_env())
        looked_up = _run(runner, confinement.run, [sys.executable, "-I", str(lookup), *seatbelt.LAUNCH_SERVICES],
                         _env())
        # Harmless were it run: it only says so in the run.
        script = confinement.run / "s25.command"
        script.write_text(f"#!/bin/sh\necho ran > '{confinement.run / 'ran'}'\n")
        script.chmod(0o755)
        commanded = _run(runner, confinement.run, ["/usr/bin/open", "-g", "-j", str(script)], _env())
    finally:
        subprocess.run(["/bin/launchctl", "remove", label], capture_output=True)
    assert submitted.returncode != 0, (submitted.stdout, submitted.stderr)
    assert free.returncode == 0, free.stderr[-3000:]
    answered = json.loads(free.stdout.strip().splitlines()[-1])
    assert answered == dict.fromkeys(seatbelt.LAUNCH_SERVICES, 0), answered
    assert looked_up.returncode == 0, looked_up.stderr[-3000:]
    refused = json.loads(looked_up.stdout.strip().splitlines()[-1])
    assert set(refused) == set(seatbelt.LAUNCH_SERVICES) and 0 not in refused.values(), refused
    assert commanded.returncode != 0, (commanded.stdout, commanded.stderr)
    assert not leak.exists()


def test_seatbelt_arm_is_stopped_with_the_group_dsh_stops(tmp_path, home, seatbelt_applies):
    """[S20] DSH ends a command by signalling the runner's process group (TERM, then KILL
    after its grace): the command, which ignores TERM here, is in that group and ends with
    it, never left running where DSH no longer looks.

    Mutation: start the command in a process group of its own (``set -m``) → it survives."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    proc = subprocess.Popen(_argv(runner, confinement.run,
                                  ["/bin/sh", "-c", "trap '' TERM; echo $$; while :; do sleep 1; done"]),
                            cwd=str(confinement.run), env=_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        command = int(proc.stdout.readline())
        os.killpg(proc.pid, signal.SIGTERM)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        states = _gone(command)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if states[-1] and not states[-1].startswith("Z"):
        os.kill(command, signal.SIGKILL)
    assert not states[-1] or states[-1].startswith("Z"), f"the command outlived its group: {states}"


def test_seatbelt_arm_passes_on_a_signal_that_ended_the_command(tmp_path, home, seatbelt_applies):
    """[S23] A command ended by a signal (a CPU limit's XCPU, a KILL when memory runs out)
    ends the runner by the same signal, as the Linux arms' chain of execs does: what
    started it reads a signal death (a negative return code), not an exit code of 128 and
    more, and an ordinary exit code stays one.

    Mutation: end the arm with ``exit "$rc"`` alone -> the code reads 152 and 137."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    for command, expected in ((["/bin/sh", "-c", "kill -XCPU $$"], -signal.SIGXCPU),
                              (["/bin/sh", "-c", "kill -KILL $$"], -signal.SIGKILL),
                              (["/bin/sh", "-c", "exit 3"], 3)):
        done = _run(runner, confinement.run, command, _env(), leader=True)
        assert done.returncode == expected, (command, done.returncode, done.stderr)


def test_seatbelt_arm_ends_a_command_that_ignores_term_when_its_runner_is_stopped(
        tmp_path, home, seatbelt_applies):
    """[S24] TERM to the runner alone (a caller's shutdown, which then waits for it) ends a
    command that ignores TERM too: the runner follows it with KILL after a grace and
    answers, so the caller never has to kill the runner and leave the command running.

    Mutation: pass TERM on without the KILL after it -> the runner waits on the command,
    which outlives the test's wait."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    proc = subprocess.Popen(_argv(runner, confinement.run,
                                  ["/bin/sh", "-c", "trap '' TERM; echo $$; while :; do sleep 1; done"]),
                            cwd=str(confinement.run), env=_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
    command = int(proc.stdout.readline())
    try:
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
        states = _gone(command)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if states[-1] and not states[-1].startswith("Z"):
        os.kill(command, signal.SIGKILL)
    assert not states[-1] or states[-1].startswith("Z"), f"the command outlived its runner: {states}"


def test_seatbelt_arm_ends_the_command_when_its_starter_is_killed(tmp_path, home, seatbelt_applies):
    """[S25] As bubblewrap's ``--die-with-parent``: the runner leads a process group of its
    own, which a KILL of its starter's group does not reach, so when its starter is gone
    the command is stopped (here one that ignores TERM).

    Mutation: drop the runner's watch on its starter -> the command keeps running."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    argv = _argv(runner, confinement.run, ["/bin/sh", "-c", "trap '' TERM; echo $$; while :; do sleep 1; done"])
    starter = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys, time\n"
         "child = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,"
         " start_new_session=True)\n"
         "print(child.stdout.readline().decode().strip(), flush=True)\n"
         "time.sleep(300)\n", *argv],
        cwd=str(confinement.run), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL)
    command = int(starter.stdout.readline())
    try:
        starter.kill()
        starter.wait(timeout=10)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and subprocess.run(
                ["/bin/ps", "-o", "stat=", "-p", str(command)], capture_output=True, text=True).stdout.strip():
            time.sleep(0.2)
        states = _gone(command)
    finally:
        if starter.poll() is None:
            starter.kill()
    if states[-1] and not states[-1].startswith("Z"):
        os.kill(command, signal.SIGKILL)
    assert not states[-1] or states[-1].startswith("Z"), f"the command outlived its starter: {states}"


# ── on any platform ───────────────────────────────────────────────────────────

def test_shield_profile_denies_every_credential_path_and_its_realpath(tmp_path, home):
    """[S11] Every path the Linux shield covers (`_credential_paths`) is denied in the
    profile, by its name and by where it leads, and the keychain folder too; the runner
    keeps the other arms' eleven arguments. The cover-only arm writes the shared /tmp, as
    DSH's own profile let it; a built mode's agent does not, but writes the run's own
    temporary folder, and nothing in the account's shared temporary folder.

    Mutation: name only the given path, not its realpath → the AWS folder behind its
    link is readable; allow ``tmp.*`` names in the account's temporary folder again →
    the write rule names it."""
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    assert len(runner) == 11 and runner[2:4] == ("refactory-shield", "seatbelt")
    assert runner[4].startswith("(version 1)") and runner[9] == "none"
    cover = _cover_line(runner[4])
    for path in [*run_confine._credential_paths(), str(home / "Library" / "Keychains")]:
        real = os.path.realpath(path)
        assert (f'(subpath "{real}")' in cover) or (f'(literal "{real}")' in cover), path
        if real != path:
            assert f'(literal "{path}")' in cover, path
    assert f'(subpath "{tmp_path / "aws-real"}")' in cover
    tmp_rule = f'(subpath "{os.path.realpath("/tmp")}")'
    writes = [line for line in runner[4].splitlines() if line.startswith("(allow file-write*")]
    assert tmp_rule not in writes[0]
    assert f'(subpath "{os.path.realpath(run_confine.agent_tmp(confinement.run))}")' in writes[0]
    # Nothing in the account's shared temporary folder, where other programs keep what
    # they later read or run (macOS's own mktemp makes its untemplated names there): no
    # pattern of names in it, and not the folder.
    assert re.findall(r'\(regex #"[^"]*"\)', writes[0]) == ['(regex #"^/dev/fd/")'], writes[0]
    if sys.platform == "darwin":
        account = os.path.realpath(os.confstr(65537)).rstrip("/")
        assert f'(subpath "{account}")' not in writes[0], writes[0]
    only = run_confine.shield("seatbelt", ROOT, confinement, tmp_path / "place", cover_only=True)[0]
    assert only[9] == "asis" and only[8] == ""
    only_writes = [line for line in only[4].splitlines() if line.startswith("(allow file-write*")][0]
    assert tmp_rule in only_writes and re.findall(r'\(regex #"[^"]*"\)', only_writes) == ['(regex #"^/dev/fd/")']
    assert _cover_line(only[4]) == cover


def test_shield_profile_covers_a_key_path_with_a_colon_in_its_name(tmp_path, home):
    """[S23] A key file named with a ``:`` (``~/.a:token``) is in every Seatbelt arm's
    profile -- a built mode's agent, package code (its code shield's arguments) and the
    cover alone -- and in the agent's file tools' guard (`secret_paths`), though the
    colon-separated cover the script is handed cannot carry it and leaves it out. The
    other arms, which hand the cover over colon-separated, still leave it out of their
    list rather than split it into paths that are not there.

    Mutation: drop ``colons`` from `shield`'s `_credential_paths` call (or the ``:``
    filter back into `_seatbelt_shield`'s cover) → the profile does not name the key."""
    key = home / ".a:token"
    key.write_text(MARK + "\n")
    confinement = _built_run(tmp_path)
    place = tmp_path / "place"
    place.mkdir()
    arms = {"agent": run_confine.shield("seatbelt", ROOT, confinement, confinement.run),
            "package": run_confine.shield("seatbelt", None, confinement, confinement.run,
                                          keep_record=False, writes=(str(tmp_path / "declared"),)),
            "cover-only": run_confine.shield("seatbelt", ROOT, confinement, place, cover_only=True)}
    for arm, (runner, why) in arms.items():
        assert runner is not None, (arm, why)
        assert f'(literal "{key}")' in _cover_line(runner[4]), arm
        assert str(home / ".a") not in runner[7].split(":"), arm
    assert str(key) in run_confine.secret_paths(confinement.run)
    assert str(key) not in run_confine._credential_paths()
    assert str(key) in run_confine._credential_paths(colons=True)


def test_shield_profile_names_each_key_every_way_and_closes_the_launchers(tmp_path, home):
    """[S26] In every Seatbelt arm the cover also denies a hard link to a key, names each
    key in any case of its letters and through the data volume's own name, and launchd
    jobs, LaunchServices (by its mach service too) and Apple events are closed; with
    NETWORK the IPv4 and IPv6 loopbacks are closed by their own rules too. sandbox-exec takes the profile (on macOS: a profile it
    cannot compile fails before it is applied, wherever that is).

    Mutation: drop the any-case forms or `seatbelt.LAUNCHERS_CLOSED` from
    `seatbelt.shield_profile` → this fails."""
    confinement = _built_run(tmp_path, network=True)
    place = tmp_path / "place"
    place.mkdir()
    netrc = os.path.realpath(home / ".netrc")
    def spell(text: str) -> str:
        return "".join(f"[{ch.lower()}{ch.upper()}]" if ch.isascii() and ch.isalpha()
                       else "\\" + ch if ch in ".+()" else ch for ch in text)

    spelled = spell(netrc)
    for cover_only in (False, True):
        runner, why = run_confine.shield("seatbelt", ROOT, confinement, place if cover_only else confinement.run,
                                         cover_only=cover_only)
        assert runner is not None, why
        line = _cover_line(runner[4])
        assert line.startswith("(deny file-read* file-write* file-link network-outbound "), line
        assert f'(regex #"^({spell("/System/Volumes/Data")})?{spelled}$")' in line, line
        assert seatbelt.LAUNCHERS_CLOSED in runner[4] + "\n"
        if not cover_only:
            assert '(deny network-outbound (remote ip6 "localhost:*"))' in runner[4]
            assert '(deny network-outbound (remote ip4 "localhost:*"))' in runner[4]
        assert '(global-name "com.apple.coreservices.launchservicesd")' in runner[4]
        if sys.platform == "darwin" and os.access(seatbelt.SANDBOX_EXEC, os.X_OK):
            done = subprocess.run([seatbelt.SANDBOX_EXEC, "-D", f"WORK={tmp_path}", "-D", f"TMP={tmp_path}",
                                   "-D", f"SOCKETS={tmp_path}", "-p", runner[4], "/usr/bin/true"],
                                  capture_output=True, text=True, timeout=30)
            assert done.returncode == 0 or "sandbox_apply" in done.stderr, done.stderr


def test_shield_profile_refuses_a_path_it_cannot_quote(tmp_path, home, monkeypatch):
    """[S12] A key path a profile cannot name (a quote in it) refuses the shield, with the
    reason: no key is ever left out of the cover.

    Mutation: skip the paths `seatbelt.sbpl` refuses → a runner with that key readable;
    tell every macOS refusal to leave another sandbox → the advice here is wrong."""
    odd = tmp_path / 'keys "here"'
    odd.mkdir()
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run, also_cover=(odd,))
    assert runner is None and "cannot name the path" in why and str(odd) in why
    # A hand-written mode's agent whose DSH home is such a path is refused, told what helps.
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("seatbelt", ""))
    place = tmp_path / "workspace"
    place.mkdir()
    with pytest.raises(run_confine.ConfinementRefused) as refused:
        run_confine.agent_cover({"worker_backend": "dsh"}, ROOT, place, dsh_home=odd)
    text = str(refused.value)
    assert "cannot name the path" in text and "=".join(OPT_OUT) in text
    if sys.platform == "darwin":
        assert "move or rename it" in text and "another sandbox" not in text


def test_a_profile_that_will_not_apply_is_a_shield_failure(tmp_path, home):
    """[S13] A profile sandbox-exec will not take ends the command with sandbox-exec's own
    words, which DSH is told are the runner's failure, not the command's.

    Mutation: hand DSH only ``refactory-shield:`` for a Seatbelt runner → the failure is
    read as the command's own."""
    if sys.platform != "darwin":
        pytest.skip("sandbox-exec is macOS's")
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    broken = (*runner[:4], "(version 1)\n(allow no-such-operation)\n", *runner[5:])
    done = _run(broken, confinement.run, ["/usr/bin/true"], _env())
    assert done.returncode != 0 and "sandbox-exec: " in done.stderr, done.stderr
    patch = tmp_path / "patch.json"
    workers.write_patch(patch, ROOT, {"worker_backend": "dsh"}, workspace_root=confinement.run,
                        run_shield=broken)
    [signatures] = [row["config"]["runnerFailureSignatures"] for row in json.loads(patch.read_text())
                    if row.get("id") == "sandbox"]
    assert any(signature in done.stderr for signature in signatures), signatures
    assert run_confine.SHIELD_FAILURE in signatures


def test_a_denial_under_seatbelt_is_read_as_the_sandboxs(tmp_path, home):
    """[S24] What Seatbelt denies a command says "Operation not permitted", which DSH's
    sandbox provider does not read as a denial under a runner of refactory's own (it reads
    bubblewrap's and Landlock's words only). The sandbox row refactory writes for the
    Seatbelt arm (`workers.write_patch`) tells it (``runnerDenialSignatures``, refactory's
    patch of ``@deepseek-ai/dsh-sandbox-local``), so DSH still marks the command's failure
    as the sandbox's (``[sandbox: file access denied ...]``) and the run's fence records it.
    The rows of the Linux arms are as they were.

    The provider is the one DSH loads (resolved from its base, not the first copy in the
    virtual store), and one that drops the row's denial words -- the patch not applied -- is
    said aloud. On macOS the real Seatbelt refusal of ``touch /etc/x`` is matched too.

    Mutation: drop ``runnerDenialSignatures`` from the row in `workers.write_patch` → DSH
    does not read the denial."""
    node = shutil.which("node")
    if node is None or not (ROOT / "node_modules" / ".pnpm").is_dir():
        pytest.skip("DSH's sandbox provider needs Node and the installed workspace")
    confinement = _built_run(tmp_path)
    runner, why = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)
    assert runner is not None, why
    rows = {}
    for arm, shield in (("seatbelt", runner),
                        ("bwrap", ("/bin/bash", str(SCRIPT), "refactory-shield", "bwrap", "-", "1", "1", "", "",
                                   "none", ""))):
        patch = tmp_path / f"{arm}.json"
        workers.write_patch(patch, ROOT, {"worker_backend": "dsh"}, workspace_root=confinement.run,
                            run_shield=shield)
        [rows[arm]] = [row["config"] for row in json.loads(patch.read_text()) if row.get("id") == "sandbox"]
    assert "runnerDenialSignatures" not in rows["bwrap"], rows["bwrap"]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"run": str(confinement.run), "commands": ["touch /etc/x"],
                                   "config": rows["seatbelt"], "dry": True}))
    done = subprocess.run([node, str(HERE / "run_fence_test.mjs"), str(ROOT), str(request), "provider"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    [read] = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    said = "touch: /etc/x: Operation not permitted".lower()
    assert any(signature.lower() in said for signature in read["denialSignatures"]), read
    # DSH's own words for its runners stay, and the runner's failure is still its own.
    assert {"read-only file system", "permission denied"} <= set(read["denialSignatures"]), read
    assert not any(signature.lower() in said for signature in read["failureSignatures"]), read
    # And what Seatbelt really says, where it applies: the same command run through DSH's
    # provider under the real runner fails with words the row names.
    if sys.platform != "darwin":
        return
    need(*seatbelt_here())
    request.write_text(json.dumps({"run": str(confinement.run), "commands": ["touch /etc/x"],
                                   "config": rows["seatbelt"], "env": {"HOME": str(home)}}))
    done = subprocess.run([node, str(HERE / "run_fence_test.mjs"), str(ROOT), str(request), "provider"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    [ran] = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    assert ran["status"] != 0, ran
    assert any(signature.lower() in ran["stderr"].lower() for signature in read["denialSignatures"]), ran
    assert not any(signature.lower() in ran["stderr"].lower() for signature in read["failureSignatures"]), ran


def test_linux_arms_get_the_same_arguments_after_the_bash32_rewrite(tmp_path):
    """[S14] The Linux arms hand bubblewrap, unshare and the Landlock launcher the same
    arguments as before the script was rewritten for bash 3.2, on any platform: stand-ins
    for them print what they are given.

    Mutation: drop an ``--unsetenv`` or reorder ``--setenv`` in the bubblewrap arm → the
    arguments differ."""
    fake = tmp_path / "bin"
    fake.mkdir()
    out = tmp_path / "argv"
    for name in ("bwrap", "unshare", "landlock-run"):
        (fake / name).write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$SHIM_OUT"\nenv > "$SHIM_OUT.env"\n')
        (fake / name).chmod(0o755)
    plus = (tmp_path / "plus").resolve()
    root = plus / "run"
    root.mkdir(parents=True)
    keys = tmp_path / "keys"
    (keys / ".ssh").mkdir(parents=True)
    (keys / ".netrc").write_text("x")
    kept = tmp_path / "kept"
    kept.mkdir()
    written = tmp_path / "written"
    written.mkdir()
    real = os.path.realpath
    env = {"PATH": f"{fake}:/usr/bin:/bin", "SHIM_OUT": str(out), "TMPDIR": "/tmp/x", "UV_CACHE_DIR": "/c",
           "HF_TOKEN": "t", "MYKEY": "k", "KEEP_TOKEN": "k", "DATABASE_URL": "postgres://u:p@h/db"}
    cover = f"{keys / '.ssh'}:{keys / '.netrc'}"
    profile = ["--ro-bind", "/", "/", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", str(root), str(root)]

    def argv(kind: str, launcher: str, keep: str, network: str, extra_env: dict[str, str] | None = None) -> list[str]:
        done = subprocess.run(["/bin/bash", str(SCRIPT), "refactory-shield", kind, launcher, "501", "20", cover,
                               keep, network, "KEEP_TOKEN:!MYKEY", *profile, "--", "/bin/echo", "hi"],
                              env={**env, **(extra_env or {})}, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return out.read_text().splitlines()

    run_user = ["--tmpfs", "/run/user", "--bind", str(root), str(root)] if os.path.isdir("/run/user") else []
    assert argv("bwrap", "-", f"{kept}:+{plus}", "none") == [
        *profile, *run_user, "--ro-bind", str(plus), str(plus), "--bind", str(root), str(root),
        "--unshare-net", "--tmpfs", real(keys / ".ssh"), "--ro-bind", "/dev/null", real(keys / ".netrc"),
        "--ro-bind", real(kept), real(kept),
        "--unsetenv", "DATABASE_URL", "--unsetenv", "HF_TOKEN", "--unsetenv", "MYKEY",
        "--unsetenv", "REFACTORY_SHIELD_READS", "--unsetenv", "REFACTORY_SHIELD_WRITES",
        "--setenv", "TMPDIR", "/tmp/x", "--setenv", "UV_CACHE_DIR", "/c", "--", "/bin/echo", "hi"]
    # bubblewrap itself starts without what it drops (its environment shows in the command's).
    started = Path(f"{out}.env").read_text()
    assert "HF_TOKEN" not in started and "MYKEY" not in started and "KEEP_TOKEN=k" in started
    launcher = str(fake / "landlock-run")
    assert argv("landlock", launcher, str(kept), "none") == [
        "--user", "--map-root-user", "--mount", "--pid", "--fork", "--mount-proc", "--net", "--",
        "bash", str(SCRIPT), "refactory-shield-inner", launcher, "501", "20", cover, str(kept), "none",
        "KEEP_TOKEN:!MYKEY", str(root), "/bin/echo", "hi"]
    cover = ":"
    assert argv("landlock-restrict", launcher, "", "none", {run_confine.SHIELD_WRITES_ENV: str(written)}) == [
        "--rw", "/dev/null", "--rw", "/dev/shm", "--rw", str(root), "--rw", str(written),
        "--ro", "/", "--", "/bin/echo", "hi"]
    # The cover alone also writes the shared /tmp and every folder DSH's profile binds.
    assert argv("landlock-restrict", launcher, "", "asis") == [
        "--rw", "/dev/null", "--rw", "/dev/shm", "--rw", str(root), "--rw", "/tmp", "--rw", str(root),
        "--ro", "/", "--", "/bin/echo", "hi"]


def test_seatbelt_probe_refuses_with_the_reason_when_sandbox_exec_cannot_apply(tmp_path, home, monkeypatch):
    """[S15] Seatbelt cannot be applied inside another sandbox: the probe applies a real
    profile, so such a Mac is told so -- no runner, and a refusal that names why and the
    opt-out -- instead of every command failing. Where it applies, Seatbelt is the runner.

    Mutation: find sandbox-exec on PATH alone (the old check) → "seatbelt" here too."""
    if sys.platform != "darwin":
        pytest.skip("Seatbelt is macOS's")
    fake = tmp_path / "sandbox-exec"
    fake.write_text("#!/bin/sh\necho 'sandbox-exec: sandbox_apply: Operation not permitted' >&2\nexit 71\n")
    fake.chmod(0o755)
    monkeypatch.setattr(seatbelt, "SANDBOX_EXEC", str(fake))
    workspace._sandbox_runner.cache_clear()
    try:
        kind, why = workspace._sandbox_runner(str(ROOT))
        assert kind == "" and "sandbox_apply: Operation not permitted" in why, why
        with pytest.raises(run_confine.ConfinementRefused) as refused:
            run_confine.require_shield(_built_run(tmp_path))
        text = str(refused.value)
        assert "sandbox_apply: Operation not permitted" in text and "sandbox-exec" in text
        assert "=".join(OPT_OUT) in text and "bubblewrap" not in text
        fake.write_text("#!/bin/sh\nexit 0\n")
        workspace._sandbox_runner.cache_clear()
        assert workspace._sandbox_runner(str(ROOT)) == ("seatbelt", "")
    finally:
        workspace._sandbox_runner.cache_clear()


def test_shield_profile_network_words(tmp_path, home, monkeypatch):
    """[S16] The network each arm gets: none closes every socket but unix ones in the run;
    NETWORK (here --network) opens outbound IP and the name service, never the host's
    loopback, and binds nothing on IP; the cover-only arm adds no IP rule and closes every
    unix socket but in the folder it works in, its own socket folder and the run, and the
    name service: never DSH's temporary folder (``TMP``).

    Mutation: forget the ``localhost`` deny → NETWORK reaches the host's own services."""
    confinement = _built_run(tmp_path)
    none = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)[0]
    monkeypatch.setenv(run_confine.NETWORK_ENV, "1")
    outbound = run_confine.shield("seatbelt", ROOT, confinement, confinement.run)[0]
    asis = run_confine.shield("seatbelt", ROOT, confinement, tmp_path / "place", cover_only=True)[0]
    assert (none[9], outbound[9], asis[9]) == ("none", "outbound", "asis")
    assert "(deny network*)" in none[4] and "(remote ip)" not in none[4]
    lines = outbound[4].splitlines()
    assert lines.index("(allow network-outbound (remote ip))") < lines.index(
        '(deny network-outbound (remote ip "localhost:*"))')
    assert '(allow network-outbound (literal "/private/var/run/mDNSResponder"))' in lines
    assert not any("network-bind" in line and "remote ip" in line for line in lines)
    assert "(deny network*)" not in asis[4] and "(remote ip" not in asis[4]
    lines = asis[4].splitlines()
    assert lines.index("(deny network-outbound (remote unix-socket))") < lines.index(
        "(allow network-bind network-outbound (subpath (param \"WORK\")) (subpath (param \"SOCKETS\")) "
        f"(subpath \"{os.path.realpath(confinement.run)}\"))")
    assert not any("network" in line and '(param "TMP")' in line for line in lines)
    for profile in (none[4], outbound[4], asis[4]):
        assert profile.endswith(seatbelt.PROCESS_INFO_SELF + "(allow process-info* (target same-sandbox))\n"
                                "(deny signal)\n" + seatbelt.SIGNAL_SAME_SANDBOX)
