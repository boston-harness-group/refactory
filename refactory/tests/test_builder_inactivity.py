"""A builder's model session is stopped for inactivity, not for taking long.

The session limit of an agent node's model session is an inactivity limit: no model output
(the worker receipt the DSH observer rewrites) and no running tool command for N seconds.
A node's declared `timeout_s` stays as a hard maximum. The tests drive the real model
client against a scripted `dsh`, with test-only values: seconds where production has
600 s (inactivity) and 14400 s (hard maximum).
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from refactory_dsh import lowering, quiet_guard, workers
from refactory_dsh.design import BUILDER_RETRY, BUILDER_TIMEOUT_S, DesignMode
from refactory_dsh.model import (DEFAULT_BACKSTOP_S, DEFAULT_INACTIVITY_S, NODE_DISPATCH_OVERHEAD_S, CompletionTimeout,
                                 DeclaredTimeout, DshModelClient)
from refactory_dsh.node_retry import RETRY_EVENT, deliver, node_allowance_s

#: What the scripted session does, by the first word of its prompt.
FAKE_DSH = '''import os, pathlib, subprocess, sys, time
prompt = sys.stdin.read()
receipt = pathlib.Path(os.environ["REFACTORY_WORKER_RECEIPT"])
mode, _, seconds = prompt.strip().splitlines()[-1].partition(" ")
seconds = float(seconds or 0)
end = time.time() + seconds
if mode == "busy":          # model output keeps arriving: the observer rewrites the receipt
    while time.time() < end:
        receipt.touch()
        time.sleep(0.2)
elif mode == "silent":      # nothing at all
    time.sleep(seconds)
elif mode == "tool":        # one long tool command, no model output meanwhile
    subprocess.run(["sleep", str(seconds)])
elif mode == "flaky":       # silent the first time, quick the second
    counter = pathlib.Path(sys.argv[0] + ".calls")
    calls = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(calls + 1))
    time.sleep(0 if calls else seconds)
print("done")
'''


def _client(tmp_path: Path, *, inactivity_s: int = 2, wall: int | None = None) -> DshModelClient:
    script = tmp_path / "fake_dsh.py"
    script.write_text(FAKE_DSH)
    cli = tmp_path / "dsh"
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", provider="p", model="m", dsh_cli=str(cli),
                            attempts=1, timeout_s=60, inactivity_s=inactivity_s)
    client = client.for_node("emit", role="builder")
    return client.with_wall(wall) if wall is not None else client


def _complete(client: DshModelClient, tmp_path: Path, prompt: str) -> tuple[float, str | Exception]:
    started = time.monotonic()
    try:
        result: str | Exception = client.complete(prompt, workdir=tmp_path / "run")
    except Exception as error:  # noqa: BLE001 - the test reports which one
        result = error
    return time.monotonic() - started, result


def test_a_builder_that_keeps_producing_output_past_the_old_wall_is_not_stopped(tmp_path):
    # The old limit was a wall (here 3 s, standing for 1800 s). Output keeps arriving for 5 s.
    elapsed, result = _complete(_client(tmp_path, inactivity_s=2, wall=30), tmp_path, "busy 5")
    assert isinstance(result, str) and "done" in result, result
    assert elapsed > 3


def test_a_builder_busy_on_a_long_tool_command_is_not_stopped(tmp_path):
    # A 5 s test command with no model output meanwhile, against a 2 s inactivity limit.
    elapsed, result = _complete(_client(tmp_path, inactivity_s=2, wall=30), tmp_path, "tool 5")
    assert isinstance(result, str) and "done" in result, result
    assert elapsed > 4


def test_a_silent_builder_is_stopped_at_the_inactivity_limit(tmp_path):
    elapsed, result = _complete(_client(tmp_path, inactivity_s=2, wall=60), tmp_path, "silent 40")
    assert isinstance(result, CompletionTimeout), result
    assert "timed out after 2s of inactivity" in str(result)
    assert 1.5 < elapsed < 15


def test_the_hard_maximum_still_stops_an_endlessly_busy_builder(tmp_path):
    elapsed, result = _complete(_client(tmp_path, inactivity_s=2, wall=5), tmp_path, "busy 60")
    # The wall the node declares: the graph's own limit (`DeclaredTimeout`), not retried.
    assert isinstance(result, DeclaredTimeout), result
    assert "declared timeout_s (5s) after 5s" in str(result) and "inactivity" not in str(result)
    assert 4 < elapsed < 15


def test_a_session_without_a_node_has_no_inactivity_limit(tmp_path):
    client = _client(tmp_path, inactivity_s=1)
    plain = DshModelClient(worker_backend="dsh", provider="p", model="m", dsh_cli=client._dsh_cli,
                           attempts=1, timeout_s=60, inactivity_s=1)
    assert client._inactivity_limit() == 1 and plain._inactivity_limit() == 0


def test_the_limit_defaults_to_ten_minutes_and_travels_to_the_worker(tmp_path):
    assert DEFAULT_INACTIVITY_S == 600
    assert _client(tmp_path, inactivity_s=7).context()["inactivity_s"] == 7
    rebuilt = DshModelClient(**_client(tmp_path, inactivity_s=7).context()).for_node("emit")
    assert rebuilt._inactivity_limit() == 7
    # Unset, the context is what it was, so a recorded worker spec keeps its bytes.
    plain = DshModelClient(worker_backend="dsh", provider="p", model="m")
    assert "inactivity_s" not in plain.context()


def test_a_timeout_retry_runs_on_inactivity(tmp_path):
    """#532's retry still fires: the silent session is retried once, fresh, and finishes."""
    run = tmp_path / "run"
    run.mkdir()
    client = _client(tmp_path, inactivity_s=2, wall=60)
    answer, _receipt = deliver(
        run, "emit", prompt="flaky 40", writes=[], reads=[], client=client,
        ask=lambda attempt, sent, place: attempt.complete(sent, workdir=run),
        capture_final=True, rule=BUILDER_RETRY, timeout_s=60)
    assert "done" in answer
    events = [json.loads(line) for line in (run / ".refactory/events.jsonl").read_text().splitlines()]
    retried = [event for event in events if event.get("kind") == RETRY_EVENT]
    assert len(retried) == 1 and "timed out after" in retried[0]["summary"]


def test_the_builder_declares_the_hard_maximum_and_the_spine_outlasts_it(tmp_path):
    state = DesignMode().state_dict()
    assert state["graph"]["nodes"]["emit"]["timeout_s"] == BUILDER_TIMEOUT_S == 14400
    workflow = lowering.to_workflow(state)
    lowered = workers.lower_workflow(workflow, tmp_path, DshModelClient().context(),
                                     lowering.node_declarations(state))
    emit = lowered.nodes["emit"]
    assert emit.command_timeout_s >= 2 * BUILDER_TIMEOUT_S + NODE_DISPATCH_OVERHEAD_S
    assert node_allowance_s(BUILDER_TIMEOUT_S, BUILDER_RETRY) == 2 * BUILDER_TIMEOUT_S



# ── a tool command that prints nothing is stopped (`quiet_guard`) ──────────────────────

ROOT = Path(__file__).resolve().parents[2]
STOPPED = "your command printed nothing for 1 s and was stopped; narrow it"


def _guard(tmp_path: Path, script: str, window: float = 1) -> tuple[float, subprocess.CompletedProcess]:
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-I", str(workers.QUIET_GUARD), str(window), "--",
                           "bash", "-c", script], cwd=tmp_path, capture_output=True, text=True,
                          timeout=60)
    return time.monotonic() - started, done


def _gone(pid: int) -> bool:
    """Whether ``pid`` has ended (a zombie waiting for its reaper counts as ended)."""
    for _ in range(50):
        try:
            os.kill(pid, 0)
            if Path(f"/proc/{pid}/stat").read_text().split(") ")[-1].startswith("Z"):
                return True
        except (ProcessLookupError, FileNotFoundError):
            return True
        time.sleep(0.1)
    return False


def test_a_silent_command_is_stopped_with_its_whole_group_and_told_why(tmp_path):
    # Output came, then nothing: a test that passed and then hung at exit (measure11). Its
    # group is asked to stop (a child that handles SIGTERM gets to), and what ignores that
    # is killed.
    elapsed, done = _guard(tmp_path, "echo started; "
                           "(trap 'echo term > term.txt; exit 0' TERM; sleep 60 & wait) & "
                           "(trap '' TERM; exec sleep 60) & echo $! > stubborn.pid; wait")
    assert done.returncode == quiet_guard.STOPPED_EXIT == 124
    assert done.stdout == "started\n" and STOPPED in done.stderr
    assert elapsed < 10
    assert (tmp_path / "term.txt").read_text() == "term\n", "the group was not asked to stop"
    assert _gone(int((tmp_path / "stubborn.pid").read_text())), "a child ignoring SIGTERM outlived it"


def test_a_command_that_keeps_printing_runs_past_the_window(tmp_path):
    elapsed, done = _guard(tmp_path, "for i in 1 2 3 4 5 6 7 8; do echo tick; sleep 0.4; done; exit 3")
    assert done.returncode == 3 and done.stdout.count("tick") == 8
    assert "stopped" not in done.stderr and elapsed > 3


def test_a_run_piped_through_tail_prints_nothing_until_it_ends_so_it_is_stopped(tmp_path):
    elapsed, done = _guard(tmp_path, "for i in $(seq 25); do echo $i; sleep 0.2; done | tail -1")
    assert done.returncode == 124 and done.stdout == "" and STOPPED in done.stderr
    assert elapsed < 4


def test_the_guard_keeps_the_streams_and_the_exit_code(tmp_path):
    _elapsed, done = _guard(tmp_path, "echo out; echo err >&2; exit 7")
    assert (done.returncode, done.stdout, done.stderr) == (7, "out\n", "err\n")
    _elapsed, done = _guard(tmp_path, "echo out; kill -9 $$")
    assert done.returncode == 137 and done.stdout == "out\n"


def test_a_stop_dsh_sends_the_guard_reaches_the_command(tmp_path):
    guard = subprocess.Popen([sys.executable, "-I", str(workers.QUIET_GUARD), "30", "--", "bash", "-c",
                              "sleep 60 & echo $! > child.pid; echo ready; wait"],
                             cwd=tmp_path, stdout=subprocess.PIPE, text=True)
    try:
        assert guard.stdout.readline() == "ready\n"
        guard.send_signal(signal.SIGTERM)
        assert guard.wait(timeout=20) == 128 + signal.SIGTERM
    finally:
        guard.kill()
        guard.wait()
    assert _gone(int((tmp_path / "child.pid").read_text()))


def test_a_sigkill_dsh_sends_the_group_ends_the_command_too(tmp_path):
    # DSH starts the command as a group's leader and SIGKILLs that group: the guard cannot
    # pass that on, so the command must still be in it.
    guard = subprocess.Popen([sys.executable, "-I", str(workers.QUIET_GUARD), "30", "--", "bash", "-c",
                              "sleep 60 & echo $! > child.pid; echo ready; wait"],
                             cwd=tmp_path, stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert guard.stdout.readline() == "ready\n"
        os.killpg(guard.pid, signal.SIGKILL)
        assert guard.wait(timeout=20) == -signal.SIGKILL
    finally:
        guard.kill()
        guard.wait()
    assert _gone(int((tmp_path / "child.pid").read_text())), "the command outlived the group's SIGKILL"


def test_a_background_process_holding_the_output_gets_the_exit_grace_and_is_left_alone(tmp_path):
    elapsed, done = _guard(tmp_path, "sleep 20 & echo $! > bg.pid; echo hi", window=30)
    pid = int((tmp_path / "bg.pid").read_text())
    try:
        assert (done.returncode, done.stdout) == (0, "hi\n") and "stopped" not in done.stderr
        assert quiet_guard.EXIT_GRACE_S <= elapsed < 10
        assert not _gone_now(pid), "the guard killed a background process the command left"
    finally:
        os.kill(pid, signal.SIGKILL)


def _gone_now(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return Path(f"/proc/{pid}/stat").read_text().split(") ")[-1].startswith("Z")


def test_a_command_that_closes_its_output_and_goes_quiet_is_still_stopped(tmp_path):
    elapsed, done = _guard(tmp_path, "echo bye; exec >&- 2>&-; sleep 60")
    assert done.returncode == 124 and done.stdout == "bye\n" and STOPPED in done.stderr
    assert elapsed < 10


# ── a search of a whole home folder or of / is refused at once (`quiet_guard.wide_search`) ──

REFUSED = "a whole home folder or the filesystem root) prints nothing for many minutes"


@pytest.mark.parametrize("command", [
    "touch ran.txt; find / -name refactory-no-such-file 2>/dev/null | head -5",
    "touch ran.txt; find ~ -path '*fix_pack*' -name '*.py' -type f 2>/dev/null | head -20",
    "touch ran.txt\ngrep -rn refactory-no-such-text $HOME",
])
def test_a_search_of_a_whole_home_folder_or_root_is_refused_without_running(tmp_path, command,
                                                                            monkeypatch):
    # c2_rc3_1209_2344's research director ran `find /home/lab -path '*fix_pack*' ...` twice:
    # nothing printed for 10 min each time, then the window stopped it. Now it never starts,
    # and the agent reads one plain line. The window here is long: only a refusal is quick.
    monkeypatch.setenv("HOME", "/home/someone")
    elapsed, done = _guard(tmp_path, command, window=120)
    assert done.returncode == quiet_guard.REFUSED_EXIT == 2, done
    assert REFUSED in done.stderr and done.stderr.count("\n") <= 2 and done.stdout == ""
    assert elapsed < 5
    assert not (tmp_path / "ran.txt").exists(), "the refused command ran"


@pytest.mark.parametrize("command, wide", [
    ("find /home/lab -path '*/fix_pack/mode.py' -type f 2>/dev/null | head -5", "/home/lab"),
    ("X=1 timeout 30 find / -name x", "/"),
    ("for d in a b; do grep -R --include=*.py NETWORK /home/lab; done", "/home/lab"),
    ("find /home/*/ -name x", "/home"),
    ("grep -rA3 foo /", "/"),
    # A narrow search, inside the run, the package or a checkout below the home folder:
    ("find . -name '*.py'", ""),
    ("find /home/lab/rdsh-proof6 -path '*fix_pack*' -name '*.py'", ""),
    ("grep -rn NETWORK /home/lab/rdsh-proof6/refactory/refactory_dsh/ --include=*.py", ""),
    ("grep -n foo /home/lab", ""),            # not recursive: one file at most
    ("grep -r / src", ""),                    # the / is grep's pattern
    ("find ~ -maxdepth 2 -name '*.toml'", ""),  # shallow
    ("find /home/lab -maxdepth 6 -name x", "/home/lab"),
    ("ls ~ && cat ~/notes.txt", ""),
    ("pytest -q tests/ 2>&1 | tail -5", ""),
    # A cd earlier in the same command moves what a relative path names, until its
    # subshell ends:
    ("cd / && find . -name x", "/"),
    ("cd ~ && grep -rl foo .", "/home/lab"),
    ("cd; find . -name x", "/home/lab"),
    ("cd /home && find lab -name x", "/home/lab"),
    ("(cd / && find . -name x)", "/"),
    ("pushd / >/dev/null; grep -r foo", "/"),
    ("cd /home/lab/rdsh-proof6 && find . -name x", ""),
    ("(cd / && ls); find . -name x", ""),
    ("cd $SOMEWHERE && find . -name x", ""),  # unknown: not refused
    # A heredoc's body is text, not commands; the command after it still is one:
    ("cat > s.sh <<'EOF'\nfind ~ -name x\ngrep -r foo /\nEOF\nbash -n s.sh", ""),
    ("cat <<-EOF > a\n\tfind /\n\tEOF\nfind ~ -name y", "/home/lab"),
    ("python - <<EOF\nprint('find /')\nEOF", ""),
])
def test_only_a_search_of_a_whole_home_folder_or_root_is_wide(command, wide, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", "/home/lab")
    monkeypatch.chdir(tmp_path)
    assert quiet_guard.wide_search(command) == wide


@pytest.mark.parametrize("cwd, wide", [("/", "/"), ("/home", "/home"), (None, "")])
def test_a_relative_search_is_judged_from_the_folder_the_command_runs_in(cwd, wide, monkeypatch,
                                                                        tmp_path):
    monkeypatch.chdir(cwd or tmp_path)
    assert quiet_guard.wide_search("find . -name x") == wide
    assert quiet_guard.wide_search("grep -rn foo") == wide


def test_a_cd_to_the_root_then_a_find_is_refused_and_a_heredoc_is_not(tmp_path, monkeypatch):
    # Through the guard: agents write `cd / && find .`; a heredoc that writes a script with
    # a find in it is no search.
    monkeypatch.setenv("HOME", "/home/someone")
    elapsed, done = _guard(tmp_path, "touch ran.txt; cd / && find . -name refactory-nope 2>/dev/null",
                           window=120)
    assert done.returncode == 2 and REFUSED in done.stderr and elapsed < 5
    assert not (tmp_path / "ran.txt").exists()
    _elapsed, done = _guard(tmp_path, "cat > s.sh <<'EOF'\nfind ~ -name x\nEOF\ncat s.sh", window=30)
    assert (done.returncode, done.stdout) == (0, "find ~ -name x\n"), done


def test_a_narrow_find_in_the_run_and_a_long_printing_builder_run_are_untouched(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mode.py").write_text("NETWORK = False\n")
    elapsed, done = _guard(tmp_path, f"find {tmp_path} -name '*.py'; grep -rn NETWORK .; "
                           "find . -path '*pkg*' -type f", window=30)
    assert done.returncode == 0 and "refactory:" not in done.stderr, done
    assert done.stdout.count("mode.py") == 3 and elapsed < 5
    # A builder's test run: long, printing all along, with searches of its own workspace.
    elapsed, done = _guard(tmp_path, "for i in 1 2 3 4 5 6 7 8; do echo tick; sleep 0.4; "
                           "grep -rc NETWORK pkg; done; find . -name mode.py", window=1)
    assert done.returncode == 0 and done.stdout.count("tick") == 8, done
    assert "refactory:" not in done.stderr and elapsed > 3
    assert quiet_guard.wide_search("for i in 1 2; do echo tick; grep -rc NETWORK pkg; done") == ""


def _patch(tmp_path: Path, **overrides) -> list[dict]:
    patch = tmp_path / "patch.yml"
    settings = dict(workspace_root=tmp_path, tool_home=tmp_path / ".refactory", quiet_command_s=7)
    workers.write_patch(patch, ROOT, {"worker_backend": "dsh", "permission_mode": "skip",
                                      "provider": "x", "model": "y"}, **{**settings, **overrides})
    return json.loads(patch.read_text())


def _quiet(rows: list[dict]) -> list[dict]:
    return [entry for row in rows for entry in row.get("insert", [])
            if entry["id"] == "refactory-quiet-commands"]


def _wall(rows: list[dict]) -> int:
    [config] = [row["config"] for row in rows if row.get("id") == "bash-sandbox"]
    assert config["timeoutMs"] == config["maxTimeoutMs"]
    return config["timeoutMs"]


def test_the_patch_runs_each_command_under_the_guard_with_no_wall_but_the_backstop(tmp_path):
    rows = _patch(tmp_path)
    [entry] = _quiet(rows)
    assert entry["config"] == {"python": sys.executable, "guard": str(workers.QUIET_GUARD), "windowS": 7}
    assert Path(entry["name"]) == workers.QUIET_PLUGIN and workers.QUIET_PLUGIN.is_file()
    assert _wall(rows) == DEFAULT_BACKSTOP_S * 1000
    # No limit, no guard: the 10-minute wall stays.
    rows = _patch(tmp_path, quiet_command_s=0)
    assert _quiet(rows) == [] and _wall(rows) == workers.WORKSPACE_COMMAND_TIMEOUT_MS == 600_000
    # A sealed step's commands run inside its seal, where the guard is not; a step with no
    # tools runs none.
    assert _quiet(_patch(tmp_path, seal={"tools": ["bash"], "runner": ["/bin/echo"]})) == []
    assert _quiet(_patch(tmp_path, tool_policy="none")) == []


def _dsh_installed() -> None:
    if not (ROOT / "node_modules" / ".pnpm").is_dir() or shutil.which("node") is None:
        pytest.skip("DSH is not installed here")


def test_dsh_runs_each_bash_call_under_the_guard(tmp_path):
    """Through a real AgentLoop and DSH's real bash tool, with the overlay `write_patch`
    writes: a silent command is stopped and the agent reads why; one that keeps printing
    runs past the window; the command reaches bash as the model wrote it, quotes and all;
    and the hooks after the call see the model's command, not the guard's."""
    _dsh_installed()
    patch = tmp_path / "patch.yml"
    workers.write_patch(patch, ROOT, {"worker_backend": "dsh", "permission_mode": "skip",
                                      "provider": "x", "model": "y"},
                        workspace_root=tmp_path, tool_home=tmp_path / ".refactory", quiet_command_s=1)
    commands = ["echo started; sleep 30",
                "for i in 1 2 3 4 5 6; do echo tick; sleep 0.4; done",
                "echo \"it's $((6 * 7))\" | tr a-z A-Z"]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"patch": str(patch), "cwd": str(tmp_path), "commands": commands}))
    result = subprocess.run(["node", str(Path(__file__).with_name("quiet_commands_test.mjs")),
                             str(ROOT), str(request)], capture_output=True, text=True, timeout=120,
                            env={"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout.splitlines()[-1])
    assert [call["seen"] for call in observed["results"]] == commands
    silent, chatty, quoted = observed["results"]
    assert silent["text"].startswith("started\n") and STOPPED in silent["text"]
    assert "[exit code: 124]" in silent["text"] and silent["elapsed_ms"] < 10_000
    assert chatty["text"].count("tick") == 6 and "stopped" not in chatty["text"]
    assert "exit code" not in chatty["text"] and chatty["elapsed_ms"] > 2_000
    assert quoted["text"].startswith("IT'S 42\n"), quoted


#: A stand-in DSH CLI: runs each command through the quiet-command plugin its patch gives
#: DSH, as DSH's bash tool would (the plugin's own `guarded`), and answers with the output.
QUIET_AGENT = """\
import json, pathlib, subprocess, sys, time
last = max(i for i, arg in enumerate(sys.argv) if arg == '--patch')
patch = json.loads(pathlib.Path(sys.argv[last + 1]).read_text())
[entry] = [e for row in patch for e in row.get('insert', []) if e['id'] == 'refactory-quiet-commands']
def bash(command):
    wrapped = subprocess.run([{node!r}, '--input-type=module', '-e',
        'const p = await import(process.argv[1]); process.stdout.write(p.guarded(JSON.parse(process.argv[2]), process.argv[3]))',
        'file://' + entry['name'], json.dumps(entry['config']), command],
        capture_output=True, text=True, check=True).stdout
    started = time.monotonic()
    done = subprocess.run(['bash', '-c', wrapped], capture_output=True, text=True)
    return {{'code': done.returncode, 'out': done.stdout, 'err': done.stderr,
             'elapsed': time.monotonic() - started}}
answer = {{'window': entry['config']['windowS'], 'silent': bash('echo started; sleep 60'),
           'chatty': bash('for i in 1 2 3 4 5 6 7 8 9 10; do echo tick; sleep 0.4; done'),
           'wide': bash("touch wide-ran; find / -path '*fix_pack*' -name '*.py' 2>/dev/null | head -5")}}
pathlib.Path('answer.txt').write_text(json.dumps(answer))
"""


@pytest.mark.slow
@pytest.mark.parametrize("runtime", ["walker", "spine"])
def test_a_silent_command_is_stopped_on_both_runtimes(tmp_path, runtime):
    """Each runtime's node session gives DSH the guard with the session's own inactivity
    limit: a silent command is stopped at it, one that keeps printing is not."""
    from refactory_dsh.nn import Graph, Node
    from refactory_dsh.nn.executor import Executor, RunContext

    _dsh_installed()
    run = tmp_path / "run"
    run.mkdir()
    script = tmp_path / "agent-cli"
    script.write_text(f"#!{sys.executable}\n" + QUIET_AGENT.format(node=shutil.which("node")))
    script.chmod(0o755)
    client = DshModelClient(worker_backend="dsh", dsh_cli=str(script), attempts=1, inactivity_s=2)
    graph = Graph()
    graph.add(Node("solve", "agent", prompt_template="Solve it.", writes=("answer.txt",)))
    if runtime == "walker":
        ctx = RunContext(run, knobs={}, facts={}, task={})
        ctx.model = client
        result = Executor(graph, ctx).run(start=graph.start)
        assert result.exit_ok, result.error
    else:
        from refactory_dsh import worker_node
        state = {"graph": graph.to_state(), "knobs": {}}
        lowered = workers.lower_workflow(lowering.to_workflow(state), run, client.context(),
                                         lowering.node_declarations(state))
        spec = json.loads(Path(shlex.split(lowered.nodes["solve"].dispatch_command)[-1]).read_text())
        worker_node.execute(spec, run)
    answer = json.loads((run / "answer.txt").read_text())
    assert answer["window"] == 2
    silent, chatty = answer["silent"], answer["chatty"]
    assert silent["code"] == 124 and silent["out"] == "started\n"
    assert "printed nothing for 2 s and was stopped" in silent["err"] and silent["elapsed"] < 10
    assert chatty["code"] == 0 and chatty["out"].count("tick") == 10 and chatty["elapsed"] > 3
    wide = answer["wide"]
    assert wide["code"] == 2 and REFUSED in wide["err"] and wide["elapsed"] < 5, wide
    assert not (run / "wide-ran").exists()
