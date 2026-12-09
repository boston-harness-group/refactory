"""Safe by default on Linux: the code a model wrote cannot read the person's keys.

A package create built runs its code steps (ops) behind the shield its agents' commands
get (`run_confine.code_shield`), on the walker (`op_child.start_shielded`) and on the spine
(``python -m refactory_dsh.run``), and so does create's smoke of it (`sandbox.smoke`).
Where nothing can shield it the run is refused, unless the person opted out
(``REFACTORY_WORKSPACE_SANDBOX=unconfined``). On another platform nothing changes.

The tests marked ``needs_shield`` run the real shield (bubblewrap, or DSH's Landlock
launcher), so they are skipped on a machine that has neither.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import registry, run_confine, sandbox, workspace
from refactory_dsh import run as run_module

ROOT = Path(__file__).resolve().parent.parent.parent
OPT_OUT = workspace.UNCONFINED_OPT_IN
#: What the op is asked to try to read (a JSON list of paths).
PROBE = "SBD_PROBE"

_INIT = '''\
from refactory_dsh import nn
from .mode import Built

PACKAGE = nn.Package(name="{name}", description="a built mode", modes=(Built,))
'''
#: The op reads nothing's contents into the run: it records whether a first byte came back.
_MODE = '''\
import json
import os
from pathlib import Path

from refactory_dsh import nn


def look(ctx):
    seen = {{}}
    for path in json.loads(os.environ.get("SBD_PROBE", "[]")):
        try:
            with open(path) as handle:
                seen[path] = bool(handle.read(1))
        except OSError:
            seen[path] = False
    outside = None
    target = os.environ.get("SBD_WRITE")
    if target:
        try:
            Path(target).write_text("x")
            outside = True
        except OSError:
            outside = False
    Path(ctx.workdir, "seen.json").write_text(json.dumps({{
        "seen": seen, "shielded": os.environ.get("REFACTORY_SHIELDED"), "pid": os.getpid(),
        "wrote_outside": outside,
        "secret_names": sorted(n for n in os.environ if "TOKEN" in n or "CREDENTIAL" in n)}}))
    return {{"looked": "yes"}}


class Built(nn.Mode):
    name = "built"
    description = "one op"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("look", "op", call="refactory_packages.{name}.mode:look",
                          writes=("seen.json",), produces=("looked",)))
        return graph

    def score(self, run):
        return 1.0
'''


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


def _built(project: Path) -> tuple[str, type]:
    """A package create built (its ``.origin.json`` says ``confined``), and its mode."""
    name = f"sbd_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_INIT.format(name=name))
    (root / "mode.py").write_text(_MODE.format(name=name))
    (root / registry.ORIGIN).write_text(json.dumps({"run_id": "r1", "confined": True}))
    return name, registry.resolve(project, f"{name}/built")[1]


def _declared(run: Path) -> Path:
    """The run folder with the op's declarations in it, as the spine's lowering leaves them."""
    from refactory_dsh.lowering import DECLARATIONS

    (run / DECLARATIONS).parent.mkdir(parents=True, exist_ok=True)
    (run / DECLARATIONS).write_text(json.dumps(
        {"look": {"reads": [], "writes": ["seen.json"], "produces": ["looked"]}}))
    return run


def _seen(run: Path) -> dict[str, Any]:
    return json.loads((run / "seen.json").read_text())


@pytest.fixture
def no_shield(monkeypatch) -> None:
    """A Linux machine with neither bubblewrap nor a Landlock launcher, and no opt-out."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))


needs_shield = pytest.mark.usefixtures("_real_shield")


@pytest.fixture
def _real_shield(_machine_shields, monkeypatch) -> None:
    if not sys.platform.startswith("linux") or not _machine_shields:
        pytest.skip("needs bubblewrap or DSH's Landlock launcher on Linux")
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    # The real probe (bubblewrap's own test, the launcher's) on the real checkout.
    workspace._sandbox_runner.cache_clear()


# ── the credential list ───────────────────────────────────────────────────────

def test_key_files_are_found_by_name_and_by_the_variables_that_name_them(tmp_path, monkeypatch):
    """`_credential_paths` covers key files by a general rule, not one machine's names:
    dot files named like a key or a dotenv in the home, a DSH home wherever it is kept, a
    dotenv one folder down, and the file a credential variable names.

    Mutation: drop CREDENTIAL_PATTERNS → .enmaas-key is not covered; drop the variable
    rule → the service-account file is not covered."""
    home = tmp_path / "home"
    (home / "other-dsh-home").mkdir(parents=True)
    (home / "proj").mkdir()
    (home / ".tokenizers").mkdir()
    covered = [home / ".env", home / ".env.local", home / ".enmaas-key", home / ".dsh-readme-test-key",
               home / ".my_token", home / "proj" / ".env"]
    plain = [home / ".bashrc", home / "notes-key.txt", home / "proj" / "data.csv",
             home / ".tokenizers" / "vocab.json"]
    for path in (*covered, *plain, home / "other-dsh-home" / ".credentials.yaml"):
        path.write_text("x\n")
    covered.append(home / "other-dsh-home")  # a DSH home by its store, covered whole
    account = tmp_path / "elsewhere" / "service-account.json"
    account.parent.mkdir()
    account.write_text("{}\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(account))
    # A credential-like variable that names a folder (CI's GITHUB_WORKSPACE) covers nothing.
    monkeypatch.setenv("GITHUB_WORKSPACE", str(home / "proj"))
    found = run_confine._credential_paths()
    for path in (*covered, account):
        assert str(path) in found, path
    for path in (*plain, home / "proj", home / ".tokenizers", home):
        assert str(path) not in found, path
    # A variable the package was granted keeps its file readable.
    assert str(account) not in run_confine._credential_paths(("GOOGLE_APPLICATION_CREDENTIALS",))


def test_a_smoke_is_told_what_its_starters_environment_names(tmp_path, monkeypatch):
    """A smoke's environment is scrubbed, so the files credential variables name reach its
    shield through `COVERED_ENV`.

    Mutation: drop COVERED_ENV from _named_by_environment → the file is not covered."""
    account = tmp_path / "service-account.json"
    account.write_text("{}\n")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(account))
    handed = os.pathsep.join(str(path) for path in run_confine._named_by_environment())
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS")
    assert str(account) not in run_confine._credential_paths()
    monkeypatch.setenv(run_confine.COVERED_ENV, handed)
    assert str(account) in run_confine._credential_paths()
    assert run_confine.COVERED_ENV in sandbox._ALLOWED_ENV and OPT_OUT[0] in sandbox._ALLOWED_ENV


# ── the shield for package code ───────────────────────────────────────────────

def test_the_code_shield_covers_keys_and_lets_the_run_be_written(tmp_path, monkeypatch):
    """`code_shield` is the agents' shield (`run_shield.sh`) in front of a process: the
    credential list covered, the run's own books writable, the run folder the last --bind.

    Mutation: pass keep_record=True → the run's .refactory is read only for its own op."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".enmaas-key").write_text("x\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    memory = tmp_path / "memory"
    runner, why = run_confine.code_shield(run_confine.find(run), writes=(memory,))
    assert runner is not None and why == ""
    script = runner.index(str(Path(run_confine.__file__).with_name("run_shield.sh")))
    kind, cover, keep, network = runner[script + 2], runner[script + 6], runner[script + 7], runner[script + 8]
    assert (kind, keep, network) == ("bwrap", "", "none")
    assert str(home / ".enmaas-key") in cover.split(":")
    profile = list(runner[script + 10:])
    assert profile[-1] == "--" and profile[-4:-1] == ["--bind", str(run.resolve()), str(run.resolve())]
    assert ["--tmpfs", "/tmp"] == profile[profile.index("--tmpfs"):profile.index("--tmpfs") + 2]
    assert ["--bind", str(memory), str(memory)] == profile[-7:-4]
    assert f"{run_confine.SHIELD_WRITES_ENV}={memory}" in runner[:script]


def test_shielded_code_gets_a_short_tmp_and_may_write_the_budgets_ledger(tmp_path, monkeypatch):
    """Behind a shield that gives it a /tmp of its own, package code's TMPDIR is /tmp (a
    socket path deep in a run folder is too long for multiprocessing), and the folder of a
    budget's ledger is writable: a run under a budget keeps its books there.

    Mutation: leave TMPDIR in the run folder → a smoke's forkserver fails with
    'AF_UNIX path too long'; drop the ledger's folder → a budgeted smoke cannot checkpoint."""
    from refactory_dsh.budgets import ENV_LEDGER

    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    ledger = tmp_path / "outer" / ".refactory" / "resource-usage.json"
    ledger.parent.mkdir(parents=True)
    monkeypatch.setenv(ENV_LEDGER, str(ledger))
    runner, env = run_confine.code_runner(run)
    assert env["TMPDIR"] == env["TMP"] == env["TEMP"] == "/tmp" and env[run_confine.SHIELDED_ENV] == "1"
    assert Path(env["XDG_CACHE_HOME"]).is_relative_to(run)
    binds = [runner[i + 1] for i, part in enumerate(runner) if part == "--bind"]
    assert binds == [str(ledger.parent), str(run.resolve())]


def test_package_code_starts_as_before_unless_the_run_is_confined_on_linux(tmp_path, monkeypatch):
    """`code_runner` answers None (start it as always) for a run that is not confined, off
    Linux, behind the shield already, and with the opt-out; and never for a confined run on
    Linux otherwise.

    Mutation: drop the platform test → macOS runs are refused."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
    plain = tmp_path / "plain"
    plain.mkdir()
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    assert run_confine.code_runner(plain) is None
    with pytest.raises(run_confine.ConfinementRefused):
        run_confine.code_runner(run)
    monkeypatch.setenv(run_confine.SHIELDED_ENV, "1")
    assert run_confine.code_runner(run) is None
    monkeypatch.delenv(run_confine.SHIELDED_ENV)
    monkeypatch.setenv(*OPT_OUT)
    assert run_confine.code_runner(run) is None
    monkeypatch.delenv(OPT_OUT[0])
    monkeypatch.setattr(run_confine, "_linux", lambda: False)
    assert run_confine.code_runner(run) is None
    run_confine.require_shield(run_confine.find(run))  # nothing is refused off Linux


def test_the_refusal_says_what_why_what_to_install_and_how_to_opt_out(tmp_path, no_shield):
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    with pytest.raises(run_confine.ConfinementRefused) as refused:
        run_confine.require_shield(run_confine.find(run))
    text = str(refused.value)
    for part in ("did not run pkg", "a model wrote its code", "your keys", "no runner here",
                 "apt install bubblewrap", "dnf install bubblewrap", "=".join(OPT_OUT)):
        assert part in text, part


# ── both runtimes: refused, opted out, off Linux ──────────────────────────────

def test_the_walker_refuses_a_built_package_nothing_can_shield(project, tmp_path, no_shield):
    """Mutation: drop require=True at the walker's run start → the op runs unshielded."""
    _, mode = _built(project)
    run = tmp_path / "run"
    with pytest.raises(run_confine.ConfinementRefused, match="no runner here"):
        mode().evaluate(run)
    assert not (run / "seen.json").exists()


def test_the_walker_refuses_one_op_nothing_can_shield(project, tmp_path, no_shield):
    """A run that was already marked confined (a resumed one, a smoke's): the op itself is
    refused, never started.

    Mutation: drop the code_runner call in _run_op_timed → the op runs in a forkserver child."""
    from refactory_dsh.nn.executor import execute

    _, mode = _built(project)
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    result = execute(mode().graph(), run, max_steps=10)
    assert not result.exit_ok and "ConfinementRefused" in str(result.error)
    assert not (run / "seen.json").exists()


def test_the_spines_node_runner_refuses_an_op_nothing_can_shield(project, tmp_path, monkeypatch,
                                                                 _machine_shields):
    """``python -m refactory_dsh.run`` in a confined run, as the spine starts it: refused
    with the reason and the failure marker where this machine has no shield, run behind
    the shield where it has one. Never a traceback.

    Mutation: drop the code_runner call in run.main → the op runs unshielded."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the refusal is Linux's")
    name, _ = _built(project)
    run = _declared(tmp_path / "run")
    run_confine.mark(run, package=name, by=run_confine.ORIGIN)
    env = {**os.environ, run_module.WORKDIR_ENV: str(run), "REFACTORY_PROJECT": str(project)}
    env.pop(OPT_OUT[0], None)
    env.pop(run_confine.SHIELDED_ENV, None)
    done = subprocess.run([sys.executable, "-m", "refactory_dsh.run",
                           f"refactory_packages.{name}.mode:look", "--node", "look"],
                          cwd=run, env=env, capture_output=True, text=True, timeout=120)
    assert "Traceback" not in done.stderr, done.stderr
    if _machine_shields:
        assert done.returncode == 0, done.stderr
        assert _seen(run)["shielded"] == "1"
    else:
        assert done.returncode == 1 and not (run / "seen.json").exists()
        assert "ConfinementRefused: refactory did not run" in done.stderr
        assert run_module.FAILURE_MARKER in done.stderr and "=".join(OPT_OUT) in done.stderr


def test_the_opt_out_runs_it_unshielded_and_says_so(project, tmp_path, no_shield, monkeypatch, capsys):
    """Mutation: drop the warning in require_shield → nothing is said."""
    _, mode = _built(project)
    monkeypatch.setenv(*OPT_OUT)
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert result.exit_ok, result.error
    assert _seen(run)["shielded"] is None
    said = capsys.readouterr().err
    assert "=".join(OPT_OUT) in said and "can read your keys" in said


def test_off_linux_a_built_package_runs_as_before(project, tmp_path, monkeypatch, capsys):
    """macOS (any platform but Linux): no shield for package code, no refusal, no new
    warning; its ops run in a forkserver child with credential variables dropped.

    Mutation: drop the platform test in require_shield → this run is refused."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
    monkeypatch.setenv("SBD_FAKE_TOKEN", "x")
    _, mode = _built(project)
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert result.exit_ok, result.error
    seen = _seen(run)
    assert seen["shielded"] is None and seen["secret_names"] == []
    assert "full access" not in capsys.readouterr().err


# ── the shielded child, with a stand-in for the shield ────────────────────────

def test_the_walker_runs_a_shielded_op_in_a_process_of_its_own(project, tmp_path, monkeypatch):
    """With a shield (a stand-in command prefix here), the walker starts the op as a
    process of its own behind it, hands it the op's arguments, and takes back its facts.

    Mutation: make the walker ignore code_runner's answer → the op is not marked shielded."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "require_shield", lambda confinement: None)
    asked = []
    monkeypatch.setattr(run_confine, "code_runner", lambda workdir, **kw: asked.append(kw) or (
        ("/usr/bin/env", "SBD_STAND_IN=1"), {run_confine.SHIELDED_ENV: "1"}))
    _, mode = _built(project)
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert result.exit_ok, result.error
    assert result.facts.get("looked") == "yes"
    seen = _seen(run)
    assert seen["shielded"] == "1" and seen["pid"] != os.getpid()
    assert asked and "writes" in asked[0]


def test_a_shield_that_cannot_start_the_op_is_said(project, tmp_path, monkeypatch):
    """Mutation: drop stderr_tail from the walker's message → the shield's reason is lost."""
    monkeypatch.setattr(run_confine, "require_shield", lambda confinement: None)
    monkeypatch.setattr(run_confine, "code_runner", lambda workdir, **kw: (
        ("/bin/sh", "-c", "echo 'refactory-shield: cannot cover /x' >&2; exit 97", "--"), {}))
    _, mode = _built(project)
    result = mode().evaluate(tmp_path / "run")
    assert not result.exit_ok
    assert "refactory-shield: cannot cover /x" in str(result.error)


def test_the_spines_node_runner_runs_the_op_again_behind_the_shield(project, tmp_path, monkeypatch, capfd):
    """`run._run_shielded` runs the node behind the shield's prefix (a stand-in here) and
    answers with its exit code; a shield that could not start it is a failure with the
    marker the spine keeps.

    Mutation: drop SHIELDED_ENV from the child's environment → it would shield itself again."""
    name, _ = _built(project)
    run = _declared(tmp_path / "run")
    monkeypatch.setenv(run_module.WORKDIR_ENV, str(run))
    monkeypatch.chdir(run)
    arguments = [f"refactory_packages.{name}.mode:look", "--node", "look"]
    code = run_module._run_shielded((("/usr/bin/env",), {run_confine.SHIELDED_ENV: "1"}), arguments)
    assert code == 0, capfd.readouterr().err
    assert _seen(run)["shielded"] == "1"
    code = run_module._run_shielded((("/bin/sh", "-c", "exit 97", "--"), {}), arguments)
    assert code == 1
    assert run_module.FAILURE_MARKER in capfd.readouterr().err


# ── the real shield, on a machine that has one ────────────────────────────────

@pytest.fixture
def keys(tmp_path, monkeypatch, request) -> dict[str, Any]:
    """A home with key files in it, a service-account file a variable names, and an
    ordinary file: what the op is asked to read."""
    home = tmp_path / "home"
    (home / ".dsh").mkdir(parents=True)
    (home / "other-dsh-home").mkdir()
    secret = [home / ".dsh" / ".credentials.yaml", home / "other-dsh-home" / ".credentials.yaml",
              home / ".enmaas-key", home / ".dsh-readme-test-key", home / ".env"]
    account = tmp_path / "service-account.json"
    for path in (*secret, account):
        path.write_text("content\n")
    # An ordinary file outside /tmp (a test's own folder may be in it, and the shield gives
    # the code a /tmp of its own).
    plain = Path("/etc/passwd")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(account))
    # Outside the run and outside /tmp (the shield gives the code a /tmp of its own, where
    # a write would land and vanish).
    outside = Path("/var/tmp") / f"refactory-sbd-{uuid.uuid4().hex}.txt"
    request.addfinalizer(lambda: outside.unlink(missing_ok=True))
    monkeypatch.setenv(PROBE, json.dumps([str(p) for p in (*secret, account, plain)]))
    monkeypatch.setenv("SBD_WRITE", str(outside))
    return {"secret": [str(p) for p in (*secret, account)], "plain": str(plain), "outside": outside}


def _assert_walled_off(seen: dict[str, Any], keys: dict[str, Any]) -> None:
    assert seen["shielded"] == "1"
    assert {path: seen["seen"][path] for path in keys["secret"]} == dict.fromkeys(keys["secret"], False)
    assert seen["seen"][keys["plain"]] is True, "an ordinary file stays readable"
    assert seen["wrote_outside"] is False and not keys["outside"].exists()
    assert seen["secret_names"] == []


@needs_shield
def test_shielded_on_the_walker_an_op_cannot_read_the_keys(project, tmp_path, keys):
    """Mutation: drop the code_runner call in _run_op_timed → every key file is read."""
    _, mode = _built(project)
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert result.exit_ok, result.error
    assert result.facts.get("looked") == "yes"
    _assert_walled_off(_seen(run), keys)


@needs_shield
def test_shielded_on_the_spines_node_runner_an_op_cannot_read_the_keys(project, tmp_path, keys):
    """Mutation: drop the code_runner call in run.main → every key file is read."""
    name, _ = _built(project)
    run = _declared(tmp_path / "run")
    run_confine.mark(run, package=name, by=run_confine.ORIGIN)
    env = {**os.environ, run_module.WORKDIR_ENV: str(run), "REFACTORY_PROJECT": str(project)}
    done = subprocess.run([sys.executable, "-m", "refactory_dsh.run",
                           f"refactory_packages.{name}.mode:look", "--node", "look"],
                          cwd=run, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    _assert_walled_off(_seen(run), keys)
    assert json.loads((run / "facts.json").read_text()).get("looked") == "yes"


@needs_shield
def test_shielded_in_creates_smoke_the_package_cannot_read_the_keys(project, tmp_path, keys):
    """A smoke without a model runs whole behind the shield: the package's import, its
    mode and its ops.

    Mutation: drop the runner from smoke's run_sandboxed call → every key file is read."""
    name, _ = _built(project)
    run = tmp_path / "smoke"
    result = sandbox.smoke(f"{name}/built", run, project=project,
                           env={PROBE: os.environ[PROBE], "SBD_WRITE": os.environ["SBD_WRITE"]})
    assert result.ok and result.payload.get("exit_ok"), (result.stdout, result.stderr)
    _assert_walled_off(_seen(run), keys)
