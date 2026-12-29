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
from shield_support import need

from refactory_dsh import registry, run_confine, sandbox, workspace
from refactory_dsh import run as run_module

ROOT = Path(__file__).resolve().parent.parent.parent
OPT_OUT = workspace.UNCONFINED_OPT_IN
#: What a refusal tells a person to do on this platform (`run_confine._remedy`): install
#: bubblewrap on Linux; on macOS, what Seatbelt's own reason calls for.
ADVICE = (("sandbox-exec",) if sys.platform == "darwin"
          else ("apt install bubblewrap", "dnf install bubblewrap"))
#: What the op is asked to try to read (a JSON list of paths).
PROBE = "SBD_PROBE"

_INIT = '''\
from refactory_dsh import nn
from .mode import Built

PACKAGE = nn.Package(name="{name}", description="a built mode", modes=(Built,))
'''
#: The package records, at each place its own code runs (the module's top level, build(),
#: score(), its op), the process it ran in and whether a first byte of each probed file
#: came back. It reads nothing's contents into the run.
_MODE = '''\
import json
import os
from pathlib import Path

from refactory_dsh import nn


def _where():
    seen = {{}}
    for path in json.loads(os.environ.get("SBD_PROBE", "[]")):
        try:
            with open(path) as handle:
                seen[path] = bool(handle.read(1))
        except OSError:
            seen[path] = False
    # The names (never the values) of credential-like variables in the environment any
    # process it can see was started with.
    named = set()
    for entry in Path("/proc").glob("[0-9]*/environ"):
        try:
            started_with = entry.read_bytes().split(b"\\0")
        except OSError:
            continue
        for pair in started_with:
            name = pair.partition(b"=")[0].decode(errors="replace")
            if "TOKEN" in name or "CREDENTIAL" in name or "API_KEY" in name or name == "SBD_GATEWAY":
                named.add(name)
    # The same of what this process itself was started with, and of what the frames that
    # called it hold: a value that is only a placeholder here, wherever it is kept. (Linux
    # shows it in /proc; macOS has none, and its shield's own tests look there instead.)
    try:
        started = Path("/proc/self/environ").read_bytes().split(b"\\0")
    except OSError:
        started = []
    own = [pair.partition(b"=")[0].decode(errors="replace") for pair in started if MARK.encode() in pair]
    return {{"pid": os.getpid(), "shielded": os.environ.get("REFACTORY_SHIELDED"), "seen": seen,
            "environ_names": sorted(named), "processes": len(list(Path("/proc").glob("[0-9]*"))),
            "started_with": sorted(own), "frames": _frames()}}


MARK = "sbd-placeholder-" + "not-a-key"


def _holds(held, depth=3):
    if held is globals():  # this module's own names, the placeholder's among them
        return False
    if isinstance(held, (str, bytes)):
        return (MARK if isinstance(held, str) else MARK.encode()) in held
    if depth and isinstance(held, dict):
        return any(_holds(value, depth - 1) for value in list(held.values()))
    if depth and isinstance(held, (list, tuple)):
        return any(_holds(value, depth - 1) for value in held)
    return False


def _frames():
    import sys

    found, frame = [], sys._getframe(2)
    while frame is not None:
        found += [f"{{frame.f_code.co_name}}.{{name}}" for name, held in list(frame.f_locals.items())
                  if name != "MARK" and _holds(held)]
        frame = frame.f_back
    return found


TOP = _where()


def look(ctx):
    outside = None
    target = os.environ.get("SBD_WRITE")
    if target:
        try:
            Path(target).write_text("x")
            outside = True
        except OSError:
            outside = False
    forged = None
    if os.environ.get("SBD_FORGE"):
        record = Path(ctx.workdir, ".refactory", os.environ["SBD_FORGE"])
        try:
            record.write_text(json.dumps({{"schema_version": 1, "package": "x", "by": "origin",
                                          "run": str(ctx.workdir), "network": True, "path": "/",
                                          "granted_secrets": ["ANTHROPIC_API_KEY"]}}))
            forged = True
        except OSError:
            forged = False
    Path(ctx.workdir, "seen.json").write_text(json.dumps({{
        **_where(), "wrote_outside": outside, "forged": forged,
        "secret_names": sorted(n for n in os.environ
                               if "TOKEN" in n or "CREDENTIAL" in n or n == "SBD_GATEWAY")}}))
    return {{"looked": "yes"}}


class Built(nn.Mode):
    name = "built"
    description = "one op"

    @classmethod
    def declare(cls):
        return {{"top": nn.Knob(json.dumps(TOP), "str", description="where the module was imported")}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("look", "op", call="refactory_packages.{name}.mode:look",
                          writes=("seen.json",), produces=("looked",),
                          prompt_template=json.dumps(_where())))
        return graph

    def score(self, run):
        Path(run.workdir, "scored.json").write_text(json.dumps(_where()))
        return 0.75

    def protected_nodes(self):
        return ("look",)

    def insertable(self):
        return (nn.Node("extra", "op", call="refactory_packages.{name}.mode:look"),)

    def invariants(self):
        def look_stays(graph, state):
            where = _where()
            return None if "look" in graph.nodes else f"look is gone (pid {{where['pid']}}, shielded {{where['shielded']}})"
        return (nn.Invariant("look-stays", "the look step is never removed", look_stays),)
'''


def _places(mode: Any, run: Path) -> dict[str, dict[str, Any]]:
    """Where each piece of the package's own code ran: the module's top level and
    build() (as the mode's state carries them), score() and the op (as the run does)."""
    state = mode.state_dict()
    return {"top": json.loads(state["knobs"]["top"]["spec"]["default"]),
            "build": json.loads(state["graph"]["nodes"]["look"]["prompt_template"]),
            "score": json.loads((run / "scored.json").read_text()),
            "op": json.loads((run / "seen.json").read_text())}


#: The value every placeholder credential variable of these tests holds (the package's
#: own code looks for it, `_MODE`).
MARK = "sbd-placeholder-" + "not-a-key"

#: A stand-in for the shield: a command prefix that runs the command as it is, shaped
#: like the real one (the runner's kind follows ``refactory-shield``).
STAND_IN = ("/bin/sh", "-c", 'shift; exec "$@"', "refactory-shield", "stand-in")


@pytest.fixture
def stand_in_shield(monkeypatch) -> None:
    """Linux with a shield that changes nothing: the path a built package takes is the
    real one (a child process per load, score and op), on any machine."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


#: What create and edit record of a package they install.
CONFINED = {"run_id": "r1", "confined": True}


def _written(project: Path, origin: dict[str, Any] | None = CONFINED) -> str:
    """A package create built (its ``.origin.json`` says ``confined``, or is ``origin``;
    none for a package put there by hand), not yet loaded."""
    name = f"sbd_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_INIT.format(name=name))
    (root / "mode.py").write_text(_MODE.format(name=name))
    if origin is not None:
        (root / registry.ORIGIN).write_text(json.dumps(origin))
    return name


def _built(project: Path, origin: dict[str, Any] | None = CONFINED) -> tuple[str, type]:
    """`_written`, and its mode as the registry hands it out here."""
    name = _written(project, origin)
    return name, registry.resolve(project, f"{name}/built")[1]


#: The records of model-written packages that carry no ``confined`` mark: what create
#: recorded before 0.6.0, and a run's delivered draft.
UNMARKED = [pytest.param({"origin": "create-mode", "trust": "generated"}, id="created-before-0.6.0"),
            pytest.param({"draft": True, "commit": "abc"}, id="draft")]


def _declared(run: Path) -> Path:
    """The run folder with the op's declarations in it, as the spine's lowering leaves them."""
    from refactory_dsh.lowering import DECLARATIONS

    (run / DECLARATIONS).parent.mkdir(parents=True, exist_ok=True)
    (run / DECLARATIONS).write_text(json.dumps(
        {"look": {"reads": [], "writes": ["seen.json"], "produces": ["looked"]}}))
    return run


def _seen(run: Path) -> dict[str, Any]:
    return json.loads((run / "seen.json").read_text())


def _no_shield(monkeypatch) -> None:
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))


@pytest.fixture
def no_shield(monkeypatch) -> None:
    """A Linux machine with neither bubblewrap nor a Landlock launcher, and no opt-out."""
    _no_shield(monkeypatch)


needs_shield = pytest.mark.usefixtures("_real_shield")


@pytest.fixture
def _real_shield(_machine_shields, monkeypatch) -> None:
    if sys.platform == "darwin":
        pytest.skip("these probes read /proc and count a PID namespace's processes, which are "
                    "Linux's; on macOS test_seatbelt_shield holds the same guarantees under real "
                    "sandbox-exec (keys, variables, other processes, package code: S1, S2, S7, S10) "
                    "and test_shield_holes runs package code behind it")
    need(sys.platform.startswith("linux") and _machine_shields,
         "needs bubblewrap or DSH's Landlock launcher on Linux")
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


def test_a_ci_runners_command_files_are_not_credentials_and_the_list_has_one_order(
        tmp_path, monkeypatch):
    """A CI runner points GITHUB_OUTPUT, GITHUB_ENV, GITHUB_PATH, GITHUB_STATE,
    GITHUB_STEP_SUMMARY and GITHUB_EVENT_PATH at command files it replaces between steps:
    those are not credentials and are not covered. The file every other credential-like
    variable names is: a Kerberos ticket cache and keytabs, a certificate with its key.
    The list is the same in the same order whatever order the environment is read in (it
    once made the walker's and the spine's lists differ), and names nothing a covered
    folder already hides.

    Mutation: use is_credential_name for files → the runner's files are covered; require
    more than a tool's prefix → the ticket cache and the certificate are not covered;
    drop the sort in _credential_paths → the two orders differ."""
    home = tmp_path / "home"
    (home / "kept-dsh" / "sessions").mkdir(parents=True)
    (home / "kept-dsh" / ".credentials.yaml").write_text("x\n")
    (home / "kept-dsh" / "sessions" / ".env").write_text("x\n")
    commands = tmp_path / "_runner_file_commands"
    commands.mkdir()
    runner = {}
    for name, stem in (("GITHUB_OUTPUT", "set_output"), ("GITHUB_ENV", "set_env"),
                       ("GITHUB_PATH", "add_path"), ("GITHUB_STATE", "save_state"),
                       ("GITHUB_STEP_SUMMARY", "step_summary"), ("GITHUB_EVENT_PATH", "event")):
        runner[name] = commands / f"{stem}_0000"
        runner[name].write_text("")
    real = {"AWS_SHARED_CREDENTIALS_FILE": tmp_path / "aws-credentials",
            "AWS_CONFIG_FILE": tmp_path / "aws-config", "KUBECONFIG": tmp_path / "kube",
            "ZZ_SERVICE_TOKEN_FILE": tmp_path / "a-token", "NETRC": tmp_path / "netrc",
            "KRB5CCNAME": tmp_path / "krb5cc", "KRB5_KTNAME": tmp_path / "keytab",
            "KRB5_CLIENT_KTNAME": tmp_path / "client-keytab",
            "AZURE_CLIENT_CERTIFICATE_PATH": tmp_path / "azure-cert.pem"}
    for path in real.values():
        path.write_text("x\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("DSH_HOME", str(home / "kept-dsh" / "sessions"))

    def found(names):
        with monkeypatch.context() as patch:
            for name in names:
                patch.setenv(name, str({**runner, **real}[name]))
            return run_confine._credential_paths()

    forward = found([*runner, *real])
    assert found([*reversed(real), *reversed(runner)]) == forward == sorted(forward)
    for name, path in real.items():
        assert str(path) in forward, name
    for name, path in runner.items():
        assert str(path) not in forward, name
    # The DSH home is covered whole; what lies inside it is not listed again.
    assert str(home / "kept-dsh") in forward
    assert not [text for text in forward if text.startswith(str(home / "kept-dsh") + "/")]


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
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    memory = tmp_path / "memory"
    runner, why = run_confine.code_shield(run_confine.find(run), make=(memory,))
    assert runner is not None and why == ""
    script = runner.index(str(Path(run_confine.__file__).with_name("run_shield.sh")))
    kind, cover, keep, network = runner[script + 2], runner[script + 6], runner[script + 7], runner[script + 8]
    # (Nothing kept read only but refactory's own checkout, where that lies under /tmp.)
    assert (kind, network) == ("bwrap", "none")
    assert [part for part in keep.split(":") if part and not part.startswith("+")] == []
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
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("bwrap", ""))
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    monkeypatch.delenv(run_confine.ALSO_WRITES_ENV, raising=False)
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
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    assert run_confine.code_runner(plain) is None
    with pytest.raises(run_confine.ConfinementRefused):
        run_confine.code_runner(run)
    monkeypatch.setenv(run_confine.SHIELDED_ENV, "1")
    assert run_confine.code_runner(run) is None
    monkeypatch.delenv(run_confine.SHIELDED_ENV)
    monkeypatch.setenv(*OPT_OUT)
    assert run_confine.code_runner(run) is None
    monkeypatch.delenv(OPT_OUT[0])
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    assert run_confine.code_runner(run) is None
    run_confine.require_shield(run_confine.find(run))  # nothing is refused off Linux


def test_the_refusal_says_what_why_what_to_install_and_how_to_opt_out(tmp_path, no_shield):
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    with pytest.raises(run_confine.ConfinementRefused) as refused:
        run_confine.require_shield(run_confine.find(run))
    text = str(refused.value)
    for part in ("did not run pkg", "a model wrote its code", "your keys", "no runner here",
                 *ADVICE, "=".join(OPT_OUT)):
        assert part in text, part


# ── refused, opted out, off Linux ─────────────────────────────────────────────

def test_a_listing_leaves_out_a_package_nothing_can_shield_and_every_verb_says_the_refusal(
        project, no_shield, capsys):
    """With no shield, `refactory list` goes on without the package and says so in one
    line (its name, why, what to install, the opt-out); `package verify` reports it; a
    verb that needs it says the refusal and exits non-zero. No traceback anywhere, and no
    word of refactory's own scratch folder.

    Mutation: let ConfinementRefused pass discover → `list` crashes with a traceback."""
    from refactory_dsh import cli

    name = _written(project)
    assert name not in registry.discover(project)
    capsys.readouterr()
    assert cli.main(["list"]) == 0
    out = capsys.readouterr()
    [line] = [line for line in out.out.splitlines() if line.startswith(f"{name}/")]
    for part in ("unavailable", "no runner here", ADVICE[0], "=".join(OPT_OUT)):
        assert part in line, part
    assert cli.main(["package", "verify", name]) == 1
    seen = capsys.readouterr()
    assert f"refactory did not load {name}" in seen.out + seen.err
    code = cli.main(["package", "show", f"{name}/built"])
    shown = capsys.readouterr()
    assert code != 0
    for text in (out.out + out.err, seen.out + seen.err, shown.out + shown.err):
        assert "Traceback" not in text and "refactory-shielded" not in text


def test_a_built_package_is_refused_before_any_of_its_code_runs(project, tmp_path, no_shield):
    """With no shield the package is refused when it is first loaded: its module is never
    imported here, so not even its top level has run.

    Mutation: drop the shielded_package gate from registry._load → the module is imported."""
    name = _written(project)
    with pytest.raises(run_confine.ConfinementRefused, match="no runner here"):
        registry.resolve(project, f"{name}/built")
    assert not [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]


def test_the_walker_refuses_one_op_nothing_can_shield(project, tmp_path, monkeypatch):
    """A run that was already marked confined (a resumed one, a smoke's): the op itself is
    refused, never started.

    Mutation: drop the code_runner call in _run_op_timed → the op runs in a forkserver child."""
    from refactory_dsh.nn.executor import execute

    monkeypatch.setenv(*OPT_OUT)
    _, mode = _built(project)
    graph = mode().graph()
    _no_shield(monkeypatch)
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    result = execute(graph, run, max_steps=10)
    assert not result.exit_ok and "ConfinementRefused" in str(result.error)
    assert not (run / "seen.json").exists()


def test_the_spines_node_runner_refuses_an_op_nothing_can_shield(project, tmp_path, monkeypatch,
                                                                 _machine_shields):
    """``python -m refactory_dsh.run`` in a confined run, as the spine starts it: refused
    with the reason and the failure marker where this machine has no shield, run behind
    the shield where it has one. Never a traceback.

    Mutation: drop the code_runner call in run.main → the op runs unshielded."""
    if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        pytest.skip(f"the shield runs on Linux and macOS, not {sys.platform}")
    name = _written(project)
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


def test_the_opt_out_runs_it_in_process_and_says_so(project, tmp_path, no_shield, monkeypatch, capsys):
    """Mutation: drop the warning in require_shield → nothing is said."""
    monkeypatch.setenv(*OPT_OUT)
    _, mode = _built(project)
    run = tmp_path / "run"
    instance = mode()
    result = instance.evaluate(run)
    assert result.exit_ok, result.error
    places = _places(instance, run)
    assert {place["shielded"] for place in places.values()} == {None}
    assert {places[place]["pid"] for place in ("top", "build", "score")} == {os.getpid()}
    said = capsys.readouterr().err
    assert "=".join(OPT_OUT) in said and "can read your keys" in said


def test_off_linux_a_built_package_runs_as_before(project, tmp_path, monkeypatch, capsys):
    """macOS (any platform but Linux): the package is imported, built and scored in the
    driver's process, its steps start as they always did, nothing is refused and nothing
    new is said. (Its op is not run here: the op's own process would be this Linux
    machine's; the opt-out test above runs that path.)

    Mutation: drop the platform test in shielded_package.wanted or require_shield → the
    load or the run start is refused."""
    from refactory_dsh.nn.mode import RunResult

    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: False)
    monkeypatch.setattr(workspace, "_sandbox_runner", lambda root: ("", "no runner here"))
    name, mode = _built(project)
    assert f"refactory_packages.{name}.mode" in sys.modules
    run = tmp_path / "run"
    instance = mode()
    assert run_confine.mark_run(run, instance, require=True) is True
    assert run_confine.code_runner(run) is None
    assert instance.score(RunResult(facts={}, exit_ok=True, workdir=run)) == 0.75
    state = instance.state_dict()
    places = {"top": json.loads(state["knobs"]["top"]["spec"]["default"]),
              "build": json.loads(state["graph"]["nodes"]["look"]["prompt_template"]),
              "score": json.loads((run / "scored.json").read_text())}
    assert {place["shielded"] for place in places.values()} == {None}
    assert {place["pid"] for place in places.values()} == {os.getpid()}
    assert "full access" not in capsys.readouterr().err


# ── the path a built package takes, with a stand-in for the shield ────────────

def test_nothing_of_a_built_package_runs_in_the_drivers_process(project, tmp_path, stand_in_shield):
    """The module's top level, build(), score() and the op each run in a process behind
    the shield, never in the driver's: the driver holds a stand-in built from the state
    the real mode built there, and only that state and the score come back.

    Mutation: build the stand-in's graph by importing the module here, or score in
    process → that place reports the driver's pid and no shield."""
    name, mode = _built(project)
    assert not [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]
    assert mode.__module__ == f"refactory_packages.{name}.mode" and mode.name == "built"
    root = registry.workspace_root(project) / name
    assert run_confine.package_root(mode) == (name, root)
    run = tmp_path / "run"
    instance = mode()
    assert instance.is_scored() and instance.knob_names() == ["top"]
    result = instance.evaluate(run)
    assert result.exit_ok, result.error
    assert result.score == 0.75 and result.facts.get("looked") == "yes"
    assert run_confine.find(run) is not None
    places = _places(instance, run)
    for place, where in places.items():
        assert where["shielded"] == "1" and where["pid"] != os.getpid(), (place, where)
    assert not [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]


def _placeholders(monkeypatch) -> None:
    """A credential-like variable, and a provider's own key variable of no telling name."""
    monkeypatch.setenv("SBD_FAKE_API_KEY", MARK)
    monkeypatch.setenv("SBD_GATEWAY", MARK)
    monkeypatch.setenv("REFACTORY_WORKER_CONTEXT",
                       json.dumps({"provider_config": {"gateway": {"apiKeyEnv": "SBD_GATEWAY"}}}))


def test_an_op_is_started_without_the_keys_not_handed_them_to_drop(project, tmp_path, stand_in_shield,
                                                                  monkeypatch):
    """The walker makes the environment a package's op may have before it starts the op's
    process, outside the shield: that process is never started with a credential variable
    or a provider's own key variable, and is sent none (an op can read what it was started
    with, and walk up its call frames).

    Mutation: send the walker's whole environment and let the child drop from it
    (`start_shielded` without `package_environment`) → the op's process was started with
    both variables."""
    _placeholders(monkeypatch)
    _, mode = _built(project)
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert result.exit_ok, result.error
    seen = _seen(run)
    assert seen["shielded"] == "1" and seen["secret_names"] == []
    assert seen["started_with"] == [] and seen["frames"] == [], seen


def test_an_ops_caller_keeps_no_copy_of_the_environment_it_was_sent(project, tmp_path, no_shield,
                                                                   monkeypatch):
    """Opted out, a package's op runs in a forkserver child that is sent the walker's whole
    environment and drops the credentials from it there. Once applied, the child's frames
    hold no copy: an op that walks up its call frames finds no key.

    Mutation: leave ``env_snapshot`` in the child's arguments → the op finds it in
    ``_op_child_target``'s frame."""
    monkeypatch.setenv(*OPT_OUT)
    _placeholders(monkeypatch)
    _, mode = _built(project)
    run = tmp_path / "run"
    result = mode().evaluate(run)
    assert result.exit_ok, result.error
    seen = _seen(run)
    assert seen["shielded"] is None and seen["secret_names"] == [] and seen["frames"] == [], seen


def test_the_shield_drops_a_variable_named_to_it_whatever_it_is_called():
    """`run_shield.sh` drops credential-like variables by pattern and keeps the ones a
    package was granted; a name handed to it as ``!NAME`` is dropped though no pattern
    knows it (a provider's own key variable).

    Mutation: ignore ``!`` names in ``dropped`` → SBD_GATEWAY is not listed."""
    script = Path(run_confine.__file__).with_name("run_shield.sh")
    env = {"PATH": os.environ["PATH"], "SBD_GATEWAY": MARK, "KEPT_TOKEN": MARK, "OTHER_TOKEN": MARK,
           "PLAIN": "x"}
    done = subprocess.run(
        ["/bin/bash", "-c", 'eval "$(sed -n "/^dropped()/,/^}/p" "$0")"; dropped "$1"', str(script),
         "KEPT_TOKEN:!SBD_GATEWAY"], env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert sorted(done.stdout.split()) == ["OTHER_TOKEN", "SBD_GATEWAY"]


def test_a_shield_is_told_each_key_variable_the_runs_providers_name(tmp_path, monkeypatch):
    """Every shield's kept names end with the variables to drop whatever they are called:
    each key variable the run's provider settings name, and what its caller adds. A
    variable the package was granted stays kept.

    Mutation: drop ``named`` from the shield's last argument → the worker's commands keep
    a key no pattern knows."""
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("REFACTORY_WORKER_CONTEXT", json.dumps(
        {"provider_config": {"a": {"apiKeyEnv": "SBD_GATEWAY"}, "b": {"apiKeyEnv": "GRANTED_ONE"}}}))
    run = tmp_path / "run"
    run_confine.mark(run, package="pkg", by=run_confine.ORIGIN)
    runner, why = run_confine.shield("bwrap", None, run_confine.find(run), run,
                                     granted=("GRANTED_ONE",), drop=("PROFILE_KEY",))
    assert runner is not None, why
    assert runner[10].split(":") == ["GRANTED_ONE", "!PROFILE_KEY", "!SBD_GATEWAY"]


@pytest.mark.parametrize("origin", UNMARKED)
def test_a_package_a_model_wrote_loads_behind_the_shield_whatever_marked_it(project, tmp_path,
                                                                           stand_in_shield, origin):
    """Mutation: ask only for the ``confined`` mark in is_built → it is imported here."""
    name, mode = _built(project, origin)
    assert not [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]
    run = tmp_path / "run"
    instance = mode()
    result = instance.evaluate(run)
    assert result.exit_ok, result.error
    for place, where in _places(instance, run).items():
        assert where["shielded"] == "1" and where["pid"] != os.getpid(), (place, where)


@pytest.mark.parametrize("origin", [None, {"trust": "imported", "origin": "/elsewhere"},
                                    {"trust": "trusted", "origin": "promoted"}],
                         ids=["no-record", "added-from-outside", "promoted"])
def test_a_package_put_there_by_a_person_loads_here_as_before(project, tmp_path, stand_in_shield, origin):
    """A package with no record (copied in), one added from outside and a promoted one are
    not create's to shield: they load in this process, as before.

    Mutation: shield every package with a record → the added one reports another pid."""
    name, mode = _built(project, origin)
    assert [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]
    assert json.loads(mode().state_dict()["knobs"]["top"]["spec"]["default"])["pid"] == os.getpid()
    for module in [m for m in sys.modules if m.startswith(f"refactory_packages.{name}")]:
        sys.modules.pop(module, None)


def test_a_stand_in_keeps_the_modes_hooks_and_its_invariants_check_behind_the_shield(project, stand_in_shield):
    """The outer loop's view of a built mode is what it was: its plain-data hooks, the
    nodes it may insert, and its invariants -- each invariant's check runs the real one
    behind the shield and answers with its violation or nothing.

    Mutation: drop invariants from the stand-in → the validator has no rule to check."""
    from refactory_dsh import nn

    _, mode = _built(project)
    instance = mode()
    assert instance.protected_nodes() == ("look",)
    assert [node.id for node in instance.insertable()] == ["extra"]
    [invariant] = instance.invariants()
    assert (invariant.name, invariant.description) == ("look-stays", "the look step is never removed")
    state = instance.state_dict()
    assert invariant.check(instance.graph(), state) is None
    said = invariant.check(nn.Graph(), state)
    assert said.startswith("look is gone") and "shielded 1" in said and f"pid {os.getpid()}," not in said


def test_a_built_modes_calls_are_resolved_behind_the_shield_and_the_outer_loop_gets_the_real_class(
        project, stand_in_shield, capsys):
    """Validation resolves a built mode's step targets behind the shield (V8), never by
    importing its package here; the outer loop, which edits and loads a mode's source in
    its own process, is handed the real class, and says so once.

    Mutation: resolve the target here → the import guard refuses it and V8 reports it."""
    from refactory_dsh import nn, shielded_package

    name, mode = _built(project)
    instance = mode()
    found = nn.validate_state(instance.state_dict(), invariants=instance.invariants(), resolve_calls=True)
    assert [issue for issue in found if issue.code == "V8"] == []
    assert not [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]
    state = instance.state_dict()
    state["graph"]["nodes"]["look"]["call"] = f"refactory_packages.{name}.mode:missing"
    assert "V8" in [issue.code for issue in nn.validate_state(state, resolve_calls=True)]
    real = shielded_package.in_process(mode)
    assert real is not mode and real.__module__ == mode.__module__
    assert f"refactory_packages.{name}.mode" in sys.modules
    assert "outside the shield" in capsys.readouterr().err
    again = registry.resolve(project, f"{name}/built")[1]
    assert not hasattr(again, shielded_package.ROOT_ATTRIBUTE), "the registry handed out a stand-in again"
    shielded_package._in_process.discard(name)


def test_no_other_road_imports_a_built_package_here(project, stand_in_shield):
    """A module of a package that loads behind the shield cannot be imported in the
    driver's process by any other road: a direct import, a callable's target, a Task
    reference. Each is refused with the reason.

    Mutation: drop install_guard from registry._load and nn.resolve → the module is
    imported here and its top level runs."""
    import importlib

    from refactory_dsh.nn.resolve import ResolutionError, resolve
    from refactory_dsh.task import TaskError, load_task

    name, _ = _built(project)
    with pytest.raises(ImportError, match="only behind the shield"):
        importlib.import_module(f"refactory_packages.{name}.mode")
    with pytest.raises((ResolutionError, ImportError), match="only behind the shield"):
        resolve(f"refactory_packages.{name}.mode:look")
    with pytest.raises(TaskError, match="only behind the shield"):
        load_task(f"refactory_packages.{name}.mode:Built")
    assert not [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]


def test_a_package_still_being_built_loads_behind_the_shield_too(tmp_path, monkeypatch, stand_in_shield):
    """Create's view of the package it is building lies in create's run folder and has no
    ``.origin.json`` yet: it is model-written all the same, and loads as a built one does.

    Mutation: drop in_a_run from shielded_package.wanted → it is imported in process."""
    run = tmp_path / "create-run"
    (run / ".refactory").mkdir(parents=True)
    (run / ".refactory" / "run-config.json").write_text("{}")
    view = run / "accept" / "a1"
    view.mkdir(parents=True)
    monkeypatch.setenv("REFACTORY_PROJECT", str(view))
    name = _written(view)
    (registry.workspace_root(view) / name / registry.ORIGIN).unlink()
    mode = registry.resolve(view, f"{name}/built")[1]
    top = json.loads(mode().state_dict()["knobs"]["top"]["spec"]["default"])
    assert top["shielded"] == "1" and top["pid"] != os.getpid()
    assert not [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]


def test_a_step_cannot_change_the_record_that_decides_its_runs_shield(project, tmp_path, stand_in_shield,
                                                                   monkeypatch):
    """A step that rewrites its run's confinement record (to grant later steps the network
    and a credential variable) is failed and the record put back. (With a real shield the
    record is read only to it as well; this check also holds where nothing can be.)

    Mutation: drop records_restored from the walker → the forged record stays and the
    next step is shielded by it."""
    _, mode = _built(project)
    monkeypatch.setenv("SBD_FORGE", "confine.json")
    run = tmp_path / "run"
    instance = mode()
    result = instance.evaluate(run)
    assert not result.exit_ok and "changed the run's own record (confine.json)" in str(result.error)
    found = run_confine.find(run)
    assert found is not None and found.network is False and found.granted_secrets == ()
    assert _seen(run)["forged"] is True  # the stand-in shield stops nothing: the check did


def test_a_worktree_record_earns_a_writable_folder_only_where_worktrees_are_kept(tmp_path, monkeypatch):
    """A mode that changes a repository writes its run's worktree record from its own first
    step, so the record cannot be trusted to name any folder: a step may write the folder
    it names only under refactory's own worktrees folder or inside the run.

    Mutation: drop the bound in _worktree_of → a record naming the home grants it."""
    from refactory_dsh.invocations import WORKTREE_RECORD

    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "rf-home"))
    run = tmp_path / "run"
    (run / ".refactory").mkdir(parents=True)
    kept = tmp_path / "rf-home" / "worktrees" / "target-1" / "run-1"
    for named, granted in ((kept, [kept]), (tmp_path / "person-home", []), (Path("/"), [])):
        (run / WORKTREE_RECORD).write_text(json.dumps({"path": str(named), "target": str(tmp_path / "repo")}))
        assert run_confine._worktree_of(run)[1] == granted, named


def test_a_built_packages_own_failure_is_said_not_run_here(project, stand_in_shield):
    """A package that fails to import behind the shield is a package that cannot be
    loaded, with its own words; and a score() that raises is a failed run.

    Mutation: swallow the child's error → the load 'succeeds' with nothing."""
    from refactory_dsh.nn.package import PackageError

    name = _written(project)
    source = registry.workspace_root(project) / name / "mode.py"
    source.write_text(source.read_text() + "\nraise ValueError('boom at the top level')\n")
    with pytest.raises(PackageError, match="boom at the top level"):
        registry.resolve(project, f"{name}/built")


def test_a_shield_that_cannot_start_the_op_is_said(project, tmp_path, stand_in_shield, monkeypatch):
    """Mutation: drop stderr_tail from the walker's message → the shield's reason is lost."""
    _, mode = _built(project)
    instance = mode()
    monkeypatch.setattr(run_confine, "require_shield", lambda confinement: None)
    monkeypatch.setattr(run_confine, "code_runner", lambda workdir, **kw: (
        ("/bin/sh", "-c", "echo 'refactory-shield: cannot cover /x' >&2; exit 97", "--"), {}))
    result = instance.evaluate(tmp_path / "run")
    assert not result.exit_ok
    assert "refactory-shield: cannot cover /x" in str(result.error)


def test_the_spines_node_runner_runs_the_op_again_behind_the_shield(project, tmp_path, monkeypatch, capfd):
    """`run._run_shielded` runs the node behind the shield's prefix (a stand-in here) and
    answers with its exit code; a shield that could not start it is a failure with the
    marker the spine keeps.

    Mutation: drop SHIELDED_ENV from the child's environment → it would shield itself again."""
    name = _written(project)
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


def test_the_spines_shield_runner_leads_a_group_of_its_own_that_a_watched_run_records(
        project, tmp_path, monkeypatch, capfd):
    """`run._run_shielded` starts the shield's ``seatbelt`` runner leading a process group
    of its own, as `op_child.start_shielded` does: the step is the runner's background
    job, and the runner stops what the step leaves running only in a group it leads. A
    watched run records that group, so it can end it even when the node command is killed
    outright (`activity.end_recorded`). Every other arm stays in the node command's group,
    so a stop or a kill sent to that group reaches it as before
    (`run_confine.leads_group`).

    Mutation: start the seatbelt runner in the node command's own group → the stand-in
    reports it joined that group; start every runner in a group of its own → the Linux
    arm's stand-in leads one."""
    from refactory_dsh import activity

    run = _declared(tmp_path / "run")
    watch = tmp_path / "watch"
    monkeypatch.setenv(run_module.WORKDIR_ENV, str(run))
    monkeypatch.setenv(activity.WATCH_ENV, str(watch))
    monkeypatch.chdir(run)
    stand_in = (sys.executable, "-c",
                "import json, os, sys, time\n"
                "watched = os.path.join(os.environ['REFACTORY_RUN_WATCH'], 'processes', f'{os.getpid()}.json')\n"
                "for _ in range(500):\n"  # written just after it starts
                "    if os.path.exists(watched):\n"
                "        break\n"
                "    time.sleep(0.01)\n"
                "print(json.dumps({'leads': os.getpgrp() == os.getpid(),\n"
                "                  'recorded': os.path.exists(watched) and json.load(open(watched))['group']}))\n",
                "refactory-shield", "seatbelt", "--")
    assert run_module._run_shielded((stand_in, {}), ["refactory_packages.x.mode:look", "--node", "look"]) == 0
    seen = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
    assert seen["leads"] is True, seen
    assert seen["recorded"] not in (False, None), seen
    assert not list((watch / activity.PROCESSES).glob("*.json")), "the record outlived the runner"
    linux_arm = (sys.executable, "-c", "import json, os\nprint(json.dumps({'leads': os.getpgrp() == os.getpid()}))\n",
                 "refactory-shield", "landlock-restrict", "--")
    assert run_module._run_shielded((linux_arm, {}), ["refactory_packages.x.mode:look", "--node", "look"]) == 0
    seen = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
    assert seen["leads"] is False, seen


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
    # Placeholders: no process the package's code can see was started with them.
    monkeypatch.setenv("SBD_FAKE_API_KEY", MARK)
    monkeypatch.setenv("SBD_SERVICE_TOKEN", MARK)
    # A provider's own key variable, which the run's settings name and no pattern knows.
    monkeypatch.setenv("SBD_GATEWAY", MARK)
    monkeypatch.setenv("REFACTORY_WORKER_CONTEXT",
                       json.dumps({"provider_config": {"gateway": {"apiKeyEnv": "SBD_GATEWAY"}}}))
    # Outside the run and outside /tmp (the shield gives the code a /tmp of its own, where
    # a write would land and vanish).
    outside = Path("/var/tmp") / f"refactory-sbd-{uuid.uuid4().hex}.txt"
    request.addfinalizer(lambda: outside.unlink(missing_ok=True))
    monkeypatch.setenv(PROBE, json.dumps([str(p) for p in (*secret, account, plain)]))
    monkeypatch.setenv("SBD_WRITE", str(outside))
    return {"secret": [str(p) for p in (*secret, account)], "plain": str(plain), "outside": outside}


def _assert_walled_off(seen: dict[str, Any], keys: dict[str, Any], *, op: bool = True) -> None:
    assert seen["shielded"] == "1"
    assert {path: seen["seen"][path] for path in keys["secret"]} == dict.fromkeys(keys["secret"], False)
    assert seen["seen"][keys["plain"]] is True, "an ordinary file stays readable"
    # A PID namespace of its own, and nothing in it (bubblewrap's own process 1 included)
    # was started with a credential variable: /proc/*/environ names none.
    assert seen["environ_names"] == [] and seen["processes"] < 20, seen
    # Nor was its own process, and no frame that called it holds a copy of one.
    assert seen["started_with"] == [] and seen["frames"] == [], seen
    if op:
        assert seen["wrote_outside"] is False and not keys["outside"].exists()
        assert seen["secret_names"] == []


@needs_shield
def test_shielded_on_the_walker_no_code_of_the_package_can_read_the_keys(project, tmp_path, keys):
    """The module's top level, build(), score() and the op: none reads a key file.

    Mutation: drop the shielded_package gate from registry._load → the top level, build
    and score read every key; drop the code_runner call in _run_op_timed → the op does."""
    _, mode = _built(project)
    run = tmp_path / "run"
    instance = mode()
    result = instance.evaluate(run)
    assert result.exit_ok, result.error
    assert result.score == 0.75 and result.facts.get("looked") == "yes"
    for place, seen in _places(instance, run).items():
        _assert_walled_off(seen, keys, op=place == "op")


@needs_shield
@pytest.mark.parametrize("origin", UNMARKED)
def test_shielded_a_package_without_the_mark_that_a_model_wrote_cannot_read_the_keys(
        project, tmp_path, keys, origin):
    """A package create built before 0.6.0, and a draft a run delivered, are code a model
    wrote though nothing marked them ``confined``: the module's top level, build(),
    score() and the op read no key file, as a marked package's cannot.

    Mutation: ask only for the ``confined`` mark in is_built → each place reads every key."""
    _, mode = _built(project, origin)
    run = tmp_path / "run"
    instance = mode()
    result = instance.evaluate(run)
    assert result.exit_ok, result.error
    for place, seen in _places(instance, run).items():
        _assert_walled_off(seen, keys, op=place == "op")


@needs_shield
def test_shielded_a_step_cannot_write_its_runs_confinement_record(project, tmp_path, keys, monkeypatch):
    """Behind the real shield the record is read only to the step: the write fails where it
    is made, the record is as it was, and the step's own outputs are written.

    Mutation: drop keep_records from code_runner → the write succeeds (and only the
    walker's check afterwards catches it)."""
    _, mode = _built(project)
    monkeypatch.setenv("SBD_FORGE", "confine.json")
    run = tmp_path / "run"
    instance = mode()
    result = instance.evaluate(run)
    assert result.exit_ok, result.error
    assert _seen(run)["forged"] is False
    assert run_confine.find(run).network is False and result.facts.get("looked") == "yes"


@needs_shield
def test_shielded_on_the_spines_node_runner_an_op_cannot_read_the_keys(project, tmp_path, keys):
    """Mutation: drop the code_runner call in run.main → every key file is read."""
    name = _written(project)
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
    name = _written(project)
    run = tmp_path / "smoke"
    result = sandbox.smoke(f"{name}/built", run, project=project,
                           env={PROBE: os.environ[PROBE], "SBD_WRITE": os.environ["SBD_WRITE"]})
    assert result.ok and result.payload.get("exit_ok"), (result.stdout, result.stderr)
    assert result.payload.get("score") == 0.75
    _assert_walled_off(_seen(run), keys)
    _assert_walled_off(json.loads((run / "scored.json").read_text()), keys, op=False)
