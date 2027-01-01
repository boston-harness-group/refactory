"""Package ops never see credential-like environment variables.

Both runtimes — the walker's forkserver child and the spine's
``python -m refactory_dsh.run`` — strip credentials from a package op's
environment before the callable runs.  Platform ops (``refactory_dsh.*``)
keep them.

The parity test verifies that Python's ``is_credential_name`` and the shell's
``dropped()`` agree on every name, so there is one rule for both runtimes.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import nn, package_env, registry, sandbox
from refactory_dsh.sandbox import drop_credentials, is_credential_name

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parent

# ── credential detection ────────────────────────────────────────────────

_CREDENTIAL_NAMES = [
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GH_TOKEN", "GITHUB_TOKEN",
    "AWS_SECRET_ACCESS_KEY", "SSH_AUTH_SOCK", "DSH_HOME", "HF_TOKEN",
    "MY_SECRET_KEY", "DOCKER_HOST", "NETRC", "KRB5CCNAME",
    "SOME_PASSWORD", "SOME_PASSWD", "MY_CREDENTIAL", "BASIC_AUTH",
    "SOMETHING_AUTH_HEADER", "SOME_APIKEY", "GIT_ASKPASS",
    "GIT_CONFIG_PARAMETERS", "GOOGLE_APPLICATION_CREDENTIALS",
    "KUBECONFIG", "CONTAINER_HOST", "XDG_RUNTIME_DIR", "DISPLAY",
    "REFACTORY_MODEL_DSH_HOME",
]

_SAFE_NAMES = [
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "MY_SETTING",
    "REFACTORY_WORKDIR", "PYTHONPATH", "VIRTUAL_ENV",
]


@pytest.mark.parametrize("name", _CREDENTIAL_NAMES)
def test_credential_names_are_detected(name):
    assert is_credential_name(name), f"{name} should be detected as a credential"


@pytest.mark.parametrize("name", _SAFE_NAMES)
def test_safe_names_are_not_detected(name):
    assert not is_credential_name(name), f"{name} should not be detected as a credential"


def test_drop_credentials_strips_names_and_url_userinfo():
    env = {
        "PATH": "/usr/bin",
        "HOME": "/home/x",
        "MY_SETTING": "value",
        "PROBE_API_KEY": "sk-probe",
        "ANTHROPIC_API_KEY": "sk-ant",
        "GH_TOKEN": "ghp_xxx",
        "SAFE_URL": "https://example.com/path",
        "CRED_URL": "https://user:pass@example.com/path",
        "LANG": "en_US.UTF-8",
    }
    cleaned = drop_credentials(env)
    assert cleaned["PATH"] == "/usr/bin"
    assert cleaned["HOME"] == "/home/x"
    assert cleaned["MY_SETTING"] == "value"
    assert cleaned["LANG"] == "en_US.UTF-8"
    assert cleaned["SAFE_URL"] == "https://example.com/path"
    assert "PROBE_API_KEY" not in cleaned
    assert "ANTHROPIC_API_KEY" not in cleaned
    assert "GH_TOKEN" not in cleaned
    assert "CRED_URL" not in cleaned


# ── parity with run_shield.sh ────────────────────────────────────────────

def _shell_dropped(names: list[str], *, values: dict[str, str] | None = None) -> set[str]:
    """Ask run_shield.sh's ``dropped()`` which of *names* it would drop."""
    shield = SOURCE_ROOT / "refactory_dsh" / "run_shield.sh"
    if not shield.exists():
        pytest.skip("run_shield.sh not found")
    vals = values or {}
    exports = []
    for n in names:
        if n == "PATH":
            continue
        v = vals.get(n, "test_value")
        exports.append(f"export {n}={shlex.quote(v)}\n")
    func_body = Path(shield).read_text()
    start = func_body.index("dropped()")
    end = func_body.index("\n}\n", start) + 3
    func_text = func_body[start:end]
    script = func_text + "\n" + "".join(exports) + "dropped\n"
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    all_dropped = set(result.stdout.strip().split()) if result.stdout.strip() else set()
    return all_dropped & set(names)


def test_credential_parity_with_shell():
    """Python's ``is_credential_name`` and the shell's ``dropped()`` agree on the
    same names.  The shell is the other source; this test fails if they diverge."""
    names_to_test = _CREDENTIAL_NAMES + _SAFE_NAMES + [
        "GIT_SSH_COMMAND", "AZURE_CLIENT_SECRET", "CLOUDSDK_AUTH_TOKEN",
        "WAYLAND_DISPLAY", "TMUX", "DBUS_SESSION_BUS_ADDRESS",
        "GPG_AGENT_INFO", "HUGGING_FACE_HUB_TOKEN", "OPENAI_ORG_ID",
        "REFACTORY_HOME", "REFACTORY_KNOBS", "DSH_WORKFLOW_NODE",
    ]
    shell_dropped = _shell_dropped(names_to_test)
    python_dropped = {n for n in names_to_test if is_credential_name(n)}
    missing_in_python = shell_dropped - python_dropped
    extra_in_python = python_dropped - shell_dropped
    assert not missing_in_python, (
        f"shell drops these but Python does not: {sorted(missing_in_python)}"
    )
    assert not extra_in_python, (
        f"Python drops these but shell does not: {sorted(extra_in_python)}"
    )


def test_url_userinfo_parity_with_shell():
    """The URL-with-credentials rule matches between Python and shell."""
    names = ["SAFE_URL", "CRED_URL"]
    values = {"SAFE_URL": "https://example.com/path",
              "CRED_URL": "https://user:pass@example.com/path"}
    shell_dropped = _shell_dropped(names, values=values)
    assert "CRED_URL" in shell_dropped
    assert "SAFE_URL" not in shell_dropped
    cleaned = drop_credentials(values)
    assert "CRED_URL" not in cleaned
    assert "SAFE_URL" in cleaned


def _shell_functions() -> str:
    """run_shield.sh's ``dropped()`` and ``scrub()``, as the runner defines them."""
    text = (SOURCE_ROOT / "refactory_dsh" / "run_shield.sh").read_text()
    start = text.index("dropped() {")
    return text[start:text.index("\n}\n", text.index("scrub() {", start)) + 3]


@pytest.mark.parametrize("shell", ["/bin/bash", "bash"])
def test_a_name_that_is_no_identifier_drops_nothing_less_and_is_taken_out(shell, tmp_path):
    """An environment name that is no shell identifier (``A[1]``, ``X_TOKEN[1]``): macOS's
    bash 3.2 lists it, reads ``${!name}`` of it as an element of an unset array (fatal under
    ``set -u``) and cannot unset it, but hands it on. ``dropped()`` still names every
    credential variable, those that sort after such a name included, and agrees with
    Python's rule on it; ``scrub()`` takes it out of what the command is started with.

    Mutation: read ``${!name}`` for every name again → under bash 3.2 the function aborts
    at ``A[1]`` and ``ZZ_TOKEN`` stays; unset a non-identifier instead of ``env -u`` →
    ``X_TOKEN[1]`` reaches the command."""
    import shutil

    if shutil.which(shell) is None:
        pytest.skip(f"no {shell} here")
    listed = subprocess.run([shell, "-c", "compgen -e"], env={"A[1]": "x"}, capture_output=True,
                            text=True, timeout=10).stdout.split()
    if "A[1]" not in listed:
        pytest.skip(f"{shell} does not list a name that is no identifier (bash 4 and later keep "
                    "them apart); this is macOS's bash 3.2 behaviour, which the Seatbelt arm runs")
    env = {"PATH": os.environ["PATH"], "A[1]": "https://user:pass@example.com/x", "ZZZ[1]": "plain",
           "X_TOKEN[1]": "s", "HF_TOKEN": "x", "OPENAI_API_KEY": "y", "ZZ_TOKEN": "q", "PLAIN": "1"}
    script = ("set -u\n" + _shell_functions() + "\necho dropped:; dropped ''\n"
              "scrub ''\necho started:\n"
              '/usr/bin/env ${strip[@]+"${strip[@]}"} /usr/bin/env\n')
    # A file the unquoted name would glob to, were it ever expanded.
    (tmp_path / "A1").write_text("")
    done = subprocess.run([shell, "-c", script], env=env, cwd=str(tmp_path), capture_output=True,
                          text=True, timeout=10)
    assert done.returncode == 0 and "unbound" not in done.stderr, done.stderr
    named, _, started = done.stdout.partition("started:\n")
    shell_dropped = set(named.split()[1:]) & set(env)
    assert shell_dropped == {"A[1]", "X_TOKEN[1]", "HF_TOKEN", "OPENAI_API_KEY", "ZZ_TOKEN"}, named
    assert shell_dropped == set(env) - set(drop_credentials(env))
    seen = {line.split("=", 1)[0] for line in started.splitlines()}
    assert not seen & shell_dropped, started
    assert {"PLAIN", "ZZZ[1]"} <= seen


# ── walker runtime ───────────────────────────────────────────────────────

_ENV_PROBE_INIT = '''\
from refactory_dsh import nn
from .mode import EnvProbe

PACKAGE = nn.Package(name="{name}", description="env probe",
                     modes=(EnvProbe,))
'''

_ENV_PROBE_MODE = '''\
from refactory_dsh import nn


class EnvProbe(nn.Mode):
    name = "env_probe"
    description = "one op that reports selected env vars"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("probe", "op",
                          call="refactory_packages.{name}.ops:probe",
                          writes=("env.json",), produces=("env_seen",)))
        return graph

    def score(self, run):
        return 1.0
'''

_ENV_PROBE_OPS = '''\
import json
import os


def probe(ctx):
    names = ["PROBE_API_KEY", "ANTHROPIC_API_KEY", "GH_TOKEN", "MY_SETTING",
             "LANG", "CRED_URL"]
    seen = {n: os.environ.get(n) for n in names}
    ctx.write_text("env.json", json.dumps(seen))
    return {"env_seen": seen}
'''


@pytest.fixture()
def env_probe_project(tmp_path, monkeypatch):
    """A minimal workspace with one package whose op reports env vars."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    ws = registry.workspace_root(project)
    pkg = ws / "env_probe"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        _ENV_PROBE_INIT.format(name="env_probe"))
    (pkg / "mode.py").write_text(
        _ENV_PROBE_MODE.format(name="env_probe"))
    (pkg / "ops.py").write_text(_ENV_PROBE_OPS)
    registry.install_workspace(project)
    return project


def test_package_op_does_not_see_credentials_on_walker(
    env_probe_project, tmp_path, monkeypatch,
):
    monkeypatch.setenv("PROBE_API_KEY", "sk-probe-fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    monkeypatch.setenv("GH_TOKEN", "ghp-fake")
    monkeypatch.setenv("MY_SETTING", "hello")
    monkeypatch.setenv("CRED_URL", "https://user:pass@example.com")
    mode = registry.resolve(env_probe_project, "env_probe/env_probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error
    seen = result.facts["env_seen"]
    assert seen.get("PROBE_API_KEY") is None, "PROBE_API_KEY leaked"
    assert seen.get("ANTHROPIC_API_KEY") is None, "ANTHROPIC_API_KEY leaked"
    assert seen.get("GH_TOKEN") is None, "GH_TOKEN leaked"
    assert seen.get("CRED_URL") is None, "CRED_URL leaked"
    assert seen.get("MY_SETTING") == "hello", "non-credential var missing"


def test_package_op_does_not_see_credentials_on_spine(
    env_probe_project, tmp_path, monkeypatch,
):
    """The spine's ``python -m refactory_dsh.run`` strips credentials from a
    package op's process, the same way the walker's forkserver child does."""
    from refactory_dsh import lowering
    from refactory_dsh.run import FACTS, NODE_ENV

    monkeypatch.setenv("PROBE_API_KEY", "sk-probe-fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    monkeypatch.setenv("GH_TOKEN", "ghp-fake")
    monkeypatch.setenv("MY_SETTING", "hello")
    monkeypatch.setenv("CRED_URL", "https://user:pass@example.com")
    mode = registry.resolve(env_probe_project, "env_probe/env_probe")[1]
    state = mode().state_dict()
    workdir = tmp_path / "spine-run"
    workdir.mkdir()
    lowering.write_declarations(state, workdir)
    target = "refactory_packages.env_probe.ops:probe"
    node_id = "probe"
    env = {
        **os.environ,
        "REFACTORY_PROJECT": str(env_probe_project),
        "REFACTORY_WORKDIR": str(workdir),
        "PYTHONPATH": f"{SOURCE_ROOT}:{HERE}",
        NODE_ENV: json.dumps({"id": node_id, "type": "FnNode"}),
        lowering.KNOBS_ENV: json.dumps({}),
    }
    done = subprocess.run(
        [sys.executable, "-m", "refactory_dsh.run", target, "--node", node_id],
        capture_output=True, text=True, cwd=str(workdir), timeout=30, env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    facts = json.loads((workdir / FACTS).read_text())
    seen = facts["env_seen"]
    assert seen.get("PROBE_API_KEY") is None, "PROBE_API_KEY leaked on spine"
    assert seen.get("ANTHROPIC_API_KEY") is None, "ANTHROPIC_API_KEY leaked on spine"
    assert seen.get("GH_TOKEN") is None, "GH_TOKEN leaked on spine"
    assert seen.get("CRED_URL") is None, "CRED_URL leaked on spine"
    assert seen.get("MY_SETTING") == "hello", "non-credential var missing on spine"


# ── platform ops keep credentials ────────────────────────────────────────

_PLATFORM_PROBE_OPS = '''\
import json
import os


def platform_probe(ctx):
    names = ["PROBE_API_KEY", "ANTHROPIC_API_KEY", "GH_TOKEN", "MY_SETTING"]
    seen = {n: os.environ.get(n) for n in names}
    ctx.write_text("env.json", json.dumps(seen))
    return {"env_seen": seen}
'''


def test_platform_op_keeps_credentials_on_walker(tmp_path, monkeypatch):
    """An op whose target is ``refactory_dsh.*`` (platform code) is not stripped."""
    monkeypatch.setenv("PROBE_API_KEY", "sk-probe-fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    monkeypatch.setenv("GH_TOKEN", "ghp-fake")
    monkeypatch.setenv("MY_SETTING", "hello")
    ops_dir = tmp_path / "platform_ops_pkg"
    ops_dir.mkdir()
    (ops_dir / "platform_probe_ops.py").write_text(_PLATFORM_PROBE_OPS)
    monkeypatch.syspath_prepend(str(ops_dir))
    sys.modules.pop("platform_probe_ops", None)
    try:
        graph = nn.Graph()
        graph.add(nn.Node("probe", "op",
                          call="platform_probe_ops:platform_probe",
                          writes=("env.json",), produces=("env_seen",)))
        result = nn.execute(graph, tmp_path / "run", knobs={})
        assert result.exit_ok, result.error
        seen = result.facts["env_seen"]
        assert seen.get("PROBE_API_KEY") == "sk-probe-fake", "platform op lost PROBE_API_KEY"
        assert seen.get("ANTHROPIC_API_KEY") == "sk-ant-fake", "platform op lost ANTHROPIC_API_KEY"
        assert seen.get("GH_TOKEN") == "ghp-fake", "platform op lost GH_TOKEN"
        assert seen.get("MY_SETTING") == "hello"
    finally:
        sys.modules.pop("platform_probe_ops", None)


def test_a_providers_declared_key_variable_is_dropped_whatever_its_name():
    """A provider names its own key variable (``apiKeyEnv`` in the run's provider_config);
    the spine hands it on to node commands for each node's worker. A package's own step
    never sees it, though its name matches no credential pattern.

    Mutation: drop declared_key_variables from drop_credentials → the step sees the key."""
    import json

    from refactory_dsh.sandbox import drop_credentials

    env = {"FOO_GATEWAY": "placeholder-not-a-key", "MY_SETTING": "hello",
           "REFACTORY_WORKER_CONTEXT": json.dumps({"provider_config": {"gw": {"apiKeyEnv": "FOO_GATEWAY"}}})}
    kept = drop_credentials(env)
    assert "FOO_GATEWAY" not in kept and kept["MY_SETTING"] == "hello"
    assert "FOO_GATEWAY" in drop_credentials({"FOO_GATEWAY": "x", "REFACTORY_WORKER_CONTEXT": "not json"})


# ── the run's model context, for an op that calls the run's model ─────────

_MODEL_PROBE_INIT = '''\
from refactory_dsh import nn
from .mode import ModelProbe

PACKAGE = nn.Package(name="model_probe", description="model context probe",
                     modes=(ModelProbe,))
'''

_MODEL_PROBE_MODE = '''\
from refactory_dsh import nn


class ModelProbe(nn.Mode):
    name = "model_probe"
    description = "two ops that report the model context they were handed"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("asks", "op", call="refactory_packages.model_probe.ops:asks",
                          writes=("asks.json",), produces=("asks_seen",)))
        graph.add(nn.Node("plain", "op", call="refactory_packages.model_probe.ops:plain",
                          writes=("plain.json",), produces=("plain_seen",)))
        graph.connect("asks", "plain")
        return graph

    def score(self, run):
        return 1.0
'''

_MODEL_PROBE_OPS = '''\
import json
import os

from refactory_dsh.op_model import uses_run_model

NAMES = ("REFACTORY_WORKER_CONTEXT", "DSH_HOME", "REFACTORY_MODEL_DSH_HOME")


def _seen(ctx, name):
    seen = {n: os.environ.get(n) for n in NAMES}
    ctx.write_text(name, json.dumps(seen))
    return seen


@uses_run_model
def asks(ctx):
    return {"asks_seen": _seen(ctx, "asks.json")}


def plain(ctx):
    return {"plain_seen": _seen(ctx, "plain.json")}
'''


@pytest.mark.parametrize("client", ["scripted", "dsh"])
def test_only_an_op_that_calls_the_run_s_model_is_handed_the_run_s_model_home_on_walker(
    tmp_path, monkeypatch, client,
):
    """A package op runs with the DSH homes dropped (they name the credential store), so a
    client it builds would resolve ``~/.dsh``, the person's default home. The walker hands
    the run's model context, which names the run's home, to an op that declares it calls
    the run's model (``op_model.uses_run_model``), as the spine hands it to every node
    command: the run's DSH client's own context, or, for a run on a scripted model, the
    run's DSH home. Any other op's environment is as it was, and both still lose the homes.

    Mutation: drop the hand-off in ``op_child`` -> ``asks`` sees no context."""
    from refactory_dsh.model import DshModelClient

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    pkg = registry.workspace_root(project) / "model_probe"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(_MODEL_PROBE_INIT)
    (pkg / "mode.py").write_text(_MODEL_PROBE_MODE)
    (pkg / "ops.py").write_text(_MODEL_PROBE_OPS)
    registry.install_workspace(project)
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    run_home = tmp_path / "run-dsh-home"
    monkeypatch.setenv("DSH_HOME", str(run_home))
    monkeypatch.setenv("REFACTORY_MODEL_DSH_HOME", str(run_home))
    model = DshModelClient(provider="fakeprov", model="fake-model") if client == "dsh" else None
    mode = registry.resolve(project, "model_probe/model_probe")[1]
    result = mode().run(tmp_path / "run", model=model)
    assert result.exit_ok, result.error
    asked, plain = result.facts["asks_seen"], result.facts["plain_seen"]
    handed = json.loads(asked["REFACTORY_WORKER_CONTEXT"])
    if client == "dsh":
        assert handed == model.context()
        assert (handed["provider"], handed["model"]) == ("fakeprov", "fake-model")
    assert handed["dsh_home"] == str(run_home.resolve())
    assert plain["REFACTORY_WORKER_CONTEXT"] is None
    for seen in (asked, plain):
        assert seen["DSH_HOME"] is None and seen["REFACTORY_MODEL_DSH_HOME"] is None
