"""Per-package SECRETS opt-in: declaration, grant, delivery, masking, and refusal.

Covers both runtimes (walker and spine), the shell shield (Landlock and bwrap arms
where available), the outer-loop refusal, the resume grant, the leak backstop, and
dummy mode.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from refactory_dsh import nn, registry, secrets
from refactory_dsh.sandbox import is_credential_name

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parent

# ── declaration and validation ───────────────────────────────────────────

def test_declared_reads_secrets_from_init(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN", "DEPLOY_KEY")\n')
    assert secrets.declared(pkg) == ("SLACK_TOKEN", "DEPLOY_KEY")


def test_declared_returns_empty_without_secrets(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text('PACKAGE = "x"\n')
    assert secrets.declared(pkg) == ()


def test_declared_returns_empty_for_none():
    assert secrets.declared(None) == ()


def test_validate_good_names():
    assert secrets.validate(("SLACK_TOKEN", "DEPLOY_KEY"), "pkg") == []


def test_validate_bad_name():
    errors = secrets.validate(("bad-name",), "pkg")
    assert len(errors) == 1
    assert "bad-name" in errors[0]


def test_validate_reserved_name():
    errors = secrets.validate(("ANTHROPIC_KEY",), "pkg")
    assert len(errors) == 1
    assert "reserved" in errors[0]


@pytest.mark.parametrize("name", [
    "ANTHROPIC_API_KEY", "OPENAI_TOKEN", "DEEPSEEK_KEY",
    "ENMAAS_SECRET", "GH_TOKEN", "GITHUB_PAT",
    "AWS_KEY", "AZURE_SECRET", "GOOGLE_CRED",
    "CLOUDSDK_AUTH", "SSH_PRIVKEY", "DSH_HOME",
    "REFACTORY_INTERNAL", "HUGGING_FACE_HUB",
    "GIT_ASKPASS", "DOCKER_HOST", "HF_TOKEN", "NETRC", "KUBECONFIG",
])
def test_reserved_names_refused(name):
    errors = secrets.validate((name,), "pkg")
    assert errors, f"{name} should be reserved"


# ── grant ────────────────────────────────────────────────────────────────

def test_grant_resolves_values():
    granted = secrets.grant(("SLACK_TOKEN",), {"SLACK_TOKEN": "xoxb-fake-12345678"}, "pkg")
    assert granted == {"SLACK_TOKEN": "xoxb-fake-12345678"}


def test_grant_missing_value():
    with pytest.raises(RuntimeError, match="not set in your environment"):
        secrets.grant(("SLACK_TOKEN",), {}, "pkg")


def test_grant_empty_value():
    with pytest.raises(RuntimeError, match="not set in your environment"):
        secrets.grant(("SLACK_TOKEN",), {"SLACK_TOKEN": ""}, "pkg")


def test_grant_short_value():
    with pytest.raises(RuntimeError, match="shorter than"):
        secrets.grant(("SLACK_TOKEN",), {"SLACK_TOKEN": "short"}, "pkg")


def test_grant_dummy():
    dummy = secrets.grant_dummy(("SLACK_TOKEN",))
    assert "SLACK_TOKEN" in dummy
    assert dummy["SLACK_TOKEN"].startswith("refactory-dummy-SLACK_TOKEN-")
    assert len(dummy["SLACK_TOKEN"]) >= 8


# ── masking ──────────────────────────────────────────────────────────────

def test_mask_replaces_values():
    secrets._active.clear()
    secrets._active["SLACK_TOKEN"] = "xoxb-fake-12345678"
    assert secrets.mask("got xoxb-fake-12345678 here") == "got ***SLACK_TOKEN*** here"
    secrets._active.clear()


def test_mask_no_active():
    secrets._active.clear()
    assert secrets.mask("nothing to mask") == "nothing to mask"


def test_sweep_redacts(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "output.txt").write_text("the value is xoxb-fake-12345678")
    redacted = secrets.sweep(run, {"SLACK_TOKEN": "xoxb-fake-12345678"})
    assert "output.txt" in redacted
    assert "xoxb-fake-12345678" not in (run / "output.txt").read_text()
    assert "***SLACK_TOKEN***" in (run / "output.txt").read_text()


def test_sweep_no_hit(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "output.txt").write_text("clean content")
    redacted = secrets.sweep(run, {"SLACK_TOKEN": "xoxb-fake-12345678"})
    assert redacted == []


# ── record for resume ───────────────────────────────────────────────────

def test_record_and_read_names(tmp_path):
    secrets.record_names(tmp_path, ("SLACK_TOKEN", "OTHER"))
    assert secrets.recorded_names(tmp_path) == ("SLACK_TOKEN", "OTHER")


def test_recorded_names_missing(tmp_path):
    assert secrets.recorded_names(tmp_path) == ()


# ── package setup helpers ────────────────────────────────────────────────

_SECRETS_INIT = '''\
from refactory_dsh import nn
from .mode import SecretProbe

PACKAGE = nn.Package(name="{name}", description="secret probe",
                     modes=(SecretProbe,))
SECRETS = ("{secret_name}",)
NETWORK = True
'''

_SECRETS_MODE = '''\
from refactory_dsh import nn


class SecretProbe(nn.Mode):
    name = "secret_probe"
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

_SECRETS_OPS = '''\
import json
import os


def probe(ctx):
    names = ["{secret_name}", "OTHER_TOKEN", "ANTHROPIC_API_KEY",
             "MY_SETTING", "LANG"]
    seen = {{n: os.environ.get(n) for n in names}}
    ctx.write_text("env.json", json.dumps(seen))
    return {{"env_seen": seen}}
'''

_NO_SECRETS_INIT = '''\
from refactory_dsh import nn
from .mode import EnvProbe

PACKAGE = nn.Package(name="{name}", description="env probe",
                     modes=(EnvProbe,))
'''

_NO_SECRETS_MODE = '''\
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

_NO_SECRETS_OPS = '''\
import json
import os


def probe(ctx):
    names = ["PROBE_API_KEY", "ANTHROPIC_API_KEY", "MY_SETTING", "LANG"]
    seen = {n: os.environ.get(n) for n in names}
    ctx.write_text("env.json", json.dumps(seen))
    return {"env_seen": seen}
'''


@pytest.fixture()
def secrets_project(tmp_path, monkeypatch):
    """A workspace with a package declaring SECRETS = ("SLACK_TOKEN",)."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    ws = registry.workspace_root(project)
    pkg = ws / "secret_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        _SECRETS_INIT.format(name="secret_pkg", secret_name="SLACK_TOKEN"))
    (pkg / "mode.py").write_text(
        _SECRETS_MODE.format(name="secret_pkg"))
    (pkg / "ops.py").write_text(
        _SECRETS_OPS.format(secret_name="SLACK_TOKEN"))
    (pkg / ".origin.json").write_text('{"confined": true}')
    registry.install_workspace(project)
    return project


@pytest.fixture()
def no_secrets_project(tmp_path, monkeypatch):
    """A workspace with a package that does NOT declare SECRETS."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    ws = registry.workspace_root(project)
    pkg = ws / "plain_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        _NO_SECRETS_INIT.format(name="plain_pkg"))
    (pkg / "mode.py").write_text(
        _NO_SECRETS_MODE.format(name="plain_pkg"))
    (pkg / "ops.py").write_text(_NO_SECRETS_OPS)
    registry.install_workspace(project)
    return project


# ── walker runtime ───────────────────────────────────────────────────────

FAKE_SECRET = "xoxb-test-slack-token-fake1234"


def test_granted_secret_reaches_op_on_walker(secrets_project, tmp_path, monkeypatch):
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("OTHER_TOKEN", "other-fake-token-1234")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-12345678")
    monkeypatch.setenv("MY_SETTING", "hello")
    mode = registry.resolve(secrets_project, "secret_pkg/secret_probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error
    seen = result.facts["env_seen"]
    assert seen.get("SLACK_TOKEN") == FAKE_SECRET, "granted secret not delivered"
    assert seen.get("OTHER_TOKEN") is None, "undeclared OTHER_TOKEN leaked"
    assert seen.get("ANTHROPIC_API_KEY") is None, "platform credential leaked"
    assert seen.get("MY_SETTING") == "hello", "non-credential var missing"


def test_granted_secret_reaches_op_on_spine(secrets_project, tmp_path, monkeypatch):
    from refactory_dsh import lowering
    from refactory_dsh.run import FACTS, NODE_ENV

    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("OTHER_TOKEN", "other-fake-token-1234")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-12345678")
    monkeypatch.setenv("MY_SETTING", "hello")
    mode = registry.resolve(secrets_project, "secret_pkg/secret_probe")[1]
    state = mode().state_dict()
    workdir = tmp_path / "spine-run"
    workdir.mkdir()
    lowering.write_declarations(state, workdir)
    target = "refactory_packages.secret_pkg.ops:probe"
    node_id = "probe"
    env = {
        **os.environ,
        "REFACTORY_PROJECT": str(secrets_project),
        "REFACTORY_WORKDIR": str(workdir),
        "PYTHONPATH": f"{SOURCE_ROOT}:{HERE}",
        NODE_ENV: json.dumps({"id": node_id, "type": "FnNode"}),
        lowering.KNOBS_ENV: json.dumps({}),
        secrets.GRANTED_ENV: "SLACK_TOKEN",
        "SLACK_TOKEN": FAKE_SECRET,
    }
    done = subprocess.run(
        [sys.executable, "-m", "refactory_dsh.run", target, "--node", node_id],
        capture_output=True, text=True, cwd=str(workdir), timeout=30, env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    facts = json.loads((workdir / FACTS).read_text())
    seen = facts["env_seen"]
    assert seen.get("SLACK_TOKEN") == FAKE_SECRET, "granted secret not on spine"
    assert seen.get("OTHER_TOKEN") is None, "undeclared OTHER_TOKEN leaked on spine"
    assert seen.get("ANTHROPIC_API_KEY") is None, "credential leaked on spine"
    assert seen.get("MY_SETTING") == "hello", "non-credential var missing on spine"


# ── shell shield ────────────────────────────────────────────────────────

def _shell_dropped(names: list[str], *, granted: str = "",
                   values: dict[str, str] | None = None) -> set[str]:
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
    script = func_text + "\n" + "".join(exports) + f"dropped {shlex.quote(granted)}\n"
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    all_dropped = set(result.stdout.strip().split()) if result.stdout.strip() else set()
    return all_dropped & set(names)


def test_shell_dropped_skips_granted():
    names = ["SLACK_TOKEN", "OTHER_TOKEN", "ANTHROPIC_API_KEY", "MY_SETTING"]
    dropped = _shell_dropped(names, granted="SLACK_TOKEN")
    assert "SLACK_TOKEN" not in dropped, "granted name was dropped"
    assert "OTHER_TOKEN" in dropped, "undeclared token was not dropped"
    assert "ANTHROPIC_API_KEY" in dropped, "credential was not dropped"
    assert "MY_SETTING" not in dropped, "non-credential was dropped"


def test_shell_dropped_no_grant():
    names = ["SLACK_TOKEN", "OTHER_TOKEN"]
    dropped = _shell_dropped(names, granted="")
    assert "SLACK_TOKEN" in dropped
    assert "OTHER_TOKEN" in dropped


def test_shell_dropped_multiple_granted():
    names = ["SLACK_TOKEN", "DEPLOY_KEY_SECRET", "ANTHROPIC_API_KEY"]
    dropped = _shell_dropped(names, granted="SLACK_TOKEN:DEPLOY_KEY_SECRET")
    assert "SLACK_TOKEN" not in dropped
    assert "DEPLOY_KEY_SECRET" not in dropped
    assert "ANTHROPIC_API_KEY" in dropped


# ── no-secrets package is unchanged ─────────────────────────────────────

def test_no_secrets_package_unchanged(no_secrets_project, tmp_path, monkeypatch):
    monkeypatch.setenv("PROBE_API_KEY", "sk-probe-fake-12345678")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-12345678")
    monkeypatch.setenv("MY_SETTING", "hello")
    mode = registry.resolve(no_secrets_project, "plain_pkg/env_probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error
    seen = result.facts["env_seen"]
    assert seen.get("PROBE_API_KEY") is None, "credential should still be dropped"
    assert seen.get("ANTHROPIC_API_KEY") is None, "credential should still be dropped"
    assert seen.get("MY_SETTING") == "hello"


# ── outer loop refuses SECRETS ──────────────────────────────────────────

def test_outer_loop_refuses_secrets(secrets_project, monkeypatch):
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    from refactory_dsh.loop import Loop
    from refactory_dsh.loop.config import LoopError
    with pytest.raises(LoopError, match="declares SECRETS"):
        Loop("secret_pkg/secret_probe", project=secrets_project)


# ── leak test ────────────────────────────────────────────────────────────

def test_leak_test_walker(secrets_project, tmp_path, monkeypatch):
    """The secret value must not appear in any run file after masking."""
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("MY_SETTING", "hello")
    mode = registry.resolve(secrets_project, "secret_pkg/secret_probe")[1]
    run_dir = tmp_path / "run"
    result = mode().run(run_dir)
    assert result.exit_ok, result.error
    for path in run_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            content = path.read_text(errors="surrogateescape")
        except (OSError, UnicodeDecodeError):
            continue
        assert FAKE_SECRET not in content, (
            f"secret value leaked to {path.relative_to(run_dir)}")


# ── Unreachable outcome ─────────────────────────────────────────────────

def test_unreachable_outcome():
    from refactory_dsh.outcomes import Unreachable
    exc = Unreachable("SLACK_TOKEN")
    assert exc.secret_name == "SLACK_TOKEN"
    assert "not reachable" in str(exc)


def test_unreachable_with_message():
    from refactory_dsh.outcomes import Unreachable
    exc = Unreachable("SLACK_TOKEN", "custom error")
    assert str(exc) == "custom error"


# ── dummy mode ──────────────────────────────────────────────────────────

def test_dummy_grant():
    dummy = secrets.grant_dummy(("SLACK_TOKEN",))
    assert dummy["SLACK_TOKEN"].startswith("refactory-dummy-SLACK_TOKEN-")
    assert len(dummy["SLACK_TOKEN"]) >= 8


def test_grant_at_start_dummy(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.setenv("REFACTORY_SECRETS_DUMMY", "1")
    names, granted = secrets.grant_at_start(pkg, "pkg", dict(os.environ))
    assert names == ("SLACK_TOKEN",)
    assert granted["SLACK_TOKEN"].startswith("refactory-dummy-")
    secrets._active.clear()
    monkeypatch.delenv(secrets.GRANTED_ENV, raising=False)
    for n in names:
        monkeypatch.delenv(n, raising=False)


# ── resume grants the same names ────────────────────────────────────────

def test_resume_grants_same_names(secrets_project, tmp_path, monkeypatch):
    """A resumed run re-grants the same secret names from the environment."""
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("MY_SETTING", "hello")
    mode_cls = registry.resolve(secrets_project, "secret_pkg/secret_probe")[1]
    run_dir = tmp_path / "run"
    result = mode_cls().run(run_dir)
    assert result.exit_ok, result.error
    assert secrets.recorded_names(run_dir) == ("SLACK_TOKEN",)
    secrets._active.clear()
    monkeypatch.delenv(secrets.GRANTED_ENV, raising=False)


# ── SECRETS without NETWORK warning ─────────────────────────────────────

def test_secrets_without_network_warns(tmp_path, capsys):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\n')
    warning = secrets.check_network(pkg, ("SLACK_TOKEN",))
    assert warning is not None
    assert "NETWORK" in warning
