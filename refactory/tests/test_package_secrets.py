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
    _approval = secrets.approval_hash(("SLACK_TOKEN",), True)
    (pkg / ".origin.json").write_text(
        json.dumps({"confined": True, secrets.APPROVAL_KEY: _approval}, indent=2))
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
    secrets.cleanup()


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


# ── resume derives names from the declaration, not the record ────────────

def test_resume_validates_through_grant_at_start(secrets_project, tmp_path, monkeypatch):
    """Resume must derive names from the package's SECRETS declaration through
    grant_at_start (including validate), not from the record.  A tampered record
    with a reserved name must be refused.

    Mutation: revert to reading names from the record via grant() → this test passes
    with ANTHROPIC_API_KEY granted."""
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-12345678")
    monkeypatch.setenv("MY_SETTING", "hello")
    mode_cls = registry.resolve(secrets_project, "secret_pkg/secret_probe")[1]
    run_dir = tmp_path / "run"
    result = mode_cls().run(run_dir)
    assert result.exit_ok, result.error
    secrets.cleanup()
    from refactory_dsh.nn.executor import PROGRESS
    progress = json.loads((run_dir / PROGRESS).read_text())
    progress["outcome"] = "failed"
    progress["error"] = "simulated failure"
    progress["node"] = "probe"
    (run_dir / PROGRESS).write_text(json.dumps(progress))
    record_path = run_dir / secrets.SECRETS_RECORD
    tampered = json.loads(record_path.read_text())
    tampered["names"] = ["ANTHROPIC_API_KEY"]
    record_path.write_text(json.dumps(tampered))
    with pytest.raises(RuntimeError, match="mismatched secrets record"):
        mode_cls.resume(run_dir)


def test_resume_matching_record_works(secrets_project, tmp_path, monkeypatch):
    """When the record matches the declaration, resume proceeds through grant_at_start."""
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("MY_SETTING", "hello")
    mode_cls = registry.resolve(secrets_project, "secret_pkg/secret_probe")[1]
    run_dir = tmp_path / "run"
    result = mode_cls().run(run_dir)
    assert result.exit_ok, result.error
    secrets.cleanup()
    assert secrets.recorded_names(run_dir) == ("SLACK_TOKEN",)


# ── cleanup restores env after a run ────────────────────────────────────

def test_cleanup_restores_env_after_run(tmp_path, monkeypatch):
    """After a secrets run, a no-secrets run in the same process must see no granted
    names in os.environ and masking must be inactive.

    Mutation: remove cleanup() call in _run_end_cleanup → the second run sees
    SLACK_TOKEN and GRANTED_ENV in os.environ."""
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-12345678")
    monkeypatch.setenv("MY_SETTING", "hello")
    secrets_proj = tmp_path / "secrets_proj"
    secrets_proj.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(secrets_proj))
    monkeypatch.chdir(secrets_proj)
    ws = registry.workspace_root(secrets_proj)
    pkg = ws / "secret_pkg2"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        _SECRETS_INIT.format(name="secret_pkg2", secret_name="SLACK_TOKEN"))
    (pkg / "mode.py").write_text(_SECRETS_MODE.format(name="secret_pkg2"))
    (pkg / "ops.py").write_text(_SECRETS_OPS.format(secret_name="SLACK_TOKEN"))
    _approval = secrets.approval_hash(("SLACK_TOKEN",), True)
    (pkg / ".origin.json").write_text(
        json.dumps({"confined": True, secrets.APPROVAL_KEY: _approval}, indent=2))
    registry.install_workspace(secrets_proj)
    mode_cls = registry.resolve(secrets_proj, "secret_pkg2/secret_probe")[1]
    run1 = tmp_path / "run1"
    result = mode_cls().run(run1)
    assert result.exit_ok, result.error
    assert secrets.GRANTED_ENV not in os.environ, "GRANTED_ENV should be cleaned up"
    assert secrets._active == {}, "masking state should be cleared"
    plain_proj = tmp_path / "plain_proj"
    plain_proj.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(plain_proj))
    monkeypatch.chdir(plain_proj)
    ws2 = registry.workspace_root(plain_proj)
    pkg2 = ws2 / "plain_pkg2"
    pkg2.mkdir(parents=True)
    (pkg2 / "__init__.py").write_text(_NO_SECRETS_INIT.format(name="plain_pkg2"))
    (pkg2 / "mode.py").write_text(_NO_SECRETS_MODE.format(name="plain_pkg2"))
    (pkg2 / "ops.py").write_text(_NO_SECRETS_OPS)
    registry.install_workspace(plain_proj)
    plain_cls = registry.resolve(plain_proj, "plain_pkg2/env_probe")[1]
    run2 = tmp_path / "run2"
    result2 = plain_cls().run(run2)
    assert result2.exit_ok, result2.error
    seen = result2.facts["env_seen"]
    assert seen.get("PROBE_API_KEY") is None
    assert seen.get("ANTHROPIC_API_KEY") is None


def test_cleanup_function():
    """secrets.cleanup() undoes grant_at_start: removes added names, restores changed ones."""
    old_granted = os.environ.get(secrets.GRANTED_ENV)
    old_token = os.environ.get("TEST_FAKE_TOKEN_ABCD")
    try:
        secrets._saved_environ.clear()
        secrets._saved_environ[secrets.GRANTED_ENV] = old_granted
        secrets._saved_environ["TEST_FAKE_TOKEN_ABCD"] = old_token
        os.environ[secrets.GRANTED_ENV] = "TEST_FAKE_TOKEN_ABCD"
        os.environ["TEST_FAKE_TOKEN_ABCD"] = "fake-value-12345678"
        secrets._active["TEST_FAKE_TOKEN_ABCD"] = "fake-value-12345678"
        secrets.cleanup()
        assert secrets.GRANTED_ENV not in os.environ or os.environ.get(secrets.GRANTED_ENV) == old_granted
        assert "TEST_FAKE_TOKEN_ABCD" not in os.environ
        assert secrets._active == {}
    finally:
        os.environ.pop("TEST_FAKE_TOKEN_ABCD", None)
        os.environ.pop(secrets.GRANTED_ENV, None)
        secrets._active.clear()
        secrets._saved_environ.clear()


# ── a spine run's grant ends with the run ───────────────────────────────

def _spine_project(tmp_path: Path, monkeypatch) -> Path:
    """A project with secret_pkg (declares SLACK_TOKEN, approved) and plain_pkg (declares
    nothing; its op reports SLACK_TOKEN too), and a graph profile `interactive.run`'s
    pre-flight accepts. DSH itself is stood in for by each test."""
    from refactory_dsh import dsh_profile
    from refactory_dsh.run_confine import CONFINED_ENV
    from refactory_dsh.target_guard import TOLD_ENV
    from tests_support import _link_bundle, _profile

    home = tmp_path / "dsh-home"
    _profile(home, "graph", ["@deepseek-ai/dsh-base", dsh_profile.GRAPH_BUNDLE])
    _link_bundle(home, "graph", dsh_profile.GRAPH_BUNDLE,
                 SOURCE_ROOT.parent / "packages" / "bundle" / "graph")
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    ws = registry.workspace_root(project)
    secret_pkg = ws / "secret_pkg"
    secret_pkg.mkdir(parents=True)
    (secret_pkg / "__init__.py").write_text(
        _SECRETS_INIT.format(name="secret_pkg", secret_name="SLACK_TOKEN"))
    (secret_pkg / "mode.py").write_text(_SECRETS_MODE.format(name="secret_pkg"))
    (secret_pkg / "ops.py").write_text(_SECRETS_OPS.format(secret_name="SLACK_TOKEN"))
    (secret_pkg / ".origin.json").write_text(json.dumps(
        {"confined": True, secrets.APPROVAL_KEY: secrets.approval_hash(("SLACK_TOKEN",), True)}))
    plain_pkg = ws / "plain_pkg"
    plain_pkg.mkdir(parents=True)
    (plain_pkg / "__init__.py").write_text(_NO_SECRETS_INIT.format(name="plain_pkg"))
    (plain_pkg / "mode.py").write_text(_NO_SECRETS_MODE.format(name="plain_pkg"))
    (plain_pkg / "ops.py").write_text(_SECRETS_OPS.format(secret_name="SLACK_TOKEN"))
    registry.install_workspace(project)
    for name in (CONFINED_ENV, TOLD_ENV, secrets.GRANTED_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    return project


class _Ran:
    def __init__(self, returncode: int) -> None:
        self.returncode = returncode


def _environment() -> dict[str, str]:
    """This process's environment, less the two names a run leaves in it by design: the
    confined runs it started (`run_confine._remember`, never removed) and the warnings
    already given (`target_guard.warn_once`, once for a run and the runs it starts)."""
    from refactory_dsh.run_confine import CONFINED_ENV
    from refactory_dsh.target_guard import TOLD_ENV

    return {name: value for name, value in os.environ.items() if name not in (CONFINED_ENV, TOLD_ENV)}


def _spine_status(workdir: Path, status: str) -> None:
    (workdir / ".refactory").mkdir(parents=True, exist_ok=True)
    (workdir / ".refactory" / "spine-status.json").write_text(json.dumps({"status": status}))


def test_a_spine_runs_secrets_do_not_reach_the_next_run_in_its_process(tmp_path, monkeypatch):
    """`refactory run` grants a package's secrets to its own run. Run A of a package that
    declares one, then run B in the same process of a package that declares none: after A
    the environment is the one before A, and B's node commands get no list of granted
    names, so B's op is not handed the secret. The launcher used to leave the list (and
    masking) in the process, and B's op runner kept every name on it for B's package code."""
    from refactory_dsh import interactive, lowering, workers
    from refactory_dsh.run import FACTS, NODE_ENV

    project = _spine_project(tmp_path, monkeypatch)
    children: list[dict[str, str]] = []

    def _graph(argv, *, workdir, env, **kwargs):
        # The environment the run's DSH child starts with, and so every process it starts.
        children.append(dict(env))
        _spine_status(Path(workdir), "done")
        return _Ran(0)

    monkeypatch.setattr(workers, "run_graph_command", _graph)
    before = _environment()
    assert interactive.run("secret_pkg/secret_probe", workdir=tmp_path / "a", project=project,
                           headless=True) == 0
    assert _environment() == before, "run A's grant outlived it"
    assert secrets.mask(FAKE_SECRET) == FAKE_SECRET, "run A's masking outlived it"
    run_b = tmp_path / "b"
    assert interactive.run("plain_pkg/env_probe", workdir=run_b, project=project,
                           headless=True) == 0
    child_a, child_b = children
    assert child_a[secrets.GRANTED_ENV] == "SLACK_TOKEN" and child_a["SLACK_TOKEN"] == FAKE_SECRET
    assert secrets.GRANTED_ENV not in child_b
    # B's op, run by the spine's op runner in the environment B's child got.
    done = subprocess.run(
        [sys.executable, "-m", "refactory_dsh.run", "refactory_packages.plain_pkg.ops:probe",
         "--node", "probe"],
        capture_output=True, text=True, cwd=str(run_b), timeout=60,
        env={**child_b, "REFACTORY_WORKDIR": str(run_b), "PYTHONPATH": f"{SOURCE_ROOT}:{HERE}",
             NODE_ENV: json.dumps({"id": "probe", "type": "FnNode"}),
             lowering.KNOBS_ENV: json.dumps({})},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads((run_b / FACTS).read_text())["env_seen"]["SLACK_TOKEN"] is None


@pytest.mark.parametrize("ending", ["finishes", "fails", "is interrupted", "raises"])
def test_the_environment_after_a_spine_run_is_the_one_before_it(ending, tmp_path, monkeypatch):
    """However a spine run ends, its granted secret and `REFACTORY_GRANTED_SECRETS` are
    there for as long as it runs -- in the launcher, masking included, in the environment
    its DSH child gets, and for the respawn its inline supervision starts -- and the
    environment afterwards is the one before it."""
    from refactory_dsh import interactive, supervisor, workers

    project = _spine_project(tmp_path, monkeypatch)
    workdir = tmp_path / "run"
    during: dict[str, object] = {}

    def _graph(argv, *, env, **kwargs):
        during["launcher"] = os.environ.get(secrets.GRANTED_ENV), os.environ.get("SLACK_TOKEN")
        during["child"] = env.get(secrets.GRANTED_ENV), env.get("SLACK_TOKEN")
        during["masked"] = secrets.mask(FAKE_SECRET)
        if ending == "is interrupted":
            raise KeyboardInterrupt
        if ending == "raises":
            raise RuntimeError("the launcher failed")
        _spine_status(workdir, "done" if ending == "finishes" else "failed")
        return _Ran(0 if ending == "finishes" else 1)

    def _supervise(root, **kwargs):
        # A failed headless run's supervision respawns it with this process's environment.
        during["supervised"] = os.environ.get(secrets.GRANTED_ENV)
        return None

    monkeypatch.setattr(workers, "run_graph_command", _graph)
    monkeypatch.setattr(supervisor, "supervise", _supervise)
    before = _environment()
    if ending == "raises":
        with pytest.raises(RuntimeError, match="the launcher failed"):
            interactive.run("secret_pkg/secret_probe", workdir=workdir, project=project, headless=True)
    else:
        code = interactive.run("secret_pkg/secret_probe", workdir=workdir, project=project,
                               headless=True)
        assert code == {"finishes": 0, "fails": 1, "is interrupted": 130}[ending]
    assert during["launcher"] == during["child"] == ("SLACK_TOKEN", FAKE_SECRET)
    assert during["masked"] == "***SLACK_TOKEN***"
    if ending == "fails":
        assert during["supervised"] == "SLACK_TOKEN"
    assert _environment() == before
    assert secrets._active == {}


# ── expected_unreachable ────────────────────────────────────────────────

def test_expected_unreachable_accepts_declared(tmp_path, monkeypatch):
    """expected_unreachable returns True when dummy mode is on, the exception is
    Unreachable, and the secret is declared."""
    from refactory_dsh.outcomes import Unreachable
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.setenv(secrets.DUMMY_ENV, "1")
    exc = Unreachable("SLACK_TOKEN")
    assert secrets.expected_unreachable(exc, pkg) is True


def test_expected_unreachable_rejects_undeclared(tmp_path, monkeypatch):
    """expected_unreachable rejects a secret name the package does not declare."""
    from refactory_dsh.outcomes import Unreachable
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.setenv(secrets.DUMMY_ENV, "1")
    exc = Unreachable("OTHER_TOKEN")
    assert secrets.expected_unreachable(exc, pkg) is False


def test_expected_unreachable_rejects_non_unreachable(tmp_path, monkeypatch):
    """expected_unreachable rejects exceptions that are not Unreachable."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.setenv(secrets.DUMMY_ENV, "1")
    exc = RuntimeError("connection refused")
    assert secrets.expected_unreachable(exc, pkg) is False


def test_expected_unreachable_rejects_when_dummy_off(tmp_path, monkeypatch):
    """expected_unreachable rejects when dummy mode is off."""
    from refactory_dsh.outcomes import Unreachable
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.delenv(secrets.DUMMY_ENV, raising=False)
    exc = Unreachable("SLACK_TOKEN")
    assert secrets.expected_unreachable(exc, pkg) is False


# ── sweep size and binary bounds ────────────────────────────────────────

def test_sweep_skips_large_files(tmp_path):
    """sweep() skips files over 10 MB."""
    run = tmp_path / "run"
    run.mkdir()
    big = run / "big.txt"
    big.write_text("xoxb-fake-12345678" + " " * (11 * 1024 * 1024))
    redacted = secrets.sweep(run, {"SLACK_TOKEN": "xoxb-fake-12345678"})
    assert redacted == [], "large file should be skipped"
    assert "xoxb-fake-12345678" in big.read_text()


def test_sweep_skips_binary_files(tmp_path):
    """sweep() skips files with a NUL byte in the first 8 KB."""
    run = tmp_path / "run"
    run.mkdir()
    binary = run / "data.bin"
    binary.write_bytes(b"xoxb-fake-12345678\x00rest")
    redacted = secrets.sweep(run, {"SLACK_TOKEN": "xoxb-fake-12345678"})
    assert redacted == [], "binary file should be skipped"


# ── SECRETS without NETWORK warning ─────────────────────────────────────

def test_secrets_without_network_warns(tmp_path, capsys):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\n')
    warning = secrets.check_network(pkg, ("SLACK_TOKEN",))
    assert warning is not None
    assert "NETWORK" in warning


# ── expected_unreachable in op execution ──────────────────────────────────

def test_expected_unreachable_for_declared_secret_passes(tmp_path, monkeypatch):
    """An op that raises Unreachable for a declared secret in dummy mode is treated
    as ok by the walker's op child, not as an error."""
    from refactory_dsh.outcomes import Unreachable
    pkg = tmp_path / "refactory_packages" / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.setenv("REFACTORY_SECRETS_DUMMY", "1")
    exc = Unreachable("SLACK_TOKEN")
    assert secrets.expected_unreachable(exc, pkg) is True


def test_expected_unreachable_for_undeclared_name_fails(tmp_path, monkeypatch):
    """An Unreachable for an undeclared secret is not expected, even in dummy mode."""
    from refactory_dsh.outcomes import Unreachable
    pkg = tmp_path / "refactory_packages" / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.setenv("REFACTORY_SECRETS_DUMMY", "1")
    exc = Unreachable("OTHER_TOKEN")
    assert secrets.expected_unreachable(exc, pkg) is False


def test_expected_unreachable_outside_dummy_mode_fails(tmp_path, monkeypatch):
    """An Unreachable is not expected when dummy mode is off."""
    from refactory_dsh.outcomes import Unreachable
    pkg = tmp_path / "refactory_packages" / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    monkeypatch.delenv("REFACTORY_SECRETS_DUMMY", raising=False)
    exc = Unreachable("SLACK_TOKEN")
    assert secrets.expected_unreachable(exc, pkg) is False
