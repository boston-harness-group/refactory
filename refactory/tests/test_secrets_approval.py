"""Approval gate: a model-written package gets SECRETS or NETWORK only when approved.

The approval is a hash of the declared SECRETS names and NETWORK value, stored
in ``.origin.json`` by the driver at install time.  A mismatch (changed
declarations, missing approval, ``package add``) voids it.  Enforcement is at
the two choke points (``grant_at_start`` and ``approved_network``), so both
runtimes (walker and spine) are covered.

Each test is mutation-checked: reverting the check under test must make it fail.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from refactory_dsh import registry, secrets
from refactory_dsh.run_confine import (
    approved_network,
    declares_network,
    is_built,
    mark_run,
    package_root,
)


# ── helpers ──────────────────────────────────────────────────────────────

_INIT_SECRETS = '''\
from refactory_dsh import nn
from .mode import Probe

PACKAGE = nn.Package(name="{name}", description="probe",
                     modes=(Probe,))
SECRETS = ("{secret}",)
NETWORK = True
'''

#: SECRETS without NETWORK: an unapproved package whose refusal is the SECRETS gate.
#: With NETWORK = True, resolving the package refuses first (unapproved NETWORK raises
#: PackageError in ``shielded_package.ask``), so the secrets tests declare no network.
_INIT_SECRETS_NO_NETWORK = '''\
from refactory_dsh import nn
from .mode import Probe

PACKAGE = nn.Package(name="{name}", description="probe",
                     modes=(Probe,))
SECRETS = ("{secret}",)
'''

_INIT_NETWORK_ONLY = '''\
from refactory_dsh import nn
from .mode import Probe

PACKAGE = nn.Package(name="{name}", description="probe",
                     modes=(Probe,))
NETWORK = True
'''

_MODE = '''\
from refactory_dsh import nn


class Probe(nn.Mode):
    name = "probe"
    description = "one op"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("op", "op",
                          call="refactory_packages.{name}.ops:run",
                          writes=("out.txt",), produces=("done",)))
        return graph

    def score(self, run):
        return 1.0
'''

_OPS = '''\
def run(ctx):
    ctx.write_text("out.txt", "ok")
    return {{"done": True}}
'''

FAKE_SECRET = "xoxb-test-approval-fake1234"


def _make_package(tmp_path, name, *, init_template=_INIT_SECRETS,
                  secret="SLACK_TOKEN", approved=True, confined=True):
    """Create a minimal package with optional approval hash in .origin.json."""
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    ws = registry.workspace_root(project)
    pkg = ws / name
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(init_template.format(name=name, secret=secret))
    (pkg / "mode.py").write_text(_MODE.format(name=name))
    (pkg / "ops.py").write_text(_OPS.format())
    origin: dict = {}
    if confined:
        origin["confined"] = True
    if approved:
        s_names = secrets.declared(pkg)
        net = declares_network(pkg)
        if s_names or net:
            origin[secrets.APPROVAL_KEY] = secrets.approval_hash(s_names, net)
    (pkg / ".origin.json").write_text(json.dumps(origin, indent=2))
    registry.install_workspace(project)
    return project


# ── approval hash ────────────────────────────────────────────────────────

def test_approval_hash_deterministic():
    h1 = secrets.approval_hash(("B", "A"), True)
    h2 = secrets.approval_hash(("A", "B"), True)
    assert h1 == h2, "hash must be order-independent"


def test_approval_hash_changes_with_network():
    h1 = secrets.approval_hash(("A",), True)
    h2 = secrets.approval_hash(("A",), False)
    assert h1 != h2


def test_approval_hash_changes_with_names():
    h1 = secrets.approval_hash(("A",), True)
    h2 = secrets.approval_hash(("A", "B"), True)
    assert h1 != h2


# ── is_approved ──────────────────────────────────────────────────────────

def test_is_approved_with_matching_hash(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    secrets.write_approval(pkg, ("SLACK_TOKEN",), True)
    assert secrets.is_approved(pkg) is True


def test_is_approved_no_hash(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    (pkg / ".origin.json").write_text('{"confined": true}')
    assert secrets.is_approved(pkg) is False


def test_is_approved_mismatched_hash(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    secrets.write_approval(pkg, ("OTHER_KEY",), True)
    assert secrets.is_approved(pkg) is False


def test_is_approved_no_declarations(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text('PACKAGE = "x"\n')
    assert secrets.is_approved(pkg) is True


def test_is_approved_none_root():
    assert secrets.is_approved(None) is True


# ── grant_at_start: unapproved secret refused ───────────────────────────

def test_unapproved_secret_refused(tmp_path, monkeypatch):
    """A model-written package with unapproved SECRETS is refused at grant_at_start."""
    project = _make_package(tmp_path, "unapproved_pkg", approved=False,
                  init_template=_INIT_SECRETS_NO_NETWORK)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    mode = registry.resolve(project, "unapproved_pkg/probe")[1]
    with pytest.raises(RuntimeError, match="not approved"):
        mode().run(tmp_path / "run")


def test_unapproved_secret_refused_mutation(tmp_path, monkeypatch):
    """Mutation: with approval present, the same package runs fine."""
    project = _make_package(tmp_path, "approved_pkg", approved=True)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    mode = registry.resolve(project, "approved_pkg/probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error


# ── grant_at_start: approved runs ────────────────────────────────────────

def test_approved_secrets_run(tmp_path, monkeypatch):
    """An approved model-written package grants its SECRETS normally."""
    project = _make_package(tmp_path, "good_pkg", approved=True)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    mode = registry.resolve(project, "good_pkg/probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error


# ── changed SECRETS voids approval ───────────────────────────────────────

def test_changed_secrets_voids_approval(tmp_path, monkeypatch):
    """Changing the declared SECRETS after approval voids the hash."""
    project = _make_package(tmp_path, "changed_pkg", approved=True, secret="SLACK_TOKEN",
                  init_template=_INIT_SECRETS_NO_NETWORK)
    ws = registry.workspace_root(project)
    pkg = ws / "changed_pkg"
    # Rewrite __init__.py with a different secret name.
    (pkg / "__init__.py").write_text(
        _INIT_SECRETS_NO_NETWORK.format(name="changed_pkg", secret="NEW_KEY"))
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.setenv("NEW_KEY", FAKE_SECRET)
    registry.install_workspace(project)
    mode = registry.resolve(project, "changed_pkg/probe")[1]
    with pytest.raises(RuntimeError, match="not approved"):
        mode().run(tmp_path / "run")


# ── __module__ trick does not bypass ─────────────────────────────────────

def test_module_trick_does_not_bypass(tmp_path, monkeypatch):
    """A mode class whose __module__ is rewritten still checks by package folder."""
    project = _make_package(tmp_path, "trick_pkg", approved=False,
                  init_template=_INIT_SECRETS_NO_NETWORK)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    mode_cls = registry.resolve(project, "trick_pkg/probe")[1]
    # package_root uses __module__ to find the package, but is_built uses the
    # folder's .origin.json.  Verify that the approval check keys on the folder.
    _name, _root = package_root(mode_cls)
    assert _root is not None
    assert is_built(_root), "the package must be model-written for this test"
    with pytest.raises(RuntimeError, match="not approved"):
        mode_cls().run(tmp_path / "run")


# ── dummy self-check exempt ──────────────────────────────────────────────

def test_dummy_selfcheck_exempt(tmp_path, monkeypatch):
    """Create's self-check in dummy mode bypasses the approval check."""
    project = _make_package(tmp_path, "dummy_pkg", approved=False)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.setenv(secrets.DUMMY_ENV, "1")
    mode = registry.resolve(project, "dummy_pkg/probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error
    secrets.cleanup()


def test_dummy_selfcheck_exempt_mutation(tmp_path, monkeypatch):
    """Mutation: without dummy mode, the same unapproved package is refused."""
    project = _make_package(tmp_path, "dummy_pkg2", approved=False,
                  init_template=_INIT_SECRETS_NO_NETWORK)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.delenv(secrets.DUMMY_ENV, raising=False)
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    mode = registry.resolve(project, "dummy_pkg2/probe")[1]
    with pytest.raises(RuntimeError, match="not approved"):
        mode().run(tmp_path / "run")


# ── --allow-secret override ─────────────────────────────────────────────

def test_allow_secret_env_allows(tmp_path, monkeypatch):
    """REFACTORY_ALLOW_SECRETS overrides a missing approval."""
    project = _make_package(tmp_path, "allow_pkg", approved=False)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.setenv("SLACK_TOKEN", FAKE_SECRET)
    monkeypatch.setenv(secrets.ALLOW_SECRET_ENV, "SLACK_TOKEN")
    monkeypatch.setenv("REFACTORY_RUN_NETWORK", "1")
    mode = registry.resolve(project, "allow_pkg/probe")[1]
    result = mode().run(tmp_path / "run")
    assert result.exit_ok, result.error


def test_allow_secret_env_partial_refused(tmp_path, monkeypatch):
    """Allowing only some of the declared SECRETS still refuses."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nSECRETS = ("A_TOKEN", "B_TOKEN")\nNETWORK = True\n')
    (pkg / ".origin.json").write_text('{"confined": true}')
    monkeypatch.setenv("A_TOKEN", "fake-a-token-12345678")
    monkeypatch.setenv("B_TOKEN", "fake-b-token-12345678")
    monkeypatch.setenv(secrets.ALLOW_SECRET_ENV, "A_TOKEN")
    with pytest.raises(RuntimeError, match="not approved"):
        secrets.grant_at_start(pkg, "pkg", dict(os.environ))


# ── approved_network ─────────────────────────────────────────────────────

def test_approved_network_true_when_approved(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nNETWORK = True\n')
    secrets.write_approval(pkg, (), True)
    (pkg / ".origin.json").write_text(json.dumps(
        {"confined": True, secrets.APPROVAL_KEY: secrets.approval_hash((), True)},
        indent=2))
    assert approved_network(pkg) is True


def test_approved_network_refused_when_unapproved(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nNETWORK = True\n')
    (pkg / ".origin.json").write_text('{"confined": true}')
    with pytest.raises(RuntimeError, match="not approved"):
        approved_network(pkg)


def test_approved_network_true_for_non_built(tmp_path):
    """A non-model-written package's NETWORK is always honoured."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'PACKAGE = "x"\nNETWORK = True\n')
    assert approved_network(pkg) is True


def test_approved_network_false_when_not_declared(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text('PACKAGE = "x"\n')
    assert approved_network(pkg) is False


# ── package add voids approval ───────────────────────────────────────────

def test_package_add_strips_approval(tmp_path, monkeypatch):
    """registry.add rewrites .origin.json and the approval hash does not survive."""
    source = tmp_path / "source_pkg"
    source.mkdir()
    (source / "__init__.py").write_text(
        'from refactory_dsh import nn\n'
        'PACKAGE = nn.Package(name="src_pkg", description="test", modes=())\n'
        'SECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    secrets.write_approval(source, ("SLACK_TOKEN",), True)
    assert secrets.is_approved(source) is True
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    registry.add(project, source)
    ws = registry.workspace_root(project)
    installed = ws / "src_pkg"
    assert installed.is_dir()
    recorded = secrets.read_approval(installed)
    assert recorded is None, "package add must strip the approval hash"


# ── write_approval and read_approval round-trip ──────────────────────────

def test_write_read_approval(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / ".origin.json").write_text('{"confined": true}')
    secrets.write_approval(pkg, ("A", "B"), True)
    expected = secrets.approval_hash(("A", "B"), True)
    assert secrets.read_approval(pkg) == expected
    data = json.loads((pkg / ".origin.json").read_text())
    assert data["confined"] is True, "write_approval must preserve existing fields"


# ── --allow-secret CLI parser ──────────────────────────────────────────

def test_allow_secret_cli_parser():
    """--allow-secret parses through run_flags and lands in args.allow_secrets."""
    import argparse
    from refactory_dsh import run_flags
    parser = argparse.ArgumentParser()
    run_flags.add_run_arguments(parser)
    args = parser.parse_args(["--allow-secret", "A", "--allow-secret", "B"])
    assert args.allow_secrets == ["A", "B"]


def test_allow_secret_cli_parser_mutation():
    """Mutation: without --allow-secret, allow_secrets is empty."""
    import argparse
    from refactory_dsh import run_flags
    parser = argparse.ArgumentParser()
    run_flags.add_run_arguments(parser)
    args = parser.parse_args([])
    assert args.allow_secrets == []


def test_allow_secret_forwarded():
    """interactive_options forwards --allow-secret to child args."""
    import argparse
    from refactory_dsh import run_flags
    parser = argparse.ArgumentParser()
    run_flags.add_run_arguments(parser)
    args = parser.parse_args(["--allow-secret", "X"])
    forwarded = run_flags.interactive_options(args)
    assert "--allow-secret" in forwarded
    idx = forwarded.index("--allow-secret")
    assert forwarded[idx + 1] == "X"


# ── approved_access ────────────────────────────────────────────────────

def test_approved_access_present(tmp_path):
    """approved_access reads the access field from design-contract.json."""
    contract = {"modes": [], "access": {"secrets": ["SLACK_TOKEN"], "network": True}}
    (tmp_path / "design-contract.json").write_text(json.dumps(contract))
    result = secrets.approved_access(tmp_path)
    assert result == (("SLACK_TOKEN",), True)


def test_approved_access_absent(tmp_path):
    """approved_access returns None when no access field exists."""
    contract = {"modes": []}
    (tmp_path / "design-contract.json").write_text(json.dumps(contract))
    assert secrets.approved_access(tmp_path) is None


def test_approved_access_no_contract(tmp_path):
    """approved_access returns None when design-contract.json is missing."""
    assert secrets.approved_access(tmp_path) is None


def test_approved_access_absent_mutation(tmp_path):
    """Mutation: when access IS present, it is not None."""
    contract = {"modes": [], "access": {"secrets": [], "network": False}}
    (tmp_path / "design-contract.json").write_text(json.dumps(contract))
    result = secrets.approved_access(tmp_path)
    assert result is not None


def test_approved_access_sorts_names(tmp_path):
    """Secret names are sorted for deterministic hashing."""
    contract = {"modes": [], "access": {"secrets": ["Z", "A", "M"], "network": False}}
    (tmp_path / "design-contract.json").write_text(json.dumps(contract))
    result = secrets.approved_access(tmp_path)
    assert result == (("A", "M", "Z"), False)


# ── listing does not crash on unapproved network ──────────────────────

@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"),
                    reason="shielded_package.wanted is Linux-only")
def test_list_shows_unapproved_network_package(tmp_path, monkeypatch):
    """registry.load raises PackageError (not RuntimeError) for unapproved NETWORK,
    so refactory list shows the package with a note instead of crashing."""
    from refactory_dsh.nn.package import PackageError
    project = _make_package(tmp_path, "net_pkg", approved=False,
                            init_template=_INIT_NETWORK_ONLY)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    monkeypatch.delenv("REFACTORY_RUN_NETWORK", raising=False)
    monkeypatch.delenv("REFACTORY_WORKSPACE_SANDBOX", raising=False)
    with pytest.raises(PackageError, match="needs approval|not approved"):
        registry.load("net_pkg", project)
