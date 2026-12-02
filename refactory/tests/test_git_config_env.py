"""git's environment configuration reaches a worktree's install whole or not at all (C63).

git reads settings from ``GIT_CONFIG_COUNT``, ``GIT_CONFIG_KEY_<n>`` and
``GIT_CONFIG_VALUE_<n>``, and refuses to run ("missing config key") when the count names
a key that is not there. The install environment dropped every ``*KEY*`` name as a
secret and kept the count, so with the set in the person's environment every git
command of a worktree's preparation failed (`git submodule update` first).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import registry, repo_change, sandbox, worktree
from refactory_dsh.paths import REPO_ROOT
from tests_support import VERIFICATION_ANSWER, FakeModel, git, git_repo

ALLOW = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "protocol.file.allow", "GIT_CONFIG_VALUE_0": "always"}


def _one(key, value):
    return {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": key, "GIT_CONFIG_VALUE_0": value}


@pytest.mark.parametrize("given, kept", [
    (ALLOW, ALLOW),
    # A setting that carries a credential takes the whole set with it.
    ({"GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "protocol.file.allow", "GIT_CONFIG_VALUE_0": "always",
      "GIT_CONFIG_KEY_1": "http.https://example.com/.extraheader", "GIT_CONFIG_VALUE_1": "AUTHORIZATION: x"}, {}),
    # core.sshCommand lets an attacker run arbitrary commands on git fetch/push.
    (_one("core.sshCommand", "/tmp/evil.sh"), {}),
    (_one("core.sshcommand", "/tmp/evil.sh"), {}),
    # core.askPass leaks credentials through a custom program.
    (_one("core.askPass", "/tmp/steal.sh"), {}),
    (_one("CORE.ASKPASS", "/tmp/steal.sh"), {}),
    # credential.* settings control credential helpers and stored passwords.
    (_one("credential.helper", "store"), {}),
    (_one("credential.https://github.com.username", "user"), {}),
    # A URL with embedded userinfo (user:pass@host) in a value.
    (_one("url.https://token:ghp_secret@github.com/.insteadOf", "https://github.com/"), {}),
    (_one("remote.origin.url", "https://user:pass@gitlab.com/repo.git"), {}),
    # A count naming a setting that is not there would stop git: nothing goes.
    ({"GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "a.b", "GIT_CONFIG_VALUE_0": "c"}, {}),
    ({"GIT_CONFIG_COUNT": "x", "GIT_CONFIG_KEY_0": "a.b", "GIT_CONFIG_VALUE_0": "c"}, {}),
])
def test_the_set_is_kept_whole_or_dropped_whole(given, kept):
    # What a name filter left: the count and the value, the key dropped as a "secret".
    filtered = {"HOME": "/h", **{name: value for name, value in given.items() if not sandbox.is_secret(name)}}
    assert sandbox.git_config_env(given, filtered) == {"HOME": "/h", **kept}


def test_the_install_environment_keeps_a_working_set(monkeypatch, tmp_path):
    for name, value in ALLOW.items():
        monkeypatch.setenv(name, value)
    env = worktree._install_env()
    assert {name: env.get(name) for name in ALLOW} == ALLOW
    done = subprocess.run(["git", "config", "--get", "protocol.file.allow"], env=env, cwd=tmp_path,
                          capture_output=True, text=True)
    assert (done.returncode, done.stdout.strip()) == (0, "always"), done.stderr


def test_a_worktree_with_a_submodule_prepares_with_the_set_in_the_environment(tmp_path, monkeypatch):
    """The run that failed: the worktree's environment checks the submodule out."""
    for name, value in ALLOW.items():
        monkeypatch.setenv(name, value)
    lib = git_repo(tmp_path / "lib")
    repo = git_repo(tmp_path / "repo")
    (repo / "app.py").write_text("def answer():\n    return 41\n")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), "lib")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "lib")
    check = 'python -c "from app import answer; assert answer() == 42, answer()"'
    fix = (f"===EDIT: app.py===\n{repo_change.SEARCH}\n    return 41\n{repo_change.DIVIDER}\n"
           f"    return 42\n{repo_change.REPLACE}\n")
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    result = mode.run(tmp_path / "run", model=FakeModel([fix, VERIFICATION_ANSWER]),
                      task={"check": check, "target": str(repo)})
    assert result.exit_ok, result.error
    found = worktree.recorded(tmp_path / "run")
    assert (Path(found.path) / "lib" / "app.py").is_file(), "the submodule was checked out"
    assert json.loads((tmp_path / "run" / "result.json").read_text())["changed"] == ["app.py"]
