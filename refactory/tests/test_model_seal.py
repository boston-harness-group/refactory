"""The sealed suite's model credentials (`model_seal`): no test reaches a paid model
unless the session opted in, not even from a child process the walker starts.

None of these spends: the receipts are written by hand, and the only credential a test
here sets is a stand-in value in a nested session's environment.
"""

from __future__ import annotations

import json
import multiprocessing.forkserver
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import conftest
import model_seal

TESTS = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _no_model_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """No credential reaches these tests, whatever the session chose. In a sealed session
    ``GOOGLE_APPLICATION_CREDENTIALS`` names the seal's missing file, which the forkserver
    test checks, so it stays there."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_VERTEX_PROJECT_ID", "CLAUDE_CODE_USE_VERTEX",
                 "CLOUD_ML_REGION"):
        monkeypatch.delenv(name, raising=False)
    if model_seal.allowed():
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)


def _report_environment(conn) -> None:
    """In the child: the credential variables it has, by name, and where the files a
    credential is found in without one point."""
    import os

    import model_seal

    conn.send({"credentials": model_seal.credential_names(os.environ),
               "elsewhere": {name: os.environ.get(name) for name in model_seal.ELSEWHERE},
               "scratch": os.environ.get("REFACTORY_MODEL_SCRATCH")})
    conn.close()


def test_a_child_the_walker_starts_has_no_model_credential():
    """An op runs in a child of the walker's forkserver (`op_child._forkserver_ctx`), which
    inherits the environment the server started with, not the test's. The session sealed
    that environment before anything started, so the child finds no credential, and the
    files and homes one would be found in with no variable set point into the seal's folder
    (the DSH homes are the test's own, `conftest._sealed`: never the person's)."""
    if model_seal.allowed():
        pytest.skip(f"this session kept the machine's credentials ({model_seal.ALLOW_ENV})")
    from refactory_dsh.nn.executor.op_child import _forkserver_ctx

    # A server an earlier test started keeps that test's environment; this one starts from
    # the session's, as the walker's first op in a session does.
    multiprocessing.forkserver._forkserver._stop()
    parent, child = _forkserver_ctx.Pipe()
    process = _forkserver_ctx.Process(target=_report_environment, args=(child,))
    process.start()
    child.close()
    try:
        assert parent.poll(60), "the forkserver child never reported"
        seen = parent.recv()
    finally:
        process.join(30)
    assert seen["credentials"] == []
    root = Path(os.environ[model_seal.SEAL_ENV])
    homes = ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME")
    assert {name: value for name, value in seen["elsewhere"].items() if name not in homes} == {
        name: str(root / place) for name, place in model_seal.ELSEWHERE.items() if name not in homes}
    for name in homes:
        assert os.path.realpath(seen["elsewhere"][name]) not in conftest._REAL_DSH_HOMES, name
    assert not Path(seen["elsewhere"]["GOOGLE_APPLICATION_CREDENTIALS"]).exists()
    assert not Path(seen["elsewhere"]["AWS_SHARED_CREDENTIALS_FILE"]).exists()
    for folder in ("CLOUDSDK_CONFIG", "ANTHROPIC_CONFIG_DIR", "CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        assert list(Path(seen["elsewhere"][folder]).iterdir()) == [], folder
    assert seen["scratch"] == str(root / "scratch")


def _receipt(folder: Path, name: str, provider: str, tokens: int, *, backend: str = "dsh",
             runtime: str | None = "installed-package") -> Path:
    """A worker receipt as a runtime's observer leaves it (``runtime``: where it got its
    version; None for one no runtime wrote)."""
    path = folder / f"{name}.json"
    path.write_text(json.dumps({
        "worker_id": name, "requested_route": {"worker_backend": backend, "provider": provider, "model": "m"},
        "actual_route": {"worker_backend": backend, "provider": provider, "model": "m"},
        "runtime": {"backend": backend, "version": None, **({"source": runtime} if runtime else {})},
        "usage": {"status": "measured", "tokens": tokens}}))
    return path


def test_the_tripwire_names_only_real_calls_on_a_paid_provider_or_a_vendors_agent():
    """A receipt a runtime wrote that spent tokens on a paid provider, or on Claude Code's
    or Codex's own agent, is a real call. A stand-in provider's, one that spent nothing, one no
    runtime wrote (a test's fake runtime), one caught mid-write, and any below a folder a
    stand-in's test declared (`model_seal.stand_in`) are not."""
    # Outside pytest's base temp, which the session's own tripwire reads.
    with tempfile.TemporaryDirectory() as root:
        workers = Path(root) / "run" / ".refactory" / "workers"
        workers.mkdir(parents=True)
        paid = _receipt(workers, "worker-paid", "google-vertex", 1234)
        agent = _receipt(workers, "worker-agent", "", 56, backend="claude_code",
                         runtime="started-pinned-provider")
        # Codex asked for, before its own route was reported: the runtime names it only as asked.
        codex = workers / "worker-codex.json"
        codex.write_text(json.dumps({
            "requested_route": {"worker_backend": "codex"},
            "runtime": {"backend": None, "requested_backend": "codex", "source": "installed-package"},
            "usage": {"status": "measured", "known_tokens": 78}}))
        _receipt(workers, "worker-stand-in", "fakeprov", 1234)
        _receipt(workers, "worker-unspent", "anthropic", 0)
        _receipt(workers, "worker-fake-runtime", "anthropic", 60000, runtime=None)
        (workers / "worker-torn.json").write_text("{")
        (Path(root) / "elsewhere").mkdir()
        _receipt(Path(root) / "elsewhere", "worker-not-a-receipt", "anthropic", 9)
        declared = Path(root) / "test_a_stand_in0"
        (declared / "run" / ".refactory" / "workers").mkdir(parents=True)
        (declared / model_seal.STAND_IN_MARK).write_text("")
        _receipt(declared / "run" / ".refactory" / "workers", "worker-declared", "anthropic", 9,
                 backend="claude_code", runtime="started-pinned-provider")

        assert sorted(model_seal.spent_receipts(Path(root))) == sorted(
            [(paid, "google-vertex", 1234), (agent, "claude_code backend", 56), (codex, "codex backend", 78)])


def _nested_session(tmp: Path, files: dict[str, str], env: dict[str, str], *args: str):
    """A pytest session of its own over ``files``, with the plugins named by ``-p`` and
    everything it writes (the seal's folder, its base temp) under ``tmp``."""
    for name, text in files.items():
        (tmp / name).write_text(text)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "-p", "model_seal",
         "--basetemp", str(tmp / "basetemp"), "--rootdir", str(tmp), *args, str(tmp)],
        cwd=tmp, capture_output=True, text=True, timeout=120,
        env={**env, "PYTHONPATH": str(TESTS), "TMPDIR": str(tmp)})


def _without_the_seal() -> dict[str, str]:
    """This process's environment less this session's seal and its opt-in, for a nested
    session that decides for itself."""
    drop = {model_seal.ALLOW_ENV, model_seal.SEAL_ENV, model_seal.REAL_DSH_HOMES_ENV,
            "REFACTORY_MODEL_SCRATCH", *model_seal.ELSEWHERE, *model_seal.SET}
    return {name: value for name, value in os.environ.items() if name not in drop}


def test_a_session_that_reaches_a_paid_model_fails_naming_the_receipt():
    """In a sealed session a stand-in key is gone before the first test, the DSH homes and
    Claude Code's and Codex's configuration are empty folders of the seal's (the person's
    DSH home recorded, for `conftest` to keep watching), the tests that need a real model
    skip and name the opt-in, and a receipt of a paid call left where a client with no run
    directory keeps them fails the session, which names it."""
    files = {
        "conftest.py": (
            "def pytest_addoption(parser):\n"
            "    parser.addoption('--run-integration', action='store_true')\n\n\n"
            "def pytest_configure(config):\n"
            "    config.addinivalue_line('markers', 'integration: a real DSH run')\n"
            "    config.addinivalue_line('markers', 'needs_model_credential: a real model')\n"),
        "test_inner.py": (
            "import json\nimport os\nfrom pathlib import Path\n\nimport pytest\n\n\n"
            "def test_a_real_call():\n"
            "    assert 'ANTHROPIC_API_KEY' not in os.environ\n"
            "    seal = Path(os.environ['REFACTORY_TEST_MODEL_SEAL'])\n"
            "    for name in ('DSH_HOME', 'REFACTORY_MODEL_DSH_HOME', 'CLAUDE_CONFIG_DIR', 'CODEX_HOME'):\n"
            "        home = Path(os.environ[name])\n"
            "        assert home.parent == seal and list(home.iterdir()) == [], name\n"
            "    assert os.environ['REFACTORY_TEST_REAL_DSH_HOMES'] == os.environ['PERSONS_DSH_HOME']\n"
            "    workers = Path(os.environ['REFACTORY_MODEL_SCRATCH']) / 'refactory-model' / '.refactory' / 'workers'\n"
            "    workers.mkdir(parents=True)\n"
            "    (workers / 'worker-real.json').write_text(json.dumps({\n"
            "        'actual_route': {'provider': 'anthropic'}, 'runtime': {'source': 'installed-package'},\n"
            "        'usage': {'tokens': 7}}))\n\n\n"
            "@pytest.mark.needs_model_credential\n"
            "def test_needs_a_model():\n"
            "    pass\n\n\n"
            "@pytest.mark.integration\n"
            "def test_a_real_dsh_run():\n"
            "    pass\n"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        persons = str(Path(tmp) / "persons-dsh-home")
        done = _nested_session(Path(tmp), files, {**_without_the_seal(), "ANTHROPIC_API_KEY": "stand-in",
                                                  "DSH_HOME": persons, "PERSONS_DSH_HOME": persons},
                               "-p", "model_credential", "--run-integration")
    out = done.stdout + done.stderr
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, out
    assert "1 passed, 2 skipped" in out, out
    assert out.count(f"{model_seal.ALLOW_ENV}=1 is set before pytest starts") == 2, out
    assert "a sealed session made real model calls" in out, out
    assert "worker-real.json: anthropic, 7 tokens" in out, out


def test_the_opt_in_leaves_the_session_as_it_was():
    """``REFACTORY_TEST_ALLOW_MODEL=1``: nothing is removed or pointed elsewhere, and a
    receipt of a paid call fails nothing."""
    files = {
        "test_inner.py": (
            "import json\nimport os\nfrom pathlib import Path\n\n\n"
            "def test_the_environment_is_kept(tmp_path):\n"
            "    assert 'ANTHROPIC_API_KEY' in os.environ\n"
            "    for name in ('REFACTORY_TEST_MODEL_SEAL', 'REFACTORY_MODEL_SCRATCH', 'REFACTORY_TEST_REAL_DSH_HOMES',\n"
            "                 'GOOGLE_APPLICATION_CREDENTIALS', 'CLOUDSDK_CONFIG', 'DSH_HOME', 'CLAUDE_CONFIG_DIR',\n"
            "                 'CODEX_HOME'):\n"
            "        assert name not in os.environ, name\n"
            "    workers = tmp_path / '.refactory' / 'workers'\n"
            "    workers.mkdir(parents=True)\n"
            "    (workers / 'worker-real.json').write_text(json.dumps({\n"
            "        'actual_route': {'provider': 'anthropic'}, 'runtime': {'source': 'installed-package'},\n"
            "        'usage': {'tokens': 7}}))\n"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        done = _nested_session(Path(tmp), files, {**_without_the_seal(), "ANTHROPIC_API_KEY": "stand-in",
                                                  model_seal.ALLOW_ENV: "1"})
    out = done.stdout + done.stderr
    assert done.returncode == pytest.ExitCode.OK, out
    assert "real model calls" not in out, out
