"""DshModelClient unit tests.

Tests for max_completion_tokens route propagation (G31).
"""

from __future__ import annotations

from pathlib import Path


# ── G31: max_completion_tokens route tests ────────────────────────────────


def test_max_completion_tokens_appears_in_route():
    """When _max_completion_tokens is set, route() includes it."""
    from refactory_dsh.model import DshModelClient

    client = DshModelClient.__new__(DshModelClient)
    client._worker_backend = "dsh"
    client._provider = "anthropic"
    client._model = "claude-opus-4-6"
    client._effort = "medium"
    client._permission_mode = "skip"
    client._max_completion_tokens = "16384"
    route = client.route()
    assert route["max_completion_tokens"] == "16384"


def test_max_completion_tokens_omitted_when_unset():
    """When _max_completion_tokens is empty, route() does not include it."""
    from refactory_dsh.model import DshModelClient

    client = DshModelClient.__new__(DshModelClient)
    client._worker_backend = "dsh"
    client._provider = "anthropic"
    client._model = "claude-opus-4-6"
    client._effort = "medium"
    client._permission_mode = "skip"
    client._max_completion_tokens = ""
    route = client.route()
    assert "max_completion_tokens" not in route


def test_for_node_propagates_max_completion_tokens():
    """for_node propagates max_completion_tokens from node_routes."""
    from refactory_dsh.model import DshModelClient

    client = DshModelClient.__new__(DshModelClient)
    client._worker_backend = "dsh"
    client._provider = "anthropic"
    client._model = "claude-opus-4-6"
    client._effort = ""
    client._permission_mode = "skip"
    client._max_completion_tokens = ""
    client._role_routes = {}
    client._node_routes = {"solve": {"max_completion_tokens": "16384"}}
    client._node_id = ""
    client._role = "worker"
    client._dsh_home = Path(".")
    node_client = client.for_node("solve", role="solver")
    assert node_client.route()["max_completion_tokens"] == "16384"


# ── credential_source lookup-chain tests ────────────────────────────────
#
# Pin the files and env vars credential_source checks, and the priority order.
# The order matches dsh-credentials-local/lib/index.js (the file-backed
# credentials provider):
#   process env > $DSH_HOME/.credentials.yaml > <cwd>/.env > $DSH_HOME/.env
# No real credential files are opened — the test uses a tmp directory and
# creates empty sentinels to trigger each branch.

def _clean_env(monkeypatch):
    """Scrub every env var credential_source inspects."""
    for name in (
        "REFACTORY_MODEL_DSH_HOME", "DSH_HOME",
        "CLAUDE_CODE_USE_VERTEX",
        "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "REFACTORY_MODEL_BASE_URL",
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_credential_source_prefers_credentials_yaml(monkeypatch, tmp_path):
    """`.credentials.yaml` wins over `.env` and env vars."""
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    (tmp_path / ".credentials.yaml").write_text("")
    (tmp_path / ".env").write_text("")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    result = credential_source(home=str(tmp_path))
    assert result["configured"]
    assert ".credentials.yaml" in result["source"]


def test_credential_source_workdir_dotenv_before_home_dotenv(monkeypatch, tmp_path):
    """<cwd>/.env ranks above $DSH_HOME/.env (dsh-credentials-local order)."""
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (home / ".env").write_text("")
    (work / ".env").write_text("")
    result = credential_source(home=str(home), workdir=str(work))
    assert result["configured"]
    assert str(work / ".env") in result["source"]


def test_credential_source_falls_back_to_home_dotenv(monkeypatch, tmp_path):
    """When workdir has no .env, $DSH_HOME/.env is the fallback."""
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    (tmp_path / ".env").write_text("")
    result = credential_source(home=str(tmp_path))
    assert result["configured"]
    assert "dotenv" in result["source"]
    assert str(tmp_path / ".env") in result["source"]


def test_credential_source_vertex_before_api_keys(monkeypatch, tmp_path):
    """CLAUDE_CODE_USE_VERTEX takes priority over bare API key env vars."""
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    result = credential_source(home=str(tmp_path))
    assert result["configured"]
    assert "Vertex" in result["source"]


def test_credential_source_base_url_before_api_keys(monkeypatch, tmp_path):
    """A base-URL proxy takes priority over bare API key env vars."""
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://proxy:8080")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    result = credential_source(home=str(tmp_path))
    assert result["configured"]
    assert "base-url proxy" in result["source"]
    assert "ANTHROPIC_BASE_URL" in result["source"]


def test_credential_source_api_key_last(monkeypatch, tmp_path):
    """Bare API key env vars are the last resort."""
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    result = credential_source(home=str(tmp_path))
    assert result["configured"]
    assert "ANTHROPIC_API_KEY" in result["source"]
    assert "scrubbed" in result["source"]


def test_credential_source_unconfigured_reports_checked(monkeypatch, tmp_path):
    """When nothing is found, the `checked` list names every source inspected."""
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    result = credential_source(home=str(tmp_path), workdir=str(work))
    assert not result["configured"]
    assert result["source"] is None
    checked = result["checked"]
    assert str(tmp_path / ".credentials.yaml") in checked
    assert str(tmp_path / ".env") in checked
    assert str(work / ".env") in checked


def test_credential_source_lookup_order(monkeypatch, tmp_path):
    """The file lookup order matches dsh-credentials-local/lib/index.js.

    DSH's order: process env (wins) > .credentials.yaml > <cwd>/.env >
    $DSH_HOME/.env.  credential_source follows that for the files DSH reads,
    then appends refactory-only sources (Vertex, base-URL proxy, API keys).
    """
    from refactory_dsh.model import credential_source

    _clean_env(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    result = credential_source(home=str(tmp_path), workdir=str(work))
    checked = result["checked"]
    yaml_idx = next(i for i, c in enumerate(checked) if ".credentials.yaml" in c)
    work_env_idx = next(i for i, c in enumerate(checked) if str(work / ".env") in c)
    home_env_idx = next(i for i, c in enumerate(checked) if str(tmp_path / ".env") in c)
    assert yaml_idx < work_env_idx < home_env_idx
