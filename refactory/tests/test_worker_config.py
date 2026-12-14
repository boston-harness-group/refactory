"""Project routes are resolved at launch and pinned through all child executions."""
import json
from pathlib import Path

import pytest

from refactory_dsh import console, interactive, profiles
from refactory_dsh.model import DshModelClient
from refactory_dsh.worker_config import FILENAME, resolve
from tests_support import TEST_MODEL_CHOICE


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in ('REFACTORY_WORKER_CONTEXT', 'REFACTORY_WORKER_BACKEND', 'REFACTORY_MODEL_ID',
                'REFACTORY_MODEL_PROVIDER', 'REFACTORY_MODEL_EFFORT'):
        monkeypatch.delenv(key, raising=False)


def write(project, settings):
    project.mkdir(parents=True, exist_ok=True)
    (project / FILENAME).write_text(json.dumps(settings))


@pytest.mark.parametrize('backend', ['dsh', 'codex', 'claude_code'])
def test_project_default_and_explicit_dsh(tmp_path, backend, monkeypatch):
    monkeypatch.setenv('REFACTORY_MODEL_ID', 'dsh-model')
    monkeypatch.setenv('REFACTORY_MODEL_PROVIDER', 'dsh-provider')
    write(tmp_path, {'worker_backend': backend, 'model': 'selected'})
    selected = DshModelClient(project=tmp_path)
    assert selected.route()['worker_backend'] == backend
    assert selected.route()['model'] == 'selected'
    assert selected.route()['permission_mode'] == 'skip'
    if backend != 'dsh':
        assert selected.route()['provider'] == ''
        # Switching back to DSH clears the other product's route; the environment's does
        # not come back, and the unset DSH route is the one stored choice (dm-258).
        explicit = DshModelClient(project=tmp_path, worker_backend='dsh')
        assert (explicit.route()['provider'], explicit.route()['model']) == (
            TEST_MODEL_CHOICE['provider'], TEST_MODEL_CHOICE['model'])
    assert selected.context()['routing_provenance']['file']['loaded']
    assert resolve(tmp_path)['settings']['worker_backend'] == backend


def test_coder_only_and_role_node_precedence(tmp_path):
    write(tmp_path, {'worker_backend': 'dsh', 'model': 'ceo-worker',
                    'role_routes': {'worker': {'worker_backend': 'claude_code'}},
                    'node_routes': {'emit': {'worker_backend': 'codex', 'model': 'coder'}}})
    client = DshModelClient(project=tmp_path)
    assert client.for_node('emit').route()['worker_backend'] == 'codex'
    assert client.for_node('emit').route()['model'] == 'coder'
    assert client.for_node('review').route()['worker_backend'] == 'claude_code'
    assert client.for_node('review').route()['model'] == ''
    assert client.for_node('research', 'researcher').route()['worker_backend'] == 'dsh'
    assert DshModelClient(project=tmp_path, role_routes={}, node_routes={}).for_node('emit').route()['worker_backend'] == 'dsh'


def test_saved_and_nested_contexts_ignore_later_project_and_environment(tmp_path, monkeypatch):
    project, elsewhere = tmp_path / 'project', tmp_path / 'artifact'
    write(project, {'worker_backend': 'codex', 'permission_mode': 'default'})
    saved = DshModelClient(project=project).context()
    write(project, {'worker_backend': 'claude_code'})
    write(elsewhere, {'worker_backend': 'dsh', 'model': 'wrong'})
    monkeypatch.setenv('REFACTORY_WORKER_CONTEXT', json.dumps(saved))
    monkeypatch.setenv('REFACTORY_MODEL_ID', 'wrong-environment')
    for client in (DshModelClient(), DshModelClient(project=elsewhere), DshModelClient(**saved)):
        assert client.route() == {key: saved[key] for key in client.route()}
    assert not resolve(elsewhere)['provenance']['file']['loaded']
    monkeypatch.delenv('REFACTORY_WORKER_CONTEXT')
    assert DshModelClient(project=project).route()['worker_backend'] == 'claude_code'
    assert DshModelClient(project=elsewhere).route()['model'] == 'wrong'


@pytest.mark.parametrize('settings, match', [
    ({'worker_backend': 'missing'}, 'unknown worker backend'),
    ({'worker_backend': 'codex', 'provider': 'openai'}, 'provider'),
    ({'worker_backend': 'codex', 'effort': 'high'}, 'effort'),
    ({'worker_backend': 'codex', 'permission_mode': 'acceptEdits'}, 'permission'),
    ({'model': 42}, 'strings'), ({'api_key': 'not-a-real-key'}, 'unknown routing fields'),
    ({'node_routes': {'emit': []}}, 'overrides must be objects'),
    ({'role_routes': []}, 'must be an object'),
])
def test_invalid_defaults_never_fall_back(tmp_path, settings, match):
    write(tmp_path, settings)
    with pytest.raises(ValueError, match=match):
        DshModelClient(project=tmp_path)


def test_console_chat_and_terminal_preparation_share_project_route(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    write(project, {'node_routes': {'emit': {'worker_backend': 'codex'}}})
    opened = console._open_mode('default_pack/create', project=project, workdir=tmp_path / 'chat')
    chat = json.loads(opened['commandEnv']['REFACTORY_WORKER_CONTEXT'])
    interactive.prepare('default_pack/create', project=project, workdir=tmp_path / 'terminal')
    terminal = json.loads((tmp_path / 'terminal/.refactory/run-config.json').read_text())['model_context']
    assert chat == terminal
    for run in ('chat', 'terminal'):
        specs = [json.loads(p.read_text()) for p in (tmp_path / run / '.refactory/worker-specs').glob('*.json')]
        emit = next(spec for spec in specs if spec['node_id'] == 'emit')
        assert emit['model_context']['worker_backend'] == 'codex'
        assert all(spec['model_context']['worker_backend'] == 'dsh' for spec in specs if spec['node_id'] != 'emit')


def test_profiles_override_project_and_refresh_keeps_snapshot(tmp_path):
    write(tmp_path, {'worker_backend': 'codex'})
    first = profiles.resolve(tmp_path, 'counting_pack/fixed_step')
    assert first['settings']['worker_backend'] == 'codex'
    profiles.save(tmp_path, 'explicit', {'settings': {'worker_backend': 'dsh'}})
    selected = profiles.resolve(tmp_path, 'counting_pack/fixed_step', name='explicit')
    assert selected['settings']['worker_backend'] == 'dsh'
    write(tmp_path, {'worker_backend': 'claude_code'})
    refreshed = profiles.refresh(tmp_path, first['mode'], first['settings'], first)
    assert refreshed['settings'] == first['settings']
    assert refreshed['worker_configuration'] == first['worker_configuration']
    assert refreshed['context_hash'] == first['context_hash']


def test_profile_creation_captures_defaults_and_switch_clears_profile_model(tmp_path):
    write(tmp_path, {'worker_backend': 'dsh', 'provider': 'provider', 'model': 'dsh-model'})
    saved = profiles.save(tmp_path, 'from-file', {'settings': {}})
    assert saved['settings']['provider'] == 'provider'
    resolved = profiles.resolve(tmp_path, 'counting_pack/fixed_step', name='from-file',
                                overrides={'worker_backend': 'codex'})
    assert resolved['settings']['worker_backend'] == 'codex'
    assert resolved['settings']['provider'] == resolved['settings']['model'] == ''
    assert resolved['worker_configuration']['provenance']['fields']['worker_backend'] == 'explicit-launch'


def test_direct_mode_resume_uses_recorded_route_not_a_changed_file(tmp_path, monkeypatch):
    from refactory_packages.counting_pack.mode import FixedStep
    from refactory_dsh.nn import executor
    write(tmp_path, {'worker_backend': 'codex', 'permission_mode': 'default'})
    client = DshModelClient(project=tmp_path)
    run = tmp_path / 'run'
    FixedStep().run(run, model=client)
    path = run / executor.PROGRESS
    record = json.loads(path.read_text())
    assert record['model_context']['worker_backend'] == 'codex'
    record.update(node=FixedStep().graph().start, outcome='pending')
    path.write_text(json.dumps(record))
    write(tmp_path, {'worker_backend': 'claude_code'})
    seen = []
    monkeypatch.setattr(executor, 'execute', lambda *args, **kwargs: seen.append(kwargs['model'].context()))
    FixedStep.resume(run, model=DshModelClient(project=tmp_path))
    assert seen[0]['worker_backend'] == 'codex'
    assert seen[0]['permission_mode'] == 'default'


GATEWAY = {"apiKeyEnv": "LITELLM_API_KEY", "api": "anthropic-messages",
           "baseURL": "https://gateway.example/v1",
           "models": [{"id": "gateway-model", "name": "gateway-model"}]}


def test_provider_config_flows_to_context_and_worker_specs(tmp_path):
    write(tmp_path, {'provider': 'gateway', 'model': 'gateway-model',
                     'provider_config': {'gateway': GATEWAY}})
    client = DshModelClient(project=tmp_path)
    assert client.context()['provider_config'] == {'gateway': GATEWAY}
    assert client.context()['routing_provenance']['fields']['provider_config'] == 'project-file'
    # The declared route survives the subprocess boundary: a worker spec rebuilt
    # from the saved context resolves the same provider profile.
    rebuilt = DshModelClient(**client.context())
    assert rebuilt.context()['provider_config'] == {'gateway': GATEWAY}


def test_provider_config_survives_saved_and_nested_contexts(tmp_path, monkeypatch):
    project, elsewhere = tmp_path / 'project', tmp_path / 'artifact'
    write(project, {'provider_config': {'gateway': GATEWAY}})
    saved = DshModelClient(project=project).context()
    write(project, {'provider_config': {'other': GATEWAY}})
    write(elsewhere, {'provider_config': {'wrong': GATEWAY}})
    monkeypatch.setenv('REFACTORY_WORKER_CONTEXT', json.dumps(saved))
    assert DshModelClient().context()['provider_config'] == {'gateway': GATEWAY}
    monkeypatch.delenv('REFACTORY_WORKER_CONTEXT')
    assert DshModelClient(project=project).context()['provider_config'] == {'other': GATEWAY}


def test_explicit_launch_clears_project_provider_config(tmp_path):
    write(tmp_path, {'provider_config': {'gateway': GATEWAY}})
    # Route maps replace their lower layer as a whole, and so does the
    # provider-profile map: an explicit empty object is a real choice.
    explicit = DshModelClient(project=tmp_path, provider_config={})
    assert explicit.context()['provider_config'] == {}
    assert DshModelClient(project=tmp_path, provider_config={'launch': GATEWAY}).context() \
        ['provider_config'] == {'launch': GATEWAY}


@pytest.mark.parametrize('settings, match', [
    ({'provider_config': []}, 'must be an object keyed by nonempty provider names'),
    ({'provider_config': {'': GATEWAY}}, 'must be an object keyed by nonempty provider names'),
    ({'provider_config': {'gateway': 'https://gateway.example'}}, 'provider_config.gateway must be an object'),
    ({'provider_config': {'gateway': {'apiKey': 'not-a-real-key'}}}, 'credential value'),
    ({'provider_config': {'gateway': {'api_key': 'not-a-real-key'}}}, 'credential value'),
])
def test_invalid_provider_config_never_falls_back(tmp_path, settings, match):
    write(tmp_path, settings)
    with pytest.raises(ValueError, match=match):
        DshModelClient(project=tmp_path)


def test_run_level_setting_sources_reach_the_search_and_the_run(tmp_path):
    """A run-level ``setting_sources`` in the project file (docs/worker-routing.md)
    resolves for ``refactory optimize`` (profiles/LoopConfig) and for a run
    (``DshModelClient(project=...)``), as effort does; it was refused as an unknown
    search setting, and dropped by the run's client."""
    write(tmp_path, {'worker_backend': 'claude_code', 'effort': 'medium', 'setting_sources': 'user,project'})
    snapshot = profiles.resolve(tmp_path, 'counting_pack/fixed_step')
    assert snapshot['settings']['setting_sources'] == 'user,project'
    assert snapshot['worker_configuration']['provenance']['fields']['setting_sources'] == 'project-file'
    assert DshModelClient(project=tmp_path).route()['setting_sources'] == 'user,project'
    # A node's own route map entry still overrides the run's.
    client = DshModelClient(project=tmp_path, node_routes={'solve': {'setting_sources': 'none'}})
    assert client.for_node('solve').route()['setting_sources'] == 'none'
    assert client.for_node('other').route()['setting_sources'] == 'user,project'
    # An explicit launch flag beats the project file.
    flagged = profiles.resolve(tmp_path, 'counting_pack/fixed_step', overrides={'setting_sources': 'user'})
    assert flagged['settings']['setting_sources'] == 'user'
    # Only claude_code loads Claude Code settings.
    with pytest.raises(ValueError, match='does not support setting_sources'):
        profiles.resolve(tmp_path, 'counting_pack/fixed_step',
                         overrides={'worker_backend': 'codex', 'setting_sources': 'user'})


def test_a_run_without_setting_sources_keeps_its_evaluation_context(tmp_path, monkeypatch):
    """A search that sets no settings sources digests as it did before the field
    existed, so a run started then still resumes (its saved context_hash matches)."""
    write(tmp_path, {'worker_backend': 'dsh'})
    current = profiles.resolve(tmp_path, 'counting_pack/fixed_step')['context_hash']
    before = profiles.defaults()
    monkeypatch.setattr(profiles, 'defaults', lambda: {k: v for k, v in before.items() if k != 'setting_sources'})
    assert profiles.resolve(tmp_path, 'counting_pack/fixed_step')['context_hash'] == current


def test_run_level_claude_executable_reaches_the_search_and_the_run(tmp_path, monkeypatch):
    """A run-level ``claude_executable`` in the project file resolves for ``refactory
    optimize`` and for a run, as ``setting_sources`` does, and beats the environment's."""
    write(tmp_path, {'worker_backend': 'claude_code', 'claude_executable': '/opt/claude/bin/claude'})
    monkeypatch.setenv('REFACTORY_CLAUDE_EXECUTABLE', '/env/claude')
    snapshot = profiles.resolve(tmp_path, 'counting_pack/fixed_step')
    assert snapshot['settings']['claude_executable'] == '/opt/claude/bin/claude'
    assert snapshot['worker_configuration']['provenance']['fields']['claude_executable'] == 'project-file'
    assert DshModelClient(project=tmp_path).route()['claude_executable'] == '/opt/claude/bin/claude'
    client = DshModelClient(project=tmp_path, node_routes={'solve': {'claude_executable': '/node/claude'}})
    assert client.for_node('solve').route()['claude_executable'] == '/node/claude'
    assert client.for_node('other').route()['claude_executable'] == '/opt/claude/bin/claude'
    # Without the file's choice, the environment's applies.
    write(tmp_path, {'worker_backend': 'claude_code'})
    assert DshModelClient(project=tmp_path).route()['claude_executable'] == '/env/claude'
    with pytest.raises(ValueError, match='does not support claude_executable'):
        profiles.resolve(tmp_path, 'counting_pack/fixed_step',
                         overrides={'worker_backend': 'codex', 'claude_executable': '/opt/claude'})


def test_a_run_without_claude_executable_keeps_its_evaluation_context(tmp_path, monkeypatch):
    """A search on the bundled Claude Code digests as it did before the field existed."""
    write(tmp_path, {'worker_backend': 'dsh'})
    current = profiles.resolve(tmp_path, 'counting_pack/fixed_step')['context_hash']
    before = profiles.defaults()
    monkeypatch.setattr(profiles, 'defaults', lambda: {k: v for k, v in before.items() if k != 'claude_executable'})
    assert profiles.resolve(tmp_path, 'counting_pack/fixed_step')['context_hash'] == current


@pytest.mark.parametrize("variable, said", [
    ("PATH", "refactory's own commands use"), ("HOME", "refactory's own commands use"),
    ("REFACTORY_WORKER_CONTEXT", "refactory's own commands use"), ("SRF_ANYTHING", "refactory's own commands use"),
    ("not a name", "must be the name of an environment variable"), (7, "must be the name"),
    ("ANTHROPIC_API_KEY", "the key of anthropic"),
])
def test_a_provider_may_not_name_a_reserved_variable_as_its_key(variable, said):
    """A run's commands are handed the variable a provider names as its key, so it cannot
    be one their own environment is made of (``PATH`` would replace the commands' PATH), nor
    a built-in provider's key under another provider's name. A built-in names its own.

    Mutation: drop `_check_key_variable` from validate_provider_config → each is accepted."""
    from refactory_dsh.worker_config import validate_provider_config

    with pytest.raises(ValueError, match=said):
        validate_provider_config({"gateway": {"apiKeyEnv": variable}})
    validate_provider_config({"anthropic": {"apiKeyEnv": "ANTHROPIC_API_KEY"},
                              "gateway": {"apiKeyEnv": "LITELLM_API_KEY"}, "local": {}})
