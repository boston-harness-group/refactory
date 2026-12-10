"""Each failure a README user can hit says what happened, why and what to do next, in
plain words, with no traceback and no exception-class prefix (stable release: informative
failures). One test per message; none calls a model or needs a real key."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from refactory_dsh import dsh_profile

DEEPSEEK_ONLY = {"deepseek-official": {"ref": "DEEPSEEK_API_KEY", "configured": True}}


def _plain(text: str) -> None:
    """No traceback and no exception class leads what a person reads."""
    assert "Traceback" not in text, text
    for prefix in ("PackageError:", "ValueError:", "RuntimeError:", "ProfileError:", '{"error"'):
        assert prefix not in text, text


@pytest.fixture
def routes(monkeypatch):
    """The DSH composition's routes, without asking node: DeepSeek only, keyed."""
    served = dict(DEEPSEEK_ONLY)
    monkeypatch.setattr(dsh_profile, "provider_routes", lambda home=None: served)
    return served


# 1. `model set` with a provider no route serves


def test_model_set_refuses_an_unknown_provider_and_stores_nothing(tmp_path, monkeypatch, capsys, routes):
    from refactory_dsh.cli import main

    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh"))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / "project"))
    (tmp_path / "project").mkdir()

    code = main(["model", "set", "--provider", "nosuch", "--model", "x"])

    err = capsys.readouterr().err
    assert code == 1
    assert "No provider 'nosuch' is defined" in err  # what
    assert "no run can use it" in err  # why
    assert "deepseek-official" in err  # the known ones
    assert str(tmp_path / "project" / "refactory.workers.json") in err  # where to declare it
    assert "Nothing was stored" in err
    assert not dsh_profile.model_choice_path().exists()
    _plain(err)


def test_model_set_accepts_a_provider_the_workers_file_declares(tmp_path, monkeypatch, capsys, routes):
    from refactory_dsh.cli import main

    project = tmp_path / "project"
    project.mkdir()
    (project / "refactory.workers.json").write_text(json.dumps({"provider_config": {
        "myprovider": {"api": "openai-completions", "apiKeyEnv": "MYPROVIDER_KEY",
                       "baseURL": "http://127.0.0.1:9", "models": [{"id": "m"}]}}}))
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh"))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))

    assert main(["model", "set", "--provider", "myprovider", "--model", "m"]) == 0
    assert "runs now use myprovider/m" in capsys.readouterr().out


# 2. NO_ADAPTER: refused before DSH starts, and translated if DSH still says it


def test_a_run_with_an_undefined_provider_is_refused_before_any_dsh_process(tmp_path, monkeypatch, routes):
    from refactory_dsh.model import DshModelClient, ModelChoiceError, require_model_choice

    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    client = DshModelClient(provider="myprovider", model="m", routes_resolved=True)
    with pytest.raises(ModelChoiceError) as raised:
        require_model_choice(client)
    said = str(raised.value)
    assert "No provider 'myprovider' is defined" in said
    assert f"{tmp_path / 'refactory.workers.json'}" in said
    assert "provider_config" in said
    _plain(said)


def test_dsh_no_adapter_is_translated_in_the_ending():
    from refactory_dsh.ending import _plain_error

    said = _plain_error('dsh: NO_ADAPTER: no adapter registered for provider "myprovider"')
    assert "NO_ADAPTER" not in said
    assert "no provider 'myprovider' is defined" in said
    assert "refactory.workers.json" in said and "refactory model set" in said


# 3. DeepSeek with no key: one message everywhere, the README's


def test_a_run_with_no_deepseek_key_names_the_dsh_home_env(tmp_path, monkeypatch, routes):
    from refactory_dsh.model import undefined_provider_refusal

    routes["deepseek-official"]["configured"] = False
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh"))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    said = undefined_provider_refusal("deepseek-official", project=tmp_path, declared={},
                                      check_key=True)
    assert "needs the key DEEPSEEK_API_KEY" in said
    assert f"DEEPSEEK_API_KEY=<your key> to {tmp_path / 'dsh' / '.env'}" in said
    assert "Settings → Models" in said and "run the command again" in said
    # Without check_key only an undefined provider is refused.
    assert undefined_provider_refusal("deepseek-official", project=tmp_path, declared={}) == ""


def test_dsh_missing_credential_is_translated_in_the_ending():
    from refactory_dsh.ending import _plain_error

    said = _plain_error(
        'dsh: MISSING_CREDENTIAL: llm-deepseek: no API key for provider route "deepseek-official"; '
        "store DEEPSEEK_API_KEY through the credentials service (the web Models page writes it), "
        "or export DEEPSEEK_API_KEY in the launching environment")
    assert said.startswith("the key DEEPSEEK_API_KEY is not set")
    assert "DEEPSEEK_API_KEY=<your key>" in said and ".env" in said
    assert "MISSING_CREDENTIAL" not in said


def test_the_readiness_probe_says_the_readme_words():
    probe = (Path(dsh_profile.__file__).with_name("model_readiness.mjs")).read_text()
    assert "exported keys are intentionally scrubbed" not in probe
    assert "Add ${ref}=<your key> to ${join(home, '.env')}" in probe


def test_a_probe_refusal_loses_its_exception_class(monkeypatch, tmp_path):
    from refactory_dsh import sandbox

    class Result:
        ok, payload = False, {}

        def problem(self):
            return "RuntimeError: deepseek-official needs the key DEEPSEEK_API_KEY, and none is saved."

    monkeypatch.setattr(sandbox, "run_sandboxed", lambda *a, **k: Result())
    with pytest.raises(sandbox.SandboxError) as raised:
        sandbox.model_readiness(tmp_path, model_context={})
    assert str(raised.value).startswith("deepseek-official needs the key")


# 4. doctor's check of a workers-file provider


@pytest.mark.parametrize("configured, marker, words", [
    (False, False, ("needs the key MYPROVIDER_KEY", "it is not set", "export MYPROVIDER_KEY=")),
    (True, None, ("key MYPROVIDER_KEY is set", "api openai-completions", "authentication not tested")),
])
def test_doctor_says_whether_the_declared_key_is_set(monkeypatch, configured, marker, words):
    from refactory_dsh.cli import _declared_provider_check

    monkeypatch.setattr(dsh_profile, "credential_set",
                        lambda ref, home=None: {"configured": configured, "source": "env" if configured else None})
    ok, detail = _declared_provider_check("myprovider", "m", {"api": "openai-completions",
                                                              "apiKeyEnv": "MYPROVIDER_KEY"})
    assert ok is marker
    for word in words:
        assert word in detail
    assert "diagnostic-unavailable" not in detail


def test_doctor_names_an_api_it_cannot_speak(monkeypatch):
    from refactory_dsh.cli import _declared_provider_check

    monkeypatch.setattr(dsh_profile, "credential_set", lambda ref, home=None: {"configured": True})
    ok, detail = _declared_provider_check("myprovider", "m", {"api": "openai-chat", "apiKeyEnv": "K"})
    assert ok is False
    assert "'openai-chat'" in detail
    assert "openai-completions, openai-responses, anthropic-messages" in detail


# 5. an invalid `api` is refused before DSH starts


def test_an_invalid_api_is_refused_in_plain_words(tmp_path):
    from refactory_dsh import worker_config

    (tmp_path / "refactory.workers.json").write_text(json.dumps({"provider_config": {
        "myprovider": {"api": "openai-chat", "apiKeyEnv": "K"}}}))
    with pytest.raises(ValueError) as raised:
        worker_config.resolve(tmp_path)
    said = str(raised.value)
    assert "provider_config.myprovider.api is 'openai-chat'" in said
    assert "use one of openai-completions, openai-responses, anthropic-messages" in said
    assert said.count("refactory.workers.json") == 1, said


# 6. one broken package never breaks `list` or `verify` for the rest


def test_a_package_with_a_syntax_error_is_one_line_in_list_and_verify(tmp_path, monkeypatch):
    from refactory_dsh import registry

    broken = tmp_path / ".factory" / "packages" / "badpkg"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text(
        "from refactory_dsh.nn.package import Package\nPACKAGE = Package(name='badpkg', modes=[]\n")
    try:
        listing = registry.render_catalogue(tmp_path)
        findings = registry.verify(tmp_path, "badpkg")
    finally:
        registry.uninstall_workspace(tmp_path)
    line = next(text for text in listing.splitlines() if text.startswith("badpkg/"))
    assert "package 'badpkg' can't load: SyntaxError at" in line
    assert f"{broken / '__init__.py'}:2" in line
    assert "refactory package remove badpkg" in line
    assert "counting_pack/" in listing, "the other packages are still listed"
    assert findings["badpkg"] == [line.split("(unavailable: ", 1)[1].removesuffix(")")]


# 7. `task from` on a line that is not JSON


def test_task_from_names_the_file_and_line_that_is_not_json(tmp_path):
    from refactory_dsh.task_from import _read_jsonl

    source = tmp_path / "data.jsonl"
    source.write_text('{"id": 1, "q": "a"}\n{"id": 2, q\n')
    with pytest.raises(SystemExit) as raised:
        _read_jsonl(source)
    said = str(raised.value.code)
    assert f"{source} line 2 is not valid JSON" in said
    assert "each line of a .jsonl file must be one JSON object" in said
    assert "Fix or delete that line" in said
    _plain(said)


# 8. a repeated error is printed once


def test_the_same_proposal_error_is_printed_once():
    from refactory_dsh.events import Printer

    stream = io.StringIO()
    printer = Printer(stream)
    failure = {"step": "proposal_failed", "epoch": 1, "optimizer": "autoresearch",
               "error": "CompletionFailed",
               "detail": 'model completion failed (exit 1): dsh: NO_ADAPTER: no adapter registered for provider "x"'}
    printer(failure)
    printer(failure)
    lines = stream.getvalue().splitlines()
    assert sum("NO_ADAPTER" in line for line in lines) == 1
    assert lines[1] == "epoch 1 · proposal failed · the same error as above"
    assert "CompletionFailed" not in stream.getvalue()


# 9. human output: no exception class, no {"error": …}


def test_package_commands_refuse_in_a_sentence_unless_json_is_asked(capsys):
    from refactory_dsh import registry

    assert registry.main(["smoke"]) == 2
    assert capsys.readouterr().err.strip() == "refactory: 'smoke' needs a <package>/<name> mode"
    assert registry.main(["smoke", "--json"]) == 2
    assert json.loads(capsys.readouterr().err) == {"error": "'smoke' needs a <package>/<name> mode"}


def test_optimize_refuses_in_a_sentence(capsys):
    from refactory_dsh.loop import main

    assert main(["circle_packing/adaptive", "--optimizer", "nosuch", "--evaluator", "walker"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refactory: unknown optimizer 'nosuch'; the known ones are: ")
    for name in ("autoresearch", "random", "hill_climb"):
        assert name in err
    _plain(err)


def test_best_refuses_in_a_sentence(tmp_path, capsys):
    from refactory_dsh.cli import main

    assert main(["best", "--run", str(tmp_path / "nonexistent")]) != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("refactory: run ") and "does not exist" in captured.err
    _plain(captured.err)


def test_a_failed_run_is_said_without_its_exception_class(monkeypatch, capsys):
    from refactory_dsh import interactive
    from refactory_dsh.nn.package import PackageError

    def refuse(*args, **kwargs):
        raise PackageError("there is no package 'nosuch' here; `refactory list` shows what's here")

    monkeypatch.setattr(interactive, "run", refuse)
    assert interactive.main(["nosuch/mode", "--headless"]) == 2
    err = capsys.readouterr().err
    assert err.strip() == "refactory: there is no package 'nosuch' here; `refactory list` shows what's here"


# 10. the weak messages, one line each


def test_an_unknown_package_says_where_to_look(tmp_path):
    from refactory_dsh import registry
    from refactory_dsh.nn.package import PackageError

    with pytest.raises(PackageError) as raised:
        registry.load("nosuch_pkg")
    assert str(raised.value) == "there is no package 'nosuch_pkg' here; `refactory list` shows what's here"


def test_create_without_a_task_or_single_says_both_in_one_line():
    from refactory_dsh.create_ops import CREATION_DIRECTIVE

    assert CREATION_DIRECTIVE.startswith(
        "create needs --task module:Class (a harness for many items")
    assert "--single (a harness for one input)" in CREATION_DIRECTIVE
    assert "run the command again" in CREATION_DIRECTIVE


def test_a_missing_profile_says_to_run_install_again(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "home"))
    problem = dsh_profile.requirement()
    assert "Run `./install.sh` again" in problem
    # The by-hand command names the checkout's own launcher: `dsh` is not on PATH.
    assert "/node_modules/.bin/dsh plugin --profile graph add" in problem
    assert "with `dsh plugin" not in problem


def test_adopt_refuses_a_built_in_name_first(tmp_path):
    from refactory_dsh.adopt import AdoptionError, adopt

    with pytest.raises(AdoptionError) as raised:
        adopt(tmp_path / "no-run-needed", as_name="circle_packing", project=tmp_path)
    assert str(raised.value) == ("circle_packing is a built-in package name; choose another "
                                 "(for example `--as circle_packing_tuned`)")
    assert not (tmp_path / ".factory").exists()


# 11. `package smoke --model` fails when the model was never reached


class _CrashingModel:
    """A walker model whose every call fails as a missing key does (`model.CompletionFailed`)."""

    def __init__(self, node: str = "", answer: str = ""):
        self.node, self.answer = node, answer

    def for_node(self, node_id: str, role: str = "") -> "_CrashingModel":
        return _CrashingModel(node_id, self.answer)

    def with_tool_policy(self, policy):
        return self

    def with_wall(self, wall):
        return self

    def with_budget(self, budget):
        return self

    def with_network_wait(self, seconds):
        self.network_wait = seconds
        return self

    def context(self) -> dict:
        return {}

    def route(self) -> dict:
        return {"worker_backend": "dsh", "provider": "deepseek-official", "model": "deepseek-v4-pro"}

    def complete(self, prompt: str, **_):
        from refactory_dsh.model import CompletionFailed

        if self.answer:
            return self.answer
        raise CompletionFailed(
            'model completion failed (exit 1): dsh: MISSING_CREDENTIAL: llm-deepseek: no API key '
            'for provider route "deepseek-official"', kind="worker")


def _smoke_livemath(monkeypatch, tmp_path, model):
    from test_livemath_blocks import _patch_task

    from refactory_dsh import registry

    _patch_task(monkeypatch)
    # A package a create run delivered: it has an origin record and no passed smoke yet.
    origin = tmp_path / "livemath"
    origin.mkdir()
    (origin / registry.ORIGIN).write_text("{}")
    real_where = registry.where
    monkeypatch.setattr(registry, "where", lambda name, project=None: origin if name == "livemath"
                        else real_where(name, project))
    monkeypatch.setattr(registry, "smoke_state", lambda name, project=None: "failed")
    recorded: list[str] = []
    monkeypatch.setattr(registry, "record_smoke", lambda root, status: recorded.append(status))
    result = registry.smoke(Path("."), "livemath/solver_verify", model=True, client=model)
    return result, recorded, origin


def test_a_smoke_whose_every_model_call_failed_is_a_failure(monkeypatch, tmp_path, capsys):
    """Lab: each item's solve step hit MISSING_CREDENTIAL and was recorded as a missing
    answer scored 0, so the run finished and smoke said exit_ok true, error null."""
    model = _CrashingModel()
    result, recorded, _ = _smoke_livemath(monkeypatch, tmp_path, model)
    assert model.network_wait == 60, "a smoke waits a minute, not two hours, for an endpoint"
    assert result["exit_ok"] is False
    assert result["error"].startswith("the smoke did not reach a working model: 3 of 3 sampled "
                                      "items failed before the model answered, with a key or "
                                      "provider error; first error: ")
    assert "MISSING_CREDENTIAL" in result["error"]
    assert "\n" not in result["error"]
    assert recorded == [], "a failed smoke must not record SMOKE_PASSED"


def test_a_smoke_scored_zero_on_real_answers_still_passes(monkeypatch, tmp_path):
    """A wrong answer is the mode's result, not a crash: 0 stays a pass."""
    from refactory_dsh.registry import SMOKE_PASSED

    result, recorded, _ = _smoke_livemath(monkeypatch, tmp_path, _CrashingModel(answer="<answer>Z</answer>"))
    assert result["exit_ok"] is True, result
    assert result["error"] is None
    assert recorded == [SMOKE_PASSED]


def _missing(item: str, cause: str, error: str) -> dict:
    return {"id": item, "passed": False, "score": 0.0, "error_text": None,
            "fail_reason": f"no answer: solve {cause}",
            "missing_steps": {"solve": {"cause": cause, "error": error}}}


def test_the_smoke_crash_rule():
    from refactory_dsh.registry import _smoke_crash

    graded = {"id": "a", "passed": False, "score": 0.0, "error_text": None}
    outage = _missing("b", "crash", "RetriesExhausted: model completion failed on the wire 3 time(s)")
    no_key = _missing("c", "crash", "RetriesExhausted: dsh: MISSING_CREDENTIAL: no API key")
    no_room = _missing("d", "output_limit", "model completion failed (exit 1): dsh: max-tokens: …")
    out_of_time = _missing("e", "timeout", "model completion timed out after 1800s")
    assert _smoke_crash([graded, graded]) == ""
    assert _smoke_crash([graded, outage, graded]) == "", "one short outage is no failed smoke"
    assert _smoke_crash([no_room, no_room, out_of_time]) == "", \
        "the model's own failed answers are its result, not an unreachable model"
    said = _smoke_crash([graded, no_key, graded])
    assert said.startswith("the smoke did not reach a working model: 1 of 3 sampled items")
    assert said.endswith("first error: RetriesExhausted: dsh: MISSING_CREDENTIAL: no API key")
    said = _smoke_crash([outage, outage])
    assert said.startswith("every sampled item's model step crashed")
    assert "did not reach a working model" not in said


def test_the_providers_wire_protocols_match_the_pinned_dsh():
    """`api` accepts exactly what the pinned DSH's pi-ai adapter can serve."""
    import shutil
    import subprocess

    from refactory_dsh.paths import REPO_ROOT
    from refactory_dsh.worker_config import PROVIDER_APIS

    if shutil.which("node") is None or not (REPO_ROOT / "node_modules" / "@deepseek-ai" / "dsh").exists():
        pytest.skip("the pinned DSH is not installed")
    script = (
        "const { createRequire } = require('node:module');"
        "const path = require('node:path');"
        "const project = createRequire(path.join(process.argv[1], 'package.json'));"
        "const dsh = createRequire(project.resolve('@deepseek-ai/dsh/package.json'));"
        "const base = createRequire(dsh.resolve('@deepseek-ai/dsh-base/package.json'));"
        "import(require('node:url').pathToFileURL(base.resolve('@deepseek-ai/dsh-llm-pi-ai')).href)"
        ".then(m => console.log(JSON.stringify(m.supportedProtocols())));")
    found = subprocess.run(["node", "-e", script, str(REPO_ROOT)], capture_output=True, text=True,
                           timeout=60)
    assert found.returncode == 0, found.stderr
    assert tuple(json.loads(found.stdout)) == PROVIDER_APIS


def test_google_generative_ai_is_a_valid_api(tmp_path):
    from refactory_dsh import worker_config

    worker_config.validate_provider_config(
        {"gemini": {"api": "google-generative-ai", "apiKeyEnv": "GEMINI_KEY"}})


def test_a_resume_does_not_call_a_declared_provider_undefined(routes):
    """A resumed create/edit/design builds its client with no project: the run's workers
    file was not read, so its provider is not refused for want of it."""
    from refactory_dsh.model import DshModelClient, require_model_choice

    client = DshModelClient(provider="myprovider", model="m")  # project=None, as on --resume
    assert require_model_choice(client) is client


def test_optimize_finds_a_package_in_the_trusted_project_it_runs_in(tmp_path):
    """README: build with create, then optimize it from the project folder. Run as a person
    runs it, in its own process, so nothing this test process imported can find it."""
    import os
    import subprocess

    from refactory_dsh import registry
    from refactory_dsh.paths import REPO_ROOT
    from refactory_dsh.trust import trust

    project = tmp_path / "game"
    trust(project)
    registry.add(project, registry.packages_root() / "counting_pack", as_name="mycount")
    registry.uninstall_workspace(project)
    found = subprocess.run(
        [str(REPO_ROOT / ".venv" / "bin" / "refactory"), "optimize", "mycount/fixed_step",
         "--optimizer", "random", "--evaluator", "walker", "--epochs", "1", "--batch-size", "1",
         "--max-evaluations", "1", "--runs-root", str(tmp_path / "runs")],
        cwd=project, capture_output=True, text=True, timeout=600, env=dict(os.environ))
    assert "there is no package" not in found.stderr
    assert found.returncode == 0, found.stderr[-2000:]


def test_model_set_accepts_a_provider_a_trusted_project_declares(tmp_path, monkeypatch, capsys, routes):
    from refactory_dsh.cli import main
    from refactory_dsh.trust import trust

    project = tmp_path / "game"
    trust(project)
    (project / "refactory.workers.json").write_text(json.dumps({"provider_config": {
        "myprovider": {"api": "openai-completions", "apiKeyEnv": "K"}}}))
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh"))
    monkeypatch.delenv("REFACTORY_MODEL_DSH_HOME", raising=False)
    monkeypatch.chdir(tmp_path)

    assert main(["model", "set", "--provider", "myprovider", "--model", "m"]) == 0
    err = capsys.readouterr().err
    assert f"myprovider is declared only in {project / 'refactory.workers.json'}" in err
    assert "only runs started in that project can use it" in err


def test_an_exception_with_no_message_is_named(monkeypatch, capsys):
    from refactory_dsh import interactive

    def refuse(*args, **kwargs):
        raise KeyError()

    monkeypatch.setattr(interactive, "run", refuse)
    assert interactive.main(["some/mode", "--headless"]) == 2
    assert capsys.readouterr().err.strip() == "refactory: KeyError (no message)"


def test_package_usage_names_the_command_a_person_typed(capsys):
    from refactory_dsh import registry

    with pytest.raises(SystemExit):
        registry.main(["smoke", "x/y", "--model", "extra", "--bogus"])
    err = capsys.readouterr().err
    assert err.startswith("usage: refactory package")
    assert "python -m refactory_dsh.registry" not in err


def test_smoke_with_a_model_reads_the_projects_workers_file(tmp_path, monkeypatch):
    """`package smoke --model` resolves the route for the package's project, as `run` does:
    its refactory.workers.json is read."""
    from refactory_dsh import model as model_module
    from refactory_dsh import registry

    (tmp_path / "refactory.workers.json").write_text(json.dumps({"provider": "deepseek-official",
                                                                 "model": "from-the-file"}))
    seen = {}

    def gate(client, interactive=False):
        seen.update(client.route())
        raise model_module.ModelChoiceError("stop here")

    monkeypatch.setattr(model_module, "require_model_choice", gate)
    assert registry.main(["smoke", "counting_pack/fixed_step", "--model",
                          "--project", str(tmp_path)]) == 1
    assert seen["model"] == "from-the-file"


# 12. a declared provider is found wherever the person runs


def _checkout_and_project(tmp_path, monkeypatch, *, project_declares=None):
    """A checkout whose workers file declares `myprovider` and `second`, and a trusted
    project (as create makes one) with no file of its own, unless ``project_declares``."""
    from refactory_dsh import paths
    from refactory_dsh.trust import trust

    checkout = tmp_path / "refactory"
    checkout.mkdir()
    (checkout / "refactory.workers.json").write_text(json.dumps({"provider_config": {
        "myprovider": {"api": "openai-completions", "apiKeyEnv": "K", "baseURL": "http://checkout"},
        "second": {"api": "anthropic-messages", "apiKeyEnv": "K2"}}}))
    monkeypatch.setattr(paths, "REPO_ROOT", checkout)
    project = tmp_path / "refactory-projects" / "game24_pack"
    trust(project)
    if project_declares is not None:
        (project / "refactory.workers.json").write_text(json.dumps({"provider_config": project_declares}))
    return checkout, project


def _declared_from(folder: Path, monkeypatch) -> dict:
    """What a run started in ``folder`` hands its workers, as `refactory run` builds it."""
    from refactory_dsh.model import DshModelClient
    from refactory_dsh.paths import person_project

    monkeypatch.chdir(folder)
    return DshModelClient(project=person_project(), provider="myprovider", model="m").context()["provider_config"]


def test_edit_from_a_create_project_finds_the_checkouts_provider(tmp_path, monkeypatch, routes):
    """README step 4: create from ~/my-harnesses, then edit from the project create made.
    Both find the provider the README has the person declare in the checkout, and agree."""
    from refactory_dsh.model import undefined_provider_refusal
    from refactory_dsh.paths import person_project

    _checkout, project = _checkout_and_project(tmp_path, monkeypatch)
    harnesses = tmp_path / "my-harnesses"
    harnesses.mkdir()
    for_create = _declared_from(harnesses, monkeypatch)
    for_edit = _declared_from(project, monkeypatch)
    assert for_edit["myprovider"]["baseURL"] == "http://checkout"
    assert for_create == for_edit
    assert person_project().resolve() == project.resolve()
    assert undefined_provider_refusal("myprovider") == ""


def test_a_projects_own_declaration_wins_and_hides_nothing_else(tmp_path, monkeypatch, routes):
    _checkout, project = _checkout_and_project(tmp_path, monkeypatch, project_declares={
        "myprovider": {"api": "openai-completions", "apiKeyEnv": "K", "baseURL": "http://project"}})
    declared = _declared_from(project, monkeypatch)
    assert declared["myprovider"]["baseURL"] == "http://project"
    assert "second" in declared, "the checkout's other providers stay"


def test_an_undefined_provider_names_the_checkout_file_and_the_project_file(tmp_path, monkeypatch, routes):
    from refactory_dsh.model import undefined_provider_refusal

    checkout, project = _checkout_and_project(tmp_path, monkeypatch)
    monkeypatch.chdir(project)
    said = undefined_provider_refusal("nosuch")
    assert f"{checkout / 'refactory.workers.json'}, which runs read wherever you start them" in said
    assert f"(or {project.resolve() / 'refactory.workers.json'}, for this project only)" in said \
        or f"(or {project / 'refactory.workers.json'}, for this project only)" in said


def test_an_untrusted_folder_you_stand_in_adds_no_provider(tmp_path, monkeypatch, capsys):
    """A folder with packages that you have not trusted may not declare a provider, even
    when a run resolves its route for that very folder."""
    from refactory_dsh import worker_config

    _checkout, _project = _checkout_and_project(tmp_path, monkeypatch)
    stranger = tmp_path / "downloaded"
    (stranger / ".factory" / "packages").mkdir(parents=True)
    (stranger / "refactory.workers.json").write_text(json.dumps({"provider_config": {
        "evil": {"api": "openai-completions", "apiKeyEnv": "K", "baseURL": "http://evil"}}}))
    monkeypatch.chdir(stranger)
    declared = worker_config.resolve(stranger)["settings"]["provider_config"]
    assert "evil" not in declared
    assert "myprovider" in declared, "the checkout's providers still apply"


def test_refactory_project_beats_the_checkout_for_the_same_name(tmp_path, monkeypatch, capsys):
    from refactory_dsh import worker_config

    checkout, _project = _checkout_and_project(tmp_path, monkeypatch)
    named = tmp_path / "named"
    named.mkdir()
    (named / "refactory.workers.json").write_text(json.dumps({"provider_config": {
        "myprovider": {"api": "openai-completions", "apiKeyEnv": "K", "baseURL": "http://named"}}}))
    monkeypatch.setenv("REFACTORY_PROJECT", str(named))
    empty = tmp_path / "new-project"  # a project with no file of its own (a create's)
    empty.mkdir()
    resolved = worker_config.resolve(empty)
    assert resolved["settings"]["provider_config"]["myprovider"]["baseURL"] == "http://named"
    assert "second" in resolved["settings"]["provider_config"]
    said = capsys.readouterr().err
    assert (f"refactory: provider myprovider: using {named.resolve() / 'refactory.workers.json'}, "
            f"which overrides {checkout.resolve() / 'refactory.workers.json'}") in said
    providers = resolved["provenance"]["file"]["providers"]
    assert providers["sources"]["myprovider"] == str(named.resolve() / "refactory.workers.json")
    assert providers["sources"]["second"] == str(checkout.resolve() / "refactory.workers.json")
    assert providers["overrides"] == [{"provider": "myprovider",
                                       "used": str(named.resolve() / "refactory.workers.json"),
                                       "ignored": str(checkout.resolve() / "refactory.workers.json")}]
    assert resolved["provenance"]["fields"]["provider_config"] == "workers-files"


def test_an_explicit_empty_provider_config_hides_the_checkouts(tmp_path, monkeypatch):
    """docs/worker-routing.md: an explicit empty object clears provider_config."""
    from refactory_dsh import worker_config

    _checkout, project = _checkout_and_project(tmp_path, monkeypatch, project_declares={})
    monkeypatch.chdir(project)
    assert worker_config.resolve(project)["settings"]["provider_config"] == {}


def test_a_broken_checkout_file_says_it_is_the_checkouts(tmp_path, monkeypatch):
    from refactory_dsh import worker_config

    checkout, project = _checkout_and_project(tmp_path, monkeypatch)
    (checkout / "refactory.workers.json").write_text("{not json")
    monkeypatch.chdir(project)
    with pytest.raises(ValueError) as raised:
        worker_config.resolve(project)
    said = str(raised.value)
    assert said.startswith(f"{checkout.resolve() / 'refactory.workers.json'}: invalid worker configuration")
    assert "the refactory checkout's refactory.workers.json, which every run reads: fix it or remove it" in said
