"""One flag builder for `refactory run` and the walker's mains (dm-134, #436 gap 22).

Each run flag is given to both real entry points, `refactory run` (which forwards to
`refactory_dsh.interactive`, the spine's launcher) and `python -m refactory_dsh.design`
(the walker's main), and what each would run with is captured where it is handed on: the
knobs, the model route, the resource limits and the gates answered up front must be the
same. A flag one runtime cannot honour is refused there, with a message naming what to use
instead, and a resume refuses every flag that would change the run it continues.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import cli, create, design, edit, interactive, run_flags
from refactory_dsh.nn import RunResult

#: A design run answered up front says how it will deliver, which asks gh for its login.
pytestmark = pytest.mark.usefixtures("fake_gh")


@pytest.fixture(autouse=True)
def _no_provider_credentials(monkeypatch):
    """These tests start runs on both runtimes: none of them may reach a real model."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_VERTEX_PROJECT_ID", "CLAUDE_CODE_USE_VERTEX", "CLOUD_ML_REGION",
                 "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.delenv(name, raising=False)


BRIEF = "Change tool.py to VERSION 2."
BASE = ["--name", "tool", "--check", "true"]

#: Each flag, as one case: what both commands are given.
CASES: dict[str, tuple[bool, list[str]]] = {
    "name and check": (False, []),
    "--knob": (False, ["--knob", "check_timeout_s=60", "--knob", "self_check_fixups=1"]),
    "--attempts": (False, ["--attempts", "2"]),
    "--workdir": (False, ["--workdir", "the-run"]),
    "--target, --base, --setup, --generate": (False, ["--target", ".", "--base", "v1", "--setup", "make",
                                                      "--generate", "make gen"]),
    "--no-worktree": (False, ["--no-worktree"]),
    "--no-pr": (False, ["--no-pr"]),
    "--no-graph": (False, ["--no-graph"]),
    "--refine": (False, ["--refine", "octo/app#3", "--review-comments"]),
    "--finish, --items": (False, ["--refine", "octo/app#3", "--finish", "--items", "qa-1,qa-2"]),
    "--worker-backend, --effort, --permission-mode": (False, ["--worker-backend", "codex", "--effort", "high",
                                                              "--permission-mode", "default"]),
    "--setting-sources": (False, ["--worker-backend", "claude_code", "--setting-sources", "user,project"]),
    "--claude-executable": (False, ["--worker-backend", "claude_code", "--claude-executable", "~/bin/claude"]),
    "--role-routes, --node-routes": (False, ["--role-routes", '{"builder": {"model": "m2"}}',
                                             "--node-routes", '{"emit": {"model": "m3"}}']),
    "--model-timeout": (False, ["--model-timeout", "90"]),
    "elapsed limits": (False, ["--max-elapsed-s", "100", "--validation-reserve-s", "10"]),
    "token limits": (False, ["--max-tokens", "1000", "--validation-reserve-tokens", "10", "--warn-tokens", "50"]),
    "--provider, --model": (False, ["--provider", "prov", "--model", "mod"]),
    "--approve": (False, ["--approve", "gate_strategy=proceed"]),
    "--verdict, the alias": (False, ["--verdict", "gate_strategy=proceed"]),
    "--headless": (False, ["--headless"]),
    "--omit-steering": (False, ["--omit-steering"]),
    "--unverified-ok": (False, ["--unverified-ok"]),
}
#: The flags one runtime cannot honour, and the runtime that refuses them.
REFUSED = {"--timeout": "walker", "--intent": "both", "--source": "both", "--source-format": "both",
           "--source-project": "both", "--repair-attempts": "both", "--network": "walker",
           "--allow-secret": "walker"}


def _shared_options() -> set[str]:
    parser = argparse.ArgumentParser()
    run_flags.add_arguments(parser)
    return {option for action in parser._actions for option in action.option_strings  # noqa: SLF001
            if option.startswith("--") and option != "--help"}


def _spine(monkeypatch, fast: bool, flags: list[str]) -> dict[str, Any]:
    """`refactory run`, forwarded to the spine's launcher, which is stopped where it would run."""
    seen: dict[str, Any] = {}

    def run(identifier, **kwargs):
        seen.update(kwargs, identifier=identifier)
        return 0

    monkeypatch.setattr(interactive, "run", run)
    assert cli.main(["run", BRIEF, *BASE, *flags]) == 0
    return seen


def _walker(monkeypatch, tmp_path: Path, fast: bool, flags: list[str]) -> dict[str, Any]:
    """`python -m refactory_dsh.design`, stopped where it would walk the graph."""
    seen: dict[str, Any] = {}

    class Client:
        def __init__(self, **kwargs):
            seen["route"] = {key: value for key, value in kwargs.items() if key != "project"}

        def context(self):
            return {"route": "recorded"}

        def route(self):
            return {}

    def prepare_run(state, workdir, **kwargs):
        seen["prepared"] = kwargs
        Path(workdir).mkdir(parents=True, exist_ok=True)
        return Path(workdir) / "graphs"

    def walk(self, workdir, **kwargs):
        seen["walked"] = {**kwargs, "knobs": self.values()}
        return RunResult(exit_ok=True, facts={})

    real_parse = create.parse_verdicts

    def parse_verdicts(pairs):
        seen["approve"] = list(pairs)
        return real_parse(pairs)

    monkeypatch.setattr("refactory_dsh.model.DshModelClient", Client)
    monkeypatch.setattr("refactory_dsh.run_preparation.prepare_run", prepare_run)
    monkeypatch.setattr("refactory_dsh.create.parse_verdicts", parse_verdicts)
    monkeypatch.setattr(design.DesignMode, "run", walk)
    monkeypatch.chdir(tmp_path)
    assert design.main(["--brief", BRIEF, *BASE, *flags]) == 0
    return seen


def _route(spine: dict[str, Any]) -> dict[str, Any]:
    """The route the spine's launcher builds its model client from, as the walker's is given."""
    found = {key: spine[key] for key in ("provider", "model", "worker_backend", "effort", "permission_mode",
                                         "setting_sources", "claude_executable")
             if spine.get(key)}
    found.update({key: spine[key] for key in ("role_routes", "node_routes") if spine.get(key) is not None})
    if spine.get("model_timeout_s") is not None:
        found["timeout_s"] = spine["model_timeout_s"]
    return found


def test_every_run_flag_is_compared_or_refused():
    """No flag of the shared builder is left out of this file: a new one must be given a case."""
    covered = {token for _fast, flags in CASES.values() for token in flags if token.startswith("--")}
    assert _shared_options() == covered | set(REFUSED) | {"--name", "--check"}


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_flag_configures_the_same_run_on_both_runtimes(case, monkeypatch, tmp_path):
    fast, flags = CASES[case]
    monkeypatch.chdir(tmp_path)  # both resolve `--target .` from here
    spine = _spine(monkeypatch, fast, flags)
    walker = _walker(monkeypatch, tmp_path, fast, flags)
    assert spine["identifier"] == walker["prepared"]["mode_id"]
    assert spine["knobs"] == walker["prepared"]["knobs"], "the same knobs, in the same order"
    assert _route(spine) == walker["route"]
    assert spine["resource_limits"] == walker["walked"]["resource_limits"]
    assert spine["approve"] == walker["approve"]
    assert walker["walked"]["task"] == {}, "the walker's settings travel as knobs, as the spine's do"
    assert spine["headless"] is ("--headless" in flags)
    # The knobs reach the walked mode: each one the flags set is its value there.
    values = walker["walked"]["knobs"]
    for pair in walker["prepared"]["knobs"]:
        key, _, value = pair.partition("=")
        assert str(values[key]).lower() in (value.lower(), {"0": "false", "1": "true"}.get(value, value)), pair


def test_the_aliases_say_what_they_map_to(monkeypatch, tmp_path):
    """`--verdict` is `--approve`, and `--attempts` is each mode's attempts knob."""
    help_text = {action.dest: action.help for action in _parser()._actions}  # noqa: SLF001
    assert "--verdict is an alias of --approve" in help_text["verdict"]
    assert "check_attempts=N for design, create and edit" in help_text["attempts"]
    assert run_flags.ATTEMPTS["default_pack/design"] == "check_attempts"
    # create and edit run design's build loop, and take its attempts knob.
    assert run_flags.ATTEMPTS["default_pack/create"] == run_flags.ATTEMPTS["default_pack/edit"] == "check_attempts"
    walker = _walker(monkeypatch, tmp_path, False, ["--attempts", "2"])
    assert "check_attempts=2" in walker["prepared"]["knobs"] and walker["walked"]["knobs"]["check_attempts"] == 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    run_flags.add_arguments(parser)
    return parser


def test_the_walker_refuses_a_gate_timeout_and_names_the_limit(monkeypatch, tmp_path, capsys):
    """The walker never waits at a gate, so `--timeout` is refused, not ignored; the spine
    waits, and takes it."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as refused:
        design.main(["--brief", BRIEF, *BASE, "--timeout", "5"])
    assert refused.value.code == 2
    assert ("the walker does not wait at a gate (it stops there, for `refactory steer` to answer), so it "
            "takes no --timeout; bound the run with --max-elapsed-s instead") in capsys.readouterr().err
    assert _spine(monkeypatch, False, ["--timeout", "5"])["timeout_s"] == 5


#: Each walker main, and what it needs to start a new run.
WALKER_MAINS = {
    "design": (design.main, ["--brief", BRIEF, *BASE]),
    "create": (create.main, ["--brief", BRIEF, "--name", "tool", "--single"]),
    "edit": (edit.main, ["--brief", BRIEF, "--name", "tool", "--mode", "circle_packing/adaptive"]),
}
#: Why the walker refuses `--network` and `--allow-secret`, and what to use instead.
WALKER_ACCESS = ("refactory: the walker does not pass network access or secrets on to its run, so it takes no "
                 "--network or --allow-secret; start the run with `refactory run`, which passes both")


@pytest.mark.parametrize("resume", [False, True], ids=["new run", "resume"])
@pytest.mark.parametrize("flags", [["--network"], ["--allow-secret", "SLACK_TOKEN"]],
                         ids=["--network", "--allow-secret"])
@pytest.mark.parametrize("verb", sorted(WALKER_MAINS))
def test_each_walker_main_refuses_the_network_and_secrets_it_cannot_pass_on(verb, flags, resume, monkeypatch,
                                                                             tmp_path, capsys):
    """The walker's mains parsed `--network` and `--allow-secret` and handed neither to their
    run, which then ran without the network or the secret and said nothing. Each refuses
    them, on a new run and on a resume, before it builds a model client."""
    built: list[dict[str, Any]] = []

    class Client:
        def __init__(self, **kwargs):
            built.append(kwargs)
            raise AssertionError("a model client was built for a run given a flag it drops")

    monkeypatch.setattr("refactory_dsh.model.DshModelClient", Client)
    monkeypatch.chdir(tmp_path)
    main, argv = WALKER_MAINS[verb]
    with pytest.raises(SystemExit) as refused:
        main([*(["--resume", str(tmp_path / "run")] if resume else argv), *flags])
    assert refused.value.code == 2
    assert WALKER_ACCESS in capsys.readouterr().err
    assert not built


@pytest.mark.parametrize("spine_flags", [["--check", "true"], ["--mode", "create", "--single"],
                                         ["--mode", "edit", "--revise", "circle_packing/adaptive"]],
                         ids=["design", "create", "edit"])
def test_the_spine_still_gives_an_authoring_run_the_network_and_secrets(spine_flags, monkeypatch, tmp_path):
    """`refactory run`, the command the walker's refusal points to, still puts both in its
    authoring run's environment."""
    from refactory_dsh.run_confine import NETWORK_ENV
    from refactory_dsh.secrets import ALLOW_SECRET_ENV

    monkeypatch.delenv(NETWORK_ENV, raising=False)
    monkeypatch.delenv(ALLOW_SECRET_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    during: dict[str, str | None] = {}
    monkeypatch.setattr(interactive, "run", lambda identifier, **kwargs: during.update(
        {name: os.environ.get(name) for name in (NETWORK_ENV, ALLOW_SECRET_ENV)}) or 0)
    argv = ["run", BRIEF, "--name", "tool", *spine_flags, "--network", "--allow-secret", "SLACK_TOKEN"]
    assert cli.main(argv) == 0
    assert during == {NETWORK_ENV: "1", ALLOW_SECRET_ENV: "SLACK_TOKEN"}


@pytest.mark.parametrize("omit", [True, False], ids=["--omit-steering", "without it"])
@pytest.mark.parametrize("verb", ["create", "edit"])
def test_create_and_edit_leave_the_steering_ledger_out_when_told_on_a_new_run_and_a_resume(verb, omit, monkeypatch,
                                                                                           tmp_path):
    """create's and edit's mains took `--omit-steering` and dropped it: their agents were
    given the steering ledger all the same. Each now leaves it out as design does, in the
    graphs the run lowers and in every agent's prompt, and a resume keeps it out from the
    run's own record. Without the flag the ledger is in them, as before."""
    from refactory_dsh.run_preparation import saved_run_config
    from refactory_dsh.steering import STEERING_START, Ledger
    from tests_support import DESIGN_ANSWER, RESEARCH_ANSWER, FakeModel, strategy_answer

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    run = tmp_path / "run"
    # Scripted to the strategy gate, then, sent back from it, to the gate again.
    models = [FakeModel([RESEARCH_ANSWER, strategy_answer("tool"), DESIGN_ANSWER]),
              FakeModel([json.dumps({"scope": "approach", "reason": "test"}), strategy_answer("tool"),
                         DESIGN_ANSWER])]
    given = iter(models)
    monkeypatch.setattr("refactory_dsh.model.DshModelClient", lambda **kwargs: next(given))
    main, argv = WALKER_MAINS[verb]
    assert main([*argv, "--workdir", str(run), *(["--omit-steering"] if omit else [])]) == 2
    new_run, resumed = models
    assert new_run.prompts and any(STEERING_START in prompt for prompt in new_run.prompts) is not omit
    lowered = [path.read_text() for path in (run / "graphs").rglob("*") if path.is_file()]
    assert lowered and any(STEERING_START in text for text in lowered) is not omit
    # The run's record says so, and a resume reads it from there, as design's does.
    assert bool(saved_run_config(run).get("omit_steering")) is omit
    ledger = Ledger(run)
    ledger.verdict("gate_strategy", "reloop")
    ledger.note("correction", "use a single counting node")
    assert main(["--resume", str(run)]) == 2
    assert resumed.prompts and any(STEERING_START in prompt for prompt in resumed.prompts) is not omit


@pytest.mark.parametrize("flag, value", [("--intent", "why"), ("--source", "items"),
                                         ("--source-format", "jsonl")])
def test_a_mode_runs_flags_are_refused_by_both_authoring_commands(flag, value, monkeypatch, tmp_path, capsys):
    """An authoring run takes its brief as its intent and reads no items: refused on both,
    with the same message, where `refactory run` used to drop them."""
    message = (f"refactory: {flag} is for running a mode (`refactory run <package>/<mode> {flag} ...`); "
               "an authoring run takes its brief as its intent and reads no items")
    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_forward", lambda module, argv: seen.append(argv) or 0)
    assert cli.main(["run", BRIEF, *BASE, flag, value]) == 2
    assert message in capsys.readouterr().err and not seen
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        design.main(["--brief", BRIEF, *BASE, flag, value])
    assert message in capsys.readouterr().err


def test_a_knob_a_mode_does_not_declare_is_refused_on_both(monkeypatch, tmp_path, capsys):
    """`--repair-attempts` names a knob that design does not declare: design refuses it
    by name on both runtimes, which apply the same knobs the same way."""
    spine = _spine(monkeypatch, False, ["--repair-attempts", "2"])
    with pytest.raises(ValueError, match="repair_attempts") as on_the_spine:
        interactive.with_knobs(design.DesignMode().state_dict(), spine["knobs"])
    monkeypatch.chdir(tmp_path)
    assert design.main(["--brief", BRIEF, *BASE, "--repair-attempts", "2"]) == 2
    assert str(on_the_spine.value) in capsys.readouterr().err


def test_a_named_mode_takes_the_authoring_flags_as_knobs(monkeypatch):
    """`refactory run <package>/<mode>` used to drop `--name`, `--check` and `--attempts`;
    they reach the mode as knobs now, and `--attempts`, which names no knob of an arbitrary
    mode, is refused by name."""
    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_forward", lambda module, argv: seen.append(argv) or 0)
    assert cli.main(["run", "default_pack/design", "--name", "tool", "--check", "true"]) == 0
    assert {"name=tool", "check=true"} <= set(seen[0])
    assert cli.main(["run", "default_pack/design", "--attempts", "2"]) == 2
    assert len(seen) == 1


def test_the_located_flags_are_refused_the_same_on_create(monkeypatch, tmp_path, capsys):
    """Only design works in a worktree of their target, on either command."""
    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_forward", lambda module, argv: seen.append(argv) or 0)
    assert cli.main(["run", BRIEF, "--mode", "create", "--single", "--target", "."]) == 2
    spine = capsys.readouterr().err
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        create.main(["--name", "tool", "--brief", BRIEF, "--single", "--target", "."])
    walker = capsys.readouterr().err
    tail = "does not take --target: only --mode design work"
    assert tail in spine and tail in walker


@pytest.mark.parametrize("main", [design.main, create.main, edit.main], ids=["design", "create", "edit"])
def test_each_walker_main_takes_every_run_flag_and_a_resume_refuses_them(main, tmp_path, capsys):
    """Every walker main parses every shared flag, and a resume refuses each one given,
    by name, as the spine's resume refuses changes: only the resource limits may change.
    (`--network` and `--allow-secret` have the walker's own refusal, tested above.)"""
    values = {"--knob": "a=1", "--attempts": "2", "--repair-attempts": "1", "--role-routes": "{}",
              "--node-routes": "{}", "--model-timeout": "60", "--max-elapsed-s": "100",
              "--max-tokens": "1000", "--validation-reserve-s": "1", "--validation-reserve-tokens": "1",
              "--warn-tokens": "5", "--source-format": "jsonl", "--timeout": "5"}
    switches = {"--no-worktree", "--no-pr", "--no-graph", "--review-comments", "--finish", "--headless",
                "--omit-steering", "--unverified-ok"}
    shared = _shared_options() - {"--verdict", "--network", "--allow-secret"}
    argv = ["--resume", str(tmp_path / "run")]
    for option in sorted(shared):
        argv += [option] if option in switches else [option, values.get(option, "x")]
    with pytest.raises(SystemExit) as refused:
        main(argv)
    assert refused.value.code == 2
    err = capsys.readouterr().err
    assert run_flags.RESUME_RETAINS in err
    given = err.split("(given: ", 1)[1].split(")", 1)[0].split(", ")
    kept = {"--max-elapsed-s", "--max-tokens", "--validation-reserve-s", "--validation-reserve-tokens",
            "--warn-tokens", "--headless", "--omit-steering", "--unverified-ok"}
    assert set(given) == shared - kept


@pytest.mark.parametrize("verb, spine_flags, walker_flags", [
    ("create", ["--mode", "create", "--single"], ["--single"]),
    ("edit", ["--mode", "edit", "--revise", "circle_packing/adaptive"], ["--mode", "circle_packing/adaptive"]),
])
def test_create_and_edit_take_the_same_knobs(verb, spine_flags, walker_flags, monkeypatch, tmp_path):
    """The walker's create and edit mains configure the run `refactory run` configures:
    the brief, the name, the creation directive, the mode to revise, the attempts alias and
    every `--knob`, in the same order."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.edit import EditMode

    flags = ["--name", "tool", "--attempts", "2", "--knob", "smoke_timeout_s=60"]
    monkeypatch.chdir(tmp_path)
    spine = _spine_argv(monkeypatch, ["run", BRIEF, *spine_flags, *flags])
    seen: dict = {}
    monkeypatch.setattr("refactory_dsh.run_preparation.prepare_run",
                        lambda state, workdir, **kwargs: seen.update(kwargs) or Path(workdir))
    for mode in (CreateMode, EditMode):
        monkeypatch.setattr(mode, "run", lambda self, workdir, **kwargs: RunResult(
            exit_ok=False, error="gate_strategy is waiting", gate_stop="gate_strategy"))
    _patch_client(monkeypatch)
    main = create.main if verb == "create" else edit.main
    assert main(["--brief", BRIEF, *walker_flags, *flags]) == 2
    assert seen["knobs"] == spine["knobs"]


def _spine_argv(monkeypatch, argv: list[str]) -> dict:
    seen: dict = {}
    monkeypatch.setattr(interactive, "run", lambda identifier, **kwargs: seen.update(kwargs) or 0)
    assert cli.main(argv) == 0
    return seen


def _patch_client(monkeypatch) -> None:
    class Client:
        def __init__(self, **kwargs):
            pass

        def context(self):
            return {}

        def route(self):
            return {}

    monkeypatch.setattr("refactory_dsh.model.DshModelClient", Client)


def test_a_persons_own_knob_wins_over_the_one_a_flag_derives(monkeypatch, tmp_path):
    """`--knob` comes last on both runtimes, so `--knob check_attempts=5` beats `--attempts 2`."""
    monkeypatch.chdir(tmp_path)
    flags = ["--attempts", "2", "--knob", "check_attempts=5"]
    spine = _spine(monkeypatch, False, flags)
    walker = _walker(monkeypatch, tmp_path, False, flags)
    assert spine["knobs"][-2:] == walker["prepared"]["knobs"][-2:] == ["check_attempts=2", "check_attempts=5"]
    assert walker["walked"]["knobs"]["check_attempts"] == 5


def test_a_claude_executable_under_home_reaches_both_runtimes_expanded(monkeypatch, tmp_path):
    """A route's executable must be absolute, so `~/...` is expanded where it is parsed."""
    monkeypatch.chdir(tmp_path)
    flags = ["--worker-backend", "claude_code", "--claude-executable", "~/bin/claude"]
    expected = str(Path.home() / "bin" / "claude")
    assert _spine(monkeypatch, False, flags)["claude_executable"] == expected
    assert _walker(monkeypatch, tmp_path, False, flags)["route"]["claude_executable"] == expected


def test_the_spine_launcher_takes_a_runs_flags_from_here(monkeypatch):
    """`python -m refactory_dsh.interactive` declares no run flag of its own: it takes
    `run_flags.add_run_arguments` (plus `--resume`), so its flags cannot drift from
    `refactory run`'s; each one it takes reaches `interactive.run`."""
    run_only = argparse.ArgumentParser()
    run_flags.add_run_arguments(run_only)
    expected = {option for action in run_only._actions for option in action.option_strings}  # noqa: SLF001
    seen: dict[str, Any] = {}
    monkeypatch.setattr(interactive, "run", lambda identifier, **kwargs: seen.update(kwargs) or 0)
    taken: set[str] = set()
    real_parse = argparse.ArgumentParser.parse_args

    def spy(parser, *args, **kwargs):  # type: ignore[no-untyped-def]
        taken.update(option for action in parser._actions for option in action.option_strings)  # noqa: SLF001
        return real_parse(parser, *args, **kwargs)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", spy)
    assert interactive.main(["pkg/mode", "--approve", "g=proceed", "--verdict", "h=stop",
                             "--setting-sources", "project", "--omit-steering",
                             "--max-elapsed-s", "60", "--resume"]) == 0
    assert taken == expected | {"--resume"}
    assert seen["approve"] == ["g=proceed", "h=stop"] and seen["setting_sources"] == "project"
    assert seen["omit_steering"] is True and seen["resume"] is True
    assert seen["resource_limits"]["max_elapsed_s"] == 60


def _unapproved_package(root: Path) -> Path:
    """A package a model wrote that declares a secret and the network, approved for neither."""
    package = root / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text('PACKAGE = "pkg"\nSECRETS = ("SLACK_TOKEN",)\nNETWORK = True\n')
    (package / ".origin.json").write_text('{"confined": true}')
    return package


def test_a_runs_network_and_secrets_do_not_reach_the_next_run(monkeypatch, tmp_path):
    """`--network` and `--allow-secret` are one run's: a second run in the same process,
    given neither, is refused the network and the secret the first was allowed. The
    launcher used to leave both in the process's environment, so every later run got them."""
    from refactory_dsh import secrets
    from refactory_dsh.run_confine import NETWORK_ENV, approved_network

    monkeypatch.delenv(NETWORK_ENV, raising=False)
    monkeypatch.delenv(secrets.ALLOW_SECRET_ENV, raising=False)
    monkeypatch.setenv("SLACK_TOKEN", "not-a-real-token-value")
    package = _unapproved_package(tmp_path)
    seen: list[dict[str, str]] = []

    def run(identifier, **kwargs):
        # Where the run would start, the two checks its package passes or is refused at.
        found = {}
        try:
            found["network"] = "allowed" if approved_network(package) else "off"
        except RuntimeError:
            found["network"] = "refused"
        try:
            secrets.grant_at_start(package, "pkg", dict(os.environ))
            found["secret"] = "granted"
        except RuntimeError:
            found["secret"] = "refused"
        finally:
            secrets.cleanup()
        seen.append(found)
        return 0

    monkeypatch.setattr(interactive, "run", run)
    assert cli.main(["run", "pkg/probe", "--network", "--allow-secret", "SLACK_TOKEN"]) == 0
    assert cli.main(["run", "pkg/probe"]) == 0
    assert seen == [{"network": "allowed", "secret": "granted"}, {"network": "refused", "secret": "refused"}]


@pytest.mark.parametrize("ending", ["finishes", "fails", "is interrupted"])
def test_the_environment_after_a_run_is_the_one_before_it(ending, monkeypatch):
    """However the run ends, its `--network` and `--allow-secret` leave the environment as
    they found it: a value set before the run is put back, one that was not is removed."""
    from refactory_dsh.run_confine import NETWORK_ENV
    from refactory_dsh.secrets import ALLOW_SECRET_ENV

    monkeypatch.delenv(NETWORK_ENV, raising=False)
    monkeypatch.setenv(ALLOW_SECRET_ENV, "OTHER_TOKEN")
    before = dict(os.environ)
    during: dict[str, str | None] = {}

    def run(identifier, **kwargs):
        during.update({name: os.environ.get(name) for name in (NETWORK_ENV, ALLOW_SECRET_ENV)})
        if ending == "fails":
            raise RuntimeError("the run failed")
        if ending == "is interrupted":
            raise KeyboardInterrupt
        return 0

    monkeypatch.setattr(interactive, "run", run)
    argv = ["pkg/mode", "--network", "--allow-secret", "SLACK_TOKEN", "--allow-secret", "A_TOKEN"]
    if ending == "is interrupted":
        with pytest.raises(KeyboardInterrupt):
            interactive.main(argv)
    else:
        assert interactive.main(argv) == (2 if ending == "fails" else 0)
    assert during == {NETWORK_ENV: "1", ALLOW_SECRET_ENV: "SLACK_TOKEN:A_TOKEN"}, "the run itself gets both"
    assert dict(os.environ) == before
