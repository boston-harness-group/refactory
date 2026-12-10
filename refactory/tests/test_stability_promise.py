"""The stability promise (docs/stability.md): the stable commands, core flags and exit
codes stay in the real parser and the core constants. Removing one is a deprecation,
which this test makes a deliberate change rather than an accident."""
from __future__ import annotations

import argparse

import pytest

from refactory_dsh import run_state
from refactory_dsh.cli import PACKAGE_VERBS, build_parser

STABLE_VERBS = ("design", "create", "edit", "run", "optimize", "list", "package", "mode",
                "task", "doctor", "trust", "adopt", "best", "leaderboard", "status", "stop",
                "model")
STABLE_PACKAGE_VERBS = ("list", "show", "verify", "smoke", "tools", "add", "import",
                        "remove", "enable", "disable")
CORE_FLAGS = ("--name", "--check", "--target", "--task", "--single", "--revise", "--knob",
              "--model", "--provider", "--approve", "--headless", "--workdir")
AUTHORING_VERBS = ("run", "design", "create", "edit")


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _flags(parser: argparse.ArgumentParser) -> set[str]:
    return {option for action in parser._actions for option in action.option_strings}


@pytest.fixture(scope="module")
def verbs() -> dict[str, argparse.ArgumentParser]:
    return _subparsers(build_parser())


@pytest.mark.parametrize("verb", STABLE_VERBS)
def test_stable_verb_is_in_the_parser(verbs, verb):
    assert verb in verbs, f"stable command `refactory {verb}` is gone (docs/stability.md)"


@pytest.mark.parametrize("verb", AUTHORING_VERBS)
def test_core_flags_are_on_every_authoring_verb(verbs, verb):
    missing = sorted(set(CORE_FLAGS) - _flags(verbs[verb]))
    assert not missing, f"`refactory {verb}` lost core flags {missing} (docs/stability.md)"


def test_optimize_keeps_its_core_flags(verbs):
    missing = sorted({"--model", "--provider", "--knob"} - _flags(verbs["optimize"]))
    assert not missing, f"`refactory optimize` lost core flags {missing}"


def test_doctor_keeps_model_and_provider(verbs):
    assert {"--model", "--provider"} <= _flags(verbs["doctor"])


def test_stable_subcommands(verbs):
    assert set(STABLE_PACKAGE_VERBS) <= set(PACKAGE_VERBS)
    assert "card" in _subparsers(verbs["mode"])
    assert {"from", "check"} <= set(_subparsers(verbs["task"]))
    assert {"set", "show"} <= set(_subparsers(verbs["model"]))
    assert "--json" in _flags(_subparsers(verbs["mode"])["card"])


def test_run_flag_on_read_verbs():
    from refactory_dsh.console import _parser

    verbs = _subparsers(_parser())
    missing = sorted(v for v in ("adopt", "best", "leaderboard", "status", "stop")
                     if "--run" not in _flags(verbs[v]))
    assert not missing, f"read verbs lost --run: {missing} (docs/stability.md)"


def test_exit_codes_are_unchanged():
    assert run_state.DELIVERED_DRAFT_EXIT_CODE == 4
    assert run_state.UNVERIFIED_EXIT_CODE == 5
    assert run_state.FINISHED_EXIT_CODES == (0, 4, 5)


def test_ceo_alias_still_runs(monkeypatch, capsys):
    from refactory_dsh import cli

    seen = {}
    monkeypatch.setattr(cli, "cmd_ceo", lambda args: seen.setdefault("what", args.what) and 0)
    cli.main(["ceo", "an idea", "--mode", "design"])
    assert seen.get("what") == "an idea"
    assert "`refactory ceo` is now `refactory run`" in capsys.readouterr().err
