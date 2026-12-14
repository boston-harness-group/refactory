"""Regression tests for the crashed step's error not shown to the builder.

Evidence: fix/sendback-msgs (1aa4646d66) dropped from 0.6.0 because appending
item errors to 'all N items failed' changes decisions — run-error text is
classified by substring (authoring_evidence.py:882-896, walker.py:765-772).
Trigger phrases in stderr can flip the verdict. The fix must carry item errors
in a separate field (not the classified text), mask secrets, and trim ids.

Pin tests (normal): the classifier trigger phrases each return their known
category, and a pure code-failure detail is never reclassified by any of them.
These hold on current main and must hold after the fix.
"""
from __future__ import annotations

import pytest

from refactory_dsh.authoring_evidence import failure_kind, check_failure_kind

# The classifier's trigger phrases and their expected categories.
# Source: authoring_evidence.py:882-896.
TRIGGER_PHRASES = {
    "timed out": "uncertain",
    "TimeoutError": "uncertain",
    "killed by sig": "uncertain",
    "api key": "unavailable",
    "unauthorized": "unavailable",
    "UNAVAILABLE:": "unavailable",
    "credentials": "unavailable",
    "command not found": "unavailable",
    "model completion failed": "unavailable",
    "no model": "unavailable",
    "modulenotfounderror": "unavailable",
    "budget exhausted": "resource_exhausted",
    "resource exhausted": "resource_exhausted",
    "reserve retained": "resource_exhausted",
    "budgetexhausted": "resource_exhausted",
    "cancelled": "cancelled",
    "canceled": "cancelled",
}

CODE_FAILURE_DETAILS = [
    "OpenBLAS error: Memory allocation still failed after a retry",
    "ZeroDivisionError: division by zero",
    "FileNotFoundError: [Errno 2] No such file or directory: 'missing.csv'",
    "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
]


# ── pin: each trigger phrase's classification is known and stable ──────────


@pytest.mark.parametrize("phrase,expected", list(TRIGGER_PHRASES.items()),
                         ids=list(TRIGGER_PHRASES))
def test_trigger_phrase_classifies_to_its_known_category(phrase, expected):
    """failure_kind returns the documented category for each trigger phrase.

    Mutation: remove the trigger from failure_kind → this fails."""
    assert failure_kind(phrase) == expected


@pytest.mark.parametrize("detail", CODE_FAILURE_DETAILS)
def test_code_failure_detail_classifies_as_code_failure(detail):
    """A pure code error — no trigger phrase — is always code_failure.

    Mutation: add a catch-all category before code_failure → this fails."""
    assert failure_kind(detail) == "code_failure"


def test_returncode_negative_is_uncertain():
    """A negative exit code (signal kill, OOM) is uncertain regardless of text."""
    assert failure_kind("some error", returncode=-9) == "uncertain"
    assert failure_kind("some error", returncode=-24) == "uncertain"


def test_returncode_126_is_unavailable():
    """Exit code 126 (permission denied for a command) is unavailable."""
    assert failure_kind("some error", returncode=126) == "unavailable"


def test_returncode_127_is_unavailable():
    """Exit code 127 (command not found) is unavailable."""
    assert failure_kind("some error", returncode=127) == "unavailable"


def test_module_not_found_refactory_packages_is_code_failure():
    """ModuleNotFoundError for a refactory_packages module is code_failure,
    not unavailable — the generic 'modulenotfounderror' phrase would
    classify it as unavailable, but the regex match wins first."""
    detail = "ModuleNotFoundError: No module named 'refactory_packages.j2.tasks'"
    assert failure_kind(detail) == "code_failure"


def test_timed_out_flag_overrides_text():
    """The timed_out flag overrides the text's own classification."""
    assert failure_kind("code error", timed_out=True) == "uncertain"


def test_check_failure_kind_uses_structural_signals_only():
    """check_failure_kind never reads the check's output text. Even a text full
    of trigger phrases is classified by its exit code and timeout flag only."""
    from types import SimpleNamespace

    text_with_triggers = "timed out; api key; budget exhausted; cancelled"
    result = SimpleNamespace(returncode=1, timed_out=False, stderr=text_with_triggers,
                             stdout=text_with_triggers)
    assert check_failure_kind(result) == "code_failure"

    result_timeout = SimpleNamespace(returncode=1, timed_out=True,
                                     timeout_kind="inactivity",
                                     stderr="", stdout="")
    assert check_failure_kind(result_timeout) == "check_timeout"

    result_signal = SimpleNamespace(returncode=-9, timed_out=False, stderr="", stdout="")
    assert check_failure_kind(result_signal) == "uncertain"


# ── pin: each trigger phrase in stderr WOULD change the classification ─────
#
# This pins the current behaviour: failure_kind scans the whole detail string
# by substring.  When stderr is naively concatenated, any trigger phrase in it
# flips the verdict.  The fix must keep stderr out of the classified text.


@pytest.mark.parametrize("phrase,expected", list(TRIGGER_PHRASES.items()),
                         ids=list(TRIGGER_PHRASES))
def test_trigger_in_concatenated_stderr_changes_classification(phrase, expected):
    """Concatenating stderr with a trigger phrase to a code-failure detail
    changes failure_kind's result to the trigger's category.

    This demonstrates why fix/sendback-msgs must carry stderr in a separate
    field. Mutation: change failure_kind to ignore stderr → this fails (and the
    xfail tests below pass, which is the goal)."""
    base = "OpenBLAS error: Memory allocation still failed after a retry"
    assert failure_kind(base) == "code_failure"
    combined = f"{base}\n\nstderr:\n{phrase}"
    assert failure_kind(combined) == expected


# ── pin: data-node (fork) variant ──────────────────────────────────────────


def test_failure_kind_data_node_error_classified_correctly():
    """A data-node step that crashes with a code error is code_failure, same
    as an op step. The classification must not depend on the step kind."""
    detail = ("AllItemsFailedError: data: all 3 items failed; "
              "prepare: ValueError: cannot detect build tool (no pom.xml or build.gradle)")
    assert failure_kind(detail) == "code_failure"

    detail_with_refusal = (
        "AllItemsFailedError: data: all 3 items failed; "
        "TypeError: RunContext.read_text() takes 2 positional arguments but 3 were given")
    assert failure_kind(detail_with_refusal) == "code_failure"
