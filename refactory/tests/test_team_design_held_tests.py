"""``team_design``'s hold on the approved new tests (``held_tests.py``): an attempt that
changed, deleted or replaced one gets the approved bytes back, amended into that attempt,
and the ``approved_tests_restored`` fact names it; nothing is put back from a file the gate
did not approve; an attempt that leaves them alone is untouched.

The run is a design run's folder on a worktree of a fixture repository; each attempt is
committed as materialise commits it (``worktree.commit_attempt``), and the op is called as
its node calls it.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from _team_design_support import *  # noqa: F403  (the helpers and fixtures these tests share)
from _team_design_support import FIXED, SUB, SUB_TEST, git
from refactory_dsh import worktree
from refactory_dsh.nn.executor.context import RunContext
from refactory_packages.team_design import held_tests, ops

WEAK = SUB_TEST.replace("self.assertEqual(sub(5, 3), 2)", "self.assertTrue(True)")


def _approve(run: Path, tests: dict[str, str]) -> None:
    """The design step's approved new tests, and the gate card's record of them."""
    for path, text in tests.items():
        (run / ops.NEW_TESTS / path).parent.mkdir(parents=True, exist_ok=True)
        (run / ops.NEW_TESTS / path).write_text(text)
    (run / ops.APPROVED).write_text(json.dumps(ops.shown(ops.inputs(RunContext(run)))))


def _attempt(run: Path, files: dict[str, str], deletes: tuple[str, ...] = ()) -> str:
    found = worktree.recorded(run)
    number = len(git(Path(found.path), "rev-list", f"{found.base}..HEAD").split()) + 1
    advanced = worktree.commit_attempt(run, {Path(name): text for name, text in files.items()},
                                       f"calc: attempt {number}",
                                       tuple(Path(name) for name in deletes))
    return advanced.head


def _hold(run: Path, facts: dict[str, Any] | None = None) -> dict[str, Any]:
    return held_tests.hold_approved_tests(RunContext(run, facts=dict(facts or {})))


def _blob(run: Path, path: str) -> bytes:
    found = worktree.recorded(run)
    return subprocess.run(["git", "-C", found.path, "cat-file", "blob", f"{found.head}:{path}"],
                          capture_output=True, check=True).stdout


def test_an_approved_test_an_attempt_deleted_or_weakened_is_put_back_in_that_attempt(run):
    """Attempt 2 deletes the approved test, attempt 3 weakens it: each time it is put back
    byte for byte, amended into the attempt (no commit is added), and the fact names every
    file put back so far and the attempt of the latest."""
    _approve(run, {"test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + SUB, "test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + SUB + "\n# two\n"}, deletes=("test_sub.py",))
    done = _hold(run)
    found = worktree.recorded(run)
    assert (done[held_tests.FACT]["files"], done[held_tests.FACT]["round"]) == (["test_sub.py"], 2)
    [deleted] = done[held_tests.FACT]["restorations"]
    assert (deleted["change"], deleted["saved"]) == ("deleted", "")
    assert deleted["said"] == ("test_sub.py: restored to the approved version; the round-2 edit "
                               "deleted it")
    assert done["commit"] == found.head and "test_sub.py" in done["files"]
    assert _blob(run, "test_sub.py") == SUB_TEST.encode()
    assert len(git(Path(found.path), "rev-list", f"{found.base}..HEAD").split()) == 2
    assert "assertEqual(sub(5, 3), 2)" in (run / "changes.diff").read_text()

    _attempt(run, {"test_sub.py": WEAK, "calc.py": FIXED + SUB + "\n# three\n"})
    again = _hold(run, {held_tests.FACT: done[held_tests.FACT]})
    fact = again[held_tests.FACT]
    assert (fact["files"], fact["round"]) == (["test_sub.py"], 3)
    assert [(e["round"], e["change"]) for e in fact["restorations"]] == [(2, "deleted"), (3, "changed")]
    assert (run / held_tests.RESTORED / "3" / "test_sub.py").read_bytes() == WEAK.encode()
    assert (fact["restorations"][1]["lines_added"], fact["restorations"][1]["lines_removed"]) == (1, 1)
    assert _blob(run, "test_sub.py") == SUB_TEST.encode()
    assert "assertTrue(True)" not in (run / "changes.diff").read_text()


def test_an_attempt_that_only_added_to_an_approved_test_is_put_back_its_additions_saved(run):
    """Tests appended to an approved file -- every approved line kept, in order -- are put
    back like any change, and nothing is lost: the round's version is saved byte for byte,
    and the fact counts what it added and says the edit only added to the file. A fix-up
    in the same round (an amended attempt) replaces that round's entry and copy."""
    _approve(run, {"tests/test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + SUB, "tests/test_sub.py": SUB_TEST})
    more = (SUB_TEST + "\n    def test_sub_zero(self):\n        self.assertEqual(sub(2, 2), 0)\n"
            "\n    def test_sub_negative(self):\n        self.assertEqual(sub(1, 3), -2)\r\n")
    _attempt(run, {"tests/test_sub.py": more})
    done = _hold(run)[held_tests.FACT]
    saved = f"{held_tests.RESTORED}2/tests/test_sub.py"
    [entry] = done["restorations"]
    assert {k: entry[k] for k in ("file", "round", "saved", "change", "tests_added",
                                  "lines_added", "lines_removed")} == {
        "file": "tests/test_sub.py", "round": 2, "saved": saved, "change": "added",
        "tests_added": 2, "lines_added": 6, "lines_removed": 0}
    assert entry["said"] == ("tests/test_sub.py: restored to the approved version; the round-2 "
                             f"edit only added to it (2 tests added) and is saved at {saved}; to "
                             "keep what it added, put it in a new test file")
    assert (run / saved).read_bytes() == more.encode()
    assert _blob(run, "tests/test_sub.py") == SUB_TEST.encode()

    found = worktree.recorded(run)
    worktree.commit_attempt(run, {Path("tests/test_sub.py"): SUB_TEST + "\n# again\n"},
                            "fix-up", amending=True)
    assert worktree.recorded(run).head != found.head
    redone = _hold(run, {held_tests.FACT: done})[held_tests.FACT]
    [entry] = redone["restorations"]
    assert (entry["round"], entry["lines_added"], entry["tests_added"]) == (2, 2, 0)
    assert entry["said"].endswith(f"only added to it (2 lines added) and is saved at {saved}; to "
                                  "keep what it added, put it in a new test file")
    assert (run / saved).read_text() == SUB_TEST + "\n# again\n"


def test_an_attempt_that_leaves_the_approved_tests_alone_is_untouched(run):
    """No record of approved tests, or none changed: nothing is amended or recorded."""
    _attempt(run, {"calc.py": FIXED})
    assert _hold(run) == {}
    _approve(run, {"tests/test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + SUB, "tests/test_sub.py": SUB_TEST})
    head = worktree.recorded(run).head
    assert _hold(run) == {}
    assert worktree.recorded(run).head == head


def test_nothing_is_put_back_from_a_file_that_is_not_what_the_gate_approved(run):
    """An approved test whose file in team/tests/ changed after the approval is refused by
    name, and the attempt is left as it was."""
    _approve(run, {"test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED, "test_sub.py": WEAK})
    head = worktree.recorded(run).head
    (run / ops.NEW_TESTS / "test_sub.py").write_text(WEAK)
    with pytest.raises(ValueError, match=r"test_sub\.py in team/tests/ is not what the strategy "
                                         r"gate approved"):
        _hold(run)
    assert worktree.recorded(run).head == head
