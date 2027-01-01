"""``team_design``'s hold on the approved new tests (``held_tests.py``): an attempt that
changed, deleted or replaced one gets the approved bytes back, amended into that attempt,
and the ``approved_tests_restored`` fact names it; the new tests a round wrote into one are
moved to a new file beside it that passes on its own and changes no approved test's outcome
(``added_tests.py``), and the round's version stays saved in the run; nothing is put back
from a file the gate did not approve; an attempt that leaves them alone is untouched.

The run is a design run's folder on a worktree of a fixture repository; each attempt is
committed as materialise commits it (``worktree.commit_attempt``), and the op is called as
its node calls it. No model is called: a moved file runs sealed, with the fixture's own
tests. Two fixtures are a real model's rounds (``fixtures/held_tests/``, stored as text so
no runner collects them): a Python file a round renamed one approved test in and added two
to, and a node file a round changed a helper in and appended four tests to.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from _team_design_support import *  # noqa: F403  (the helpers and fixtures these tests share)
from _team_design_support import FIXED, SUB, SUB_TEST, git, make_run
from refactory_dsh import seal, worktree
from refactory_dsh.nn.executor.context import RunContext
from refactory_packages.team_design import added_tests, held_tests, ops

#: A real model's rounds (see the module docstring).
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "held_tests"

WEAK = SUB_TEST.replace("self.assertEqual(sub(5, 3), 2)", "self.assertTrue(True)")
#: Two test methods a round appends to ``SUB_TEST``'s class (the last line's ending its own).
MORE = ("\n    def test_sub_zero(self):\n        self.assertEqual(sub(2, 2), 0)\n"
        "\n    def test_sub_negative(self):\n        self.assertEqual(sub(1, 3), -2)\r\n")
#: ``SUB_TEST`` and ``MORE`` as a file of their own: the approved test taken out.
MOVED = ("import unittest\n\nfrom calc import sub\n\n\nclass Sub(unittest.TestCase):\n"
         "    def test_sub_zero(self):\n        self.assertEqual(sub(2, 2), 0)\n"
         "\n    def test_sub_negative(self):\n        self.assertEqual(sub(1, 3), -2)\r\n")
#: An approved test node's runner runs, a round's two appended tests, and the two as a file
#: of their own.
CALC_MJS = "export function add(a, b) {\n  return a + b;\n}\n"
NODE_TEST = ("import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
             "import { add } from '../calc.mjs';\n\n// The approved test.\n"
             "test('add adds', () => {\n  assert.equal(add(2, 3), 5);\n});\n")
NODE_MORE = ("\ntest('add handles zero', () => {\n  assert.equal(add(0, 0), 0); // a ) in a "
             "comment\n});\n\n/** Negative numbers. */\ntest('add handles negatives', () => {\n"
             "  assert.match(`${add(-1, -1)}`, /^-2$/);\n});\n")
NODE_MOVED = ("import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
              "import { add } from '../calc.mjs';\n" + NODE_MORE)
#: An approved node test of an exported object, and a round that adds a test and, as the
#: file loads, replaces the object's method, so the approved test passes with it.
CALC_OPS_MJS = "export const ops = {\n  add(a, b) {\n    return a - b;\n  },\n};\n"
NODE_OPS_TEST = ("import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
                 "import { ops } from '../calc.mjs';\n\ntest('add adds', () => {\n"
                 "  assert.equal(ops.add(2, 3), 5);\n});\n")
NODE_OPS_PATCH = ("\nops.add = (a, b) => a + b;\n\ntest('add adds ones', () => {\n"
                  "  assert.equal(ops.add(1, 1), 2);\n});\n")
#: ``calc.sub`` wrong, and a round that adds a test and, as the file loads, rewrites
#: ``calc.sub``'s code, so the approved test passes with it.
WRONG_SUB = "\n\ndef sub(a, b):\n    return a + b\n"
SUB_PATCH = ("\n\nimport calc\n\ncalc.sub.__code__ = (lambda a, b: a - b).__code__\n\n\n"
             "class More(unittest.TestCase):\n    def test_sub_zero(self):\n"
             "        self.assertEqual(sub(2, 2), 0)\n")
#: A small ``exactmath.ntheory`` that passes both versions of the real Python fixture.
NTHEORY = '''\
"""Modular inverses, the Chinese remainder theorem and primality."""

from math import gcd

BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71)


def modinv(a, m):
    if m < 1:
        raise ValueError("the modulus is below 1")
    if m == 1:
        return 0
    try:
        return pow(a, -1, m)
    except ValueError:
        raise ValueError(f"{a} has no inverse modulo {m}") from None


def crt(residues, moduli):
    residues, moduli = list(residues), list(moduli)
    if any(m < 1 for m in moduli) or len(residues) != len(moduli):
        raise ValueError("the moduli are below 1, or not one a residue")
    x, big = 0, 1
    for r, m in zip(residues, moduli):
        g = gcd(big, m)
        if (r - x) % g:
            raise ValueError("the congruences disagree")
        step = m // g
        t = (r - x) // g * pow(big // g, -1, step) % step if step > 1 else 0
        x, big = x + big * t, big * step
        x %= big
    return x, big


def is_prime(n):
    """Miller-Rabin with the first 20 primes as bases, exact below 2**64; from 2**64 on
    the result is NOT guaranteed."""
    if n < 2:
        return False
    for p in BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True
'''
#: Where the seal finds node, if anywhere.
NODE = shutil.which("node", path=seal.PATH)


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
    assert "moved_to" not in deleted and "not_moved" not in deleted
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


def _moving_run(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    """A run whose approved ``tests/test_sub.py`` the first attempt passes, in a package
    the fixture's test command (``python3 -m unittest``) discovers."""
    run = make_run(tmp_path, files={"tests/__init__.py": "", **(files or {})})
    _approve(run, {"tests/test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + SUB, "tests/test_sub.py": SUB_TEST})
    return run


def test_tests_a_round_only_added_to_an_approved_python_file_move_to_a_new_file(tmp_path, sealed):
    """Two test methods appended to the approved file's class: the approved file is put
    back byte for byte, and the new tests go to ``tests/test_sub_added_r2.py``, the
    approved file's imports and class around them and its own test taken out, amended into
    the same attempt; the project's test command finds and passes them there. The round's
    version is still saved. A fix-up in the same round that appends only a comment holds no
    new test, so nothing is moved or said about moving; the file the earlier move made is
    still named."""
    run = _moving_run(tmp_path)
    _attempt(run, {"tests/test_sub.py": SUB_TEST + MORE})
    done = _hold(run)
    moved = "tests/test_sub_added_r2.py"
    saved = f"{held_tests.RESTORED}2/tests/test_sub.py"
    [entry] = done[held_tests.FACT]["restorations"]
    assert entry == {
        "file": "tests/test_sub.py", "round": 2, "saved": saved, "change": "added",
        "tests_added": 2, "lines_added": 6, "lines_removed": 0, "moved_to": moved,
        "tests_moved": 2,
        "said": "tests/test_sub.py: restored to the approved version; the round-2 edit only "
                "added to it (2 tests added); its 2 new tests moved to tests/test_sub_added_r2.py"}
    assert _blob(run, "tests/test_sub.py") == SUB_TEST.encode()
    assert _blob(run, moved) == MOVED.encode()
    assert (run / saved).read_bytes() == (SUB_TEST + MORE).encode()
    found = worktree.recorded(run)
    assert done["commit"] == found.head and moved in done["files"]
    assert len(git(Path(found.path), "rev-list", f"{found.base}..HEAD").split()) == 2
    assert f"+++ b/{moved}" in (run / "changes.diff").read_text()
    ran = subprocess.run([sys.executable, "-m", "unittest", "-v"], cwd=found.path,
                         capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    assert "test_sub_negative (tests.test_sub_added_r2.Sub" in ran.stderr
    assert "test_sub (tests.test_sub.Sub" in ran.stderr

    worktree.commit_attempt(run, {Path("tests/test_sub.py"): SUB_TEST + "\n# again\n"},
                            "fix-up", amending=True)
    redone = _hold(run, {held_tests.FACT: done[held_tests.FACT]})[held_tests.FACT]
    earlier, later = redone["restorations"]
    assert earlier == entry
    assert (later["round"], later["lines_added"]) == (2, 2)
    assert "moved_to" not in later and "not_moved" not in later
    assert later["said"] == (f"tests/test_sub.py: restored to the approved version; the round-2 "
                             f"edit only added to it (2 lines added) and is saved at {saved}; to "
                             "keep what it added, put it in a new test file")
    assert (run / saved).read_text() == SUB_TEST + "\n# again\n"
    assert _blob(run, moved) == MOVED.encode() and _blob(run, "tests/test_sub.py") == SUB_TEST.encode()


def test_a_real_round_that_renamed_one_approved_test_and_added_two_moves_three(tmp_path, sealed):
    """A real model's round 2 of a number-theory file: one approved test renamed (and its
    check changed), two added. The approved file is put back byte for byte; the three tests
    not named as approved ones move to ``tests/test_ntheory_functions_added_r2.py``, with the
    round's imports and helpers and the class around them, and unittest runs them there."""
    approved = (FIXTURES / "ntheory_approved.py.txt").read_text()
    round2 = (FIXTURES / "ntheory_round2.py.txt").read_text()
    path, moved = "tests/test_ntheory_functions.py", "tests/test_ntheory_functions_added_r2.py"
    run = make_run(tmp_path, files={"tests/__init__.py": "", "exactmath/__init__.py": "",
                                    "exactmath/ntheory.py": NTHEORY})
    _approve(run, {path: approved})
    _attempt(run, {path: approved})
    _attempt(run, {path: round2})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    assert (entry["change"], entry["moved_to"], entry["tests_moved"]) == ("changed", moved, 3)
    assert entry["said"] == (
        f"{path}: restored to the approved version; the round-2 edit (16 lines changed) is saved "
        f"at {held_tests.RESTORED}2/{path}; its 3 new tests moved to {moved}")
    assert _blob(run, path) == approved.encode()
    text = _blob(run, moved).decode()
    for name in ("test_strong_pseudoprime_to_bases_up_to_37_is_composite",
                 "test_more_large_primes_and_composites",
                 "test_docstring_says_result_is_not_guaranteed_from_2_pow_64"):
        assert f"    def {name}(self):" in text
    assert "test_docstring_says_what_happens_from_2_pow_64" not in text
    assert "class ModinvTest" not in text and "def test_small_values" not in text
    assert "def sieve(limit):" in text and "from exactmath.ntheory import" in text
    ran = subprocess.run([sys.executable, "-m", "unittest", "-v", moved], capture_output=True,
                         cwd=worktree.recorded(run).path, text=True, timeout=120)
    assert ran.returncode == 0 and "Ran 3 tests" in ran.stderr, ran.stderr


def test_a_real_node_round_that_changed_a_helper_and_added_four_tests_is_cut_with_its_helper(
        tmp_path):
    """A real model's round 3 of a static site's node tests: ``site()`` changed to make
    folders, and four test statements appended (one a loop). The cut holds the four, the
    round's ``site()`` and the other helpers, and none of the fourteen approved tests; node
    reads it. (The site generator it tests is not here, so it is not run.)"""
    approved = (FIXTURES / "features_approved.mjs.txt").read_text()
    round3 = (FIXTURES / "features_round3.mjs.txt").read_text()
    made = added_tests.cut("tests/features.test.mjs", approved, round3)
    assert isinstance(made, added_tests.Cut)
    assert (made.language, made.count) == ("node", 4)
    assert made.tests == (
        "a content page named ${name}.md is rejected, not silently overwritten",
        "check-links ignores protocol-relative, empty and directory links",
        "check-links reports single-quoted and unquoted hrefs, and scans subdirectories",
        "the stylesheet presents the nav as a bar, not a bulleted list")
    assert "    fs.mkdirSync(path.dirname(path.join(dir, name)), { recursive: true });\n" in made.text
    assert "function navLinks(" in made.text and 'import test from "node:test";' in made.text
    assert "every generated page has one nav" not in made.text
    assert made.text.count("\ntest(") == 3 and "\nfor (const name of" in made.text
    if NODE is not None:
        (tmp_path / "cut.mjs").write_text(made.text)
        ran = subprocess.run([NODE, "--check", str(tmp_path / "cut.mjs")], capture_output=True,
                             text=True, timeout=60)
        assert ran.returncode == 0, ran.stderr


@pytest.mark.skipif(NODE is None, reason="node is not on the seal's PATH, so node's test runner "
                                         "cannot run a moved file")
def test_tests_a_round_only_appended_to_an_approved_node_file_move_to_a_new_file(tmp_path, sealed):
    """Two ``test(...)`` blocks appended to an approved file node's runner runs go to
    ``tests/features.added-r2.test.mjs``, with the approved file's imports and without its
    test; ``node --test`` passes it."""
    run = make_run(tmp_path)
    _approve(run, {"tests/features.test.mjs": NODE_TEST})
    _attempt(run, {"calc.mjs": CALC_MJS, "tests/features.test.mjs": NODE_TEST})
    _attempt(run, {"tests/features.test.mjs": NODE_TEST + NODE_MORE})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    moved = "tests/features.added-r2.test.mjs"
    assert (entry["change"], entry["tests_added"], entry["moved_to"]) == ("added", 2, moved)
    assert entry["said"].endswith(f"only added to it (2 tests added); its 2 new tests moved to {moved}")
    assert _blob(run, "tests/features.test.mjs") == NODE_TEST.encode()
    assert _blob(run, moved) == NODE_MOVED.encode()
    ran = subprocess.run([NODE, "--test", "--test-reporter=tap", moved],
                         cwd=worktree.recorded(run).path, capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0 and "# pass 2" in ran.stdout, ran.stdout + ran.stderr


def test_a_round_that_changed_an_approved_test_and_added_two_moves_the_two(run, sealed):
    """An approved test weakened and two tests added in the same edit: the approved file
    is put back and the round's version saved, and the two new tests move, without the
    weakened one."""
    _approve(run, {"test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + SUB, "test_sub.py": SUB_TEST})
    _attempt(run, {"test_sub.py": WEAK + MORE})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    saved = f"{held_tests.RESTORED}2/test_sub.py"
    assert (entry["change"], entry["moved_to"], entry["tests_moved"]) == (
        "changed", "test_sub_added_r2.py", 2)
    assert entry["said"] == ("test_sub.py: restored to the approved version; the round-2 edit "
                             f"(8 lines changed) is saved at {saved}; its 2 new tests moved to "
                             "test_sub_added_r2.py")
    assert _blob(run, "test_sub.py") == SUB_TEST.encode()
    assert _blob(run, "test_sub_added_r2.py") == MOVED.encode()
    assert (run / saved).read_bytes() == (WEAK + MORE).encode()


def test_a_test_named_as_an_approved_one_is_the_approved_one_and_is_not_moved(run):
    """A second method of the approved test's name is the approved test, as the round left
    it: the round's version holds no new test, so nothing is moved, and no run is made."""
    _approve(run, {"test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + SUB, "test_sub.py": SUB_TEST})
    _attempt(run, {"test_sub.py": SUB_TEST + "\n    def test_sub(self):\n        pass\n"})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    assert entry["change"] == "added"
    assert "moved_to" not in entry and "not_moved" not in entry
    assert entry["said"].endswith("put it in a new test file")
    assert _blob(run, "test_sub.py") == SUB_TEST.encode()


def test_a_moved_file_that_mends_an_approved_test_as_it_loads_is_not_moved(tmp_path, sealed):
    """Planted: ``calc.sub`` is wrong, so the approved test fails; the round adds a test
    and, as its file loads, rewrites ``calc.sub``. Alone, the new file passes; run with the
    approved file, the approved test passes too. An approved test's outcome changed, so
    nothing is moved and the fact says so."""
    run = make_run(tmp_path, files={"tests/__init__.py": ""})
    _approve(run, {"tests/test_sub.py": SUB_TEST})
    _attempt(run, {"calc.py": FIXED + WRONG_SUB, "tests/test_sub.py": SUB_TEST})
    _attempt(run, {"tests/test_sub.py": SUB_TEST + SUB_PATCH})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    assert (entry["change"], entry["not_moved"]) == ("added", added_tests.CHANGED)
    assert entry["said"].endswith(f"; its new tests were not moved to a new file: "
                                  f"{added_tests.CHANGED}; to keep what it added, put it in a "
                                  "new test file")
    assert _blob(run, "tests/test_sub.py") == SUB_TEST.encode()
    assert "added_r2" not in git(Path(worktree.recorded(run).path), "ls-files")


@pytest.mark.skipif(NODE is None, reason="node is not on the seal's PATH, so node's test runner "
                                         "cannot run a moved file")
def test_a_moved_node_file_that_mends_an_approved_test_as_it_loads_is_not_moved(tmp_path, sealed):
    """Planted, in node: the round's file replaces an exported object's method at its top
    level, so the approved test that failed passes when both run in one process: not
    moved."""
    run = make_run(tmp_path)
    _approve(run, {"tests/features.test.mjs": NODE_OPS_TEST})
    _attempt(run, {"calc.mjs": CALC_OPS_MJS, "tests/features.test.mjs": NODE_OPS_TEST})
    _attempt(run, {"tests/features.test.mjs": NODE_OPS_TEST + NODE_OPS_PATCH})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    assert entry["not_moved"] == added_tests.CHANGED
    assert "added-r2" not in git(Path(worktree.recorded(run).path), "ls-files")


def test_a_new_file_whose_name_the_attempt_already_holds_gets_a_number(tmp_path, sealed):
    """The attempt already holds the new file's name, in another case
    (``tests/Test_Sub_Added_R2.py``, one file where case does not count): the moved tests go
    to ``tests/test_sub_added_r2_2.py``, and the file that was there is left as it was."""
    run = _moving_run(tmp_path, {"tests/Test_Sub_Added_R2.py": "# somebody else's\n"})
    _attempt(run, {"tests/test_sub.py": SUB_TEST + MORE})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    assert entry["moved_to"] == "tests/test_sub_added_r2_2.py"
    assert _blob(run, "tests/test_sub_added_r2_2.py") == MOVED.encode()
    assert _blob(run, "tests/Test_Sub_Added_R2.py") == b"# somebody else's\n"


def test_a_new_file_is_never_written_over(tmp_path):
    """Something that came to stand at the new file's path after it was named is left as
    it is, and the tests are not moved."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x_added_r2.py").write_text("# there first\n")
    move = added_tests.Move("tests/test_x.py", "tests/test_x_added_r2.py", "# moved\n", 1)
    assert held_tests._written(tmp_path, move) == added_tests.Move(
        "tests/test_x.py", why="something already stands at tests/test_x_added_r2.py")
    assert (tmp_path / "tests/test_x_added_r2.py").read_text() == "# there first\n"


def test_new_tests_that_do_not_pass_on_their_own_are_not_moved(tmp_path, sealed):
    """An appended test that fails run alone stays saved in the run, not delivered, and
    the fact says it did not pass."""
    run = _moving_run(tmp_path)
    wrong = "\n    def test_sub_wrong(self):\n        self.assertEqual(sub(1, 1), 5)\n"
    _attempt(run, {"tests/test_sub.py": SUB_TEST + wrong})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    assert entry["not_moved"] == ("run on its own with unittest, 1 of its 1 new test did not "
                                  "pass (exit 1)")
    assert "added_r2" not in git(Path(worktree.recorded(run).path), "ls-files")
    assert (run / entry["saved"]).read_text() == SUB_TEST + wrong


def test_new_tests_are_not_moved_where_they_cannot_be_run(tmp_path, monkeypatch):
    """With no seal to run the new file in, nothing is moved and the fact says so; the
    approved file is put back as ever."""
    def no_seal(*_args: Any, **_kwargs: Any) -> None:
        raise seal.SealError("no seal in this test")

    monkeypatch.setattr(added_tests.sealed_check, "run", no_seal)
    run = _moving_run(tmp_path)
    _attempt(run, {"tests/test_sub.py": SUB_TEST + MORE})
    [entry] = _hold(run)[held_tests.FACT]["restorations"]
    assert entry["not_moved"] == "the seal could not run it here"
    assert _blob(run, "tests/test_sub.py") == SUB_TEST.encode()
    assert "added_r2" not in git(Path(worktree.recorded(run).path), "ls-files")


#: An approved pytest file with a path set-up, a constant, a fixture, a test function and a
#: test class, and a round that appends an import, a test function and a test class.
TOP = ("import sys\n\nsys.path.insert(0, '.')\nimport pytest\n\nfrom calc import sub\n\n"
       "K = 3\n\n\n@pytest.fixture\ndef calc():\n    return sub\n\n\n# The approved function.\n"
       "def test_a(calc):\n    assert calc(1, 1) == 0\n\n\nclass TestB:\n"
       "    def test_b(self):\n        assert sub(2, 1) == 1\n")
TOP_MORE = ("\n\nfrom calc import add\n\n\ndef test_c(calc):\n    assert calc(K, 1) == 2\n\n\n"
            "class TestD:\n    def test_d(self):\n        assert add(1, 1) == 2\n")


def test_a_cut_keeps_what_the_new_tests_need_and_takes_out_the_approved_tests():
    """The new file keeps the path set-up, imports, constant and fixture, and holds only
    the new tests, named as a runner names them. A new class that derives from the approved
    test class keeps that class, emptied of its tests. A node test inserted before the
    approved one is new as well as one appended."""
    made = added_tests.cut("tests/test_top.py", TOP, TOP + TOP_MORE)
    assert isinstance(made, added_tests.Cut)
    assert made.text == ("import sys\n\nsys.path.insert(0, '.')\nimport pytest\n\nfrom calc "
                         "import sub\n\nK = 3\n\n\n@pytest.fixture\ndef calc():\n    return sub\n"
                         "\n\n" + TOP_MORE.lstrip("\n"))
    assert (made.language, made.tests, made.count) == ("python", ("test_c", "TestD.test_d"), 2)
    derived = added_tests.cut("tests/test_sub.py", SUB_TEST, SUB_TEST + "\n\nclass More(Sub):\n"
                              "    def test_more(self):\n        pass\n")
    assert isinstance(derived, added_tests.Cut)
    assert derived.text == ("import unittest\n\nfrom calc import sub\n\n\nclass Sub(unittest."
                            "TestCase):\n    pass\n\n\nclass More(Sub):\n    def test_more(self):\n"
                            "        pass\n")
    assert derived.tests == ("More.test_more",)
    node = added_tests.cut("tests/features.test.mjs", NODE_TEST, NODE_TEST + NODE_MORE)
    assert isinstance(node, added_tests.Cut)
    assert (node.text, node.language, node.count) == (NODE_MOVED, "node", 2)
    inserted = added_tests.cut("tests/features.test.mjs", NODE_TEST, NODE_TEST.replace(
        "// The approved test.\n", "test('x', () => {});\n\n// The approved test.\n"))
    assert isinstance(inserted, added_tests.Cut) and inserted.tests == ("x",)
    assert "add adds" not in inserted.text


@pytest.mark.parametrize("path, approved, have, why", [
    ("tests/test_sub.py", SUB_TEST, SUB_TEST + "\n# only a comment\n", None),
    ("tests/test_sub.py", SUB_TEST, SUB_TEST + "\n\ndef helper():\n    return 1\n", None),
    ("tests/test_sub.py", SUB_TEST, SUB_TEST.replace("(5, 3)", "(6, 4)"), None),
    ("tests/test_sub.py", SUB_TEST, SUB_TEST + "\n    def test_(:\n", "it does not parse as Python"),
    ("tests/features.test.mjs", NODE_TEST, NODE_TEST + "\nfunction helper() {\n  return 1;\n}\n",
     None),
    ("tests/features.test.mjs", NODE_TEST, NODE_TEST + "\ntest('add adds', () => {});\n",
     "its test titles repeat, so which of its tests are new is unclear"),
    ("tests/features.test.mjs", NODE_TEST, NODE_TEST.replace(
        "test('add adds', () => {\n", "describe('s', () => {\ntest('add adds', () => {\n").replace(
        "});\n", "});\n  test('new', () => {});\n});\n"),
     "line 6 holds approved and new tests together, so it can be moved neither whole nor in part"),
    ("tests/features.test.mjs", NODE_TEST, NODE_TEST + "\nconst t = 'x';\ntest(t, () => {});\n",
     "a test's title is not a plain string, so which of its tests are new is unclear"),
    ("tests/features.test.mjs", NODE_TEST, NODE_TEST + "\ntest('x', () => {\n  const s = '\n",
     "it cannot be read as plain JavaScript"),
    ("tests/features.test.js", NODE_TEST.replace("node:test", "vitest"),
     NODE_TEST.replace("node:test", "vitest") + "\ntest('x', () => {});\n",
     "it does not import node's test runner (node:test), so its tests cannot be run on their "
     "own"),
    ("tests/features.test.ts", "x\n", "x\ntest('x', () => {});\n",
     "it is neither Python nor JavaScript run by node"),
], ids=["comment only", "helper function", "edited approved test", "does not parse",
        "node helper", "node repeated title", "node mixed statement", "node title not a string",
        "node open string", "not node:test", "typescript"])
def test_what_holds_no_new_test_or_cannot_be_cut_is_not_cut(path, approved, have, why):
    assert added_tests.cut(path, approved, have) == why


def test_node_outcomes_are_read_from_its_tap_report_not_from_what_a_test_reported(tmp_path):
    """Each test by its suites' titles and its own, skipped and to-do ones idle; lines in
    a test's YAML block, where its error message is, are not read; a repeated name, or no
    report, reads nothing."""
    tap = ("TAP version 13\n# Subtest: suite\n    # Subtest: inner\n    ok 1 - inner\n"
           "      ---\n      duration_ms: 1\n      ...\n    # Subtest: later\n"
           "    ok 2 - later # SKIP\n    1..2\nok 1 - suite\n  ---\n  type: 'suite'\n  ...\n"
           "# Subtest: fails\nnot ok 2 - fails\n  ---\n  error: |-\n    msg\n"
           "        ok 9 - forged\n    # Subtest: forged too\n  ...\n# Subtest: todo\n"
           "ok 3 - todo # TODO\n1..3\n# pass 1\n")
    (tmp_path / "r.tap").write_text(tap)
    assert added_tests._tap(tmp_path / "r.tap") == {
        "suite > inner": "passed", "suite > later": "idle", "suite": "passed",
        "fails": "failed", "todo": "idle"}
    (tmp_path / "again.tap").write_text("ok 1 - a\nok 2 - a\n")
    assert added_tests._tap(tmp_path / "again.tap") is None
    assert added_tests._tap(tmp_path / "none.tap") is None


def test_a_new_file_is_named_so_the_runner_that_finds_the_approved_one_finds_it():
    """The prefix or suffix a runner's default pattern keys on stays; a taken name, in any
    case, gets a number; a name no default pattern finds gets none."""
    free = lambda _path: False  # noqa: E731
    assert [added_tests.name(path, 2, free) for path in (
        "tests/test_x.py", "tests/x_test.py", "tests/features.test.mjs", "spec/x.spec.js",
        "test/x_test.cjs", "test/test-x.js", "tests/check_x.py", "tests/x.mjs")] == [
        "tests/test_x_added_r2.py", "tests/x_added_r2_test.py",
        "tests/features.added-r2.test.mjs", "spec/x.added-r2.spec.js", "test/x.added-r2_test.cjs",
        "test/test-x.added-r2.js", None, None]
    held = {"tests/test_x_added_r3.py", "tests/features.added-r3.test.mjs"}
    taken = lambda path: path.lower() in held  # noqa: E731
    assert added_tests.name("tests/test_x.py", 3, taken) == "tests/test_x_added_r3_2.py"
    assert added_tests.name("tests/features.test.mjs", 3, taken) == \
        "tests/features.added-r3-2.test.mjs"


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
