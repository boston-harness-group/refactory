# repro_test

Writes one new pytest test that fails on the repository's code as it is today because of
the bug you describe, and changes nothing else. A test counts only when every assertion in
it is about a value the repository's code produced (`assert 1 == 2` does not), it compares
no float with `==`, and it fails by its own assertion: a test that crashes or passes is not
a reproduction, and the run tries again with what the test run said. The test must import
the repository's real module: an entry in `sys.modules`, an import hook, an `importlib`
loader, a stub `*.py` module the test writes, or a `sys.path` entry outside the repository
(such as `tmp_path`) is refused, because a test that supplies the import it needs is not
reproducing the code's failure. Pointing `sys.path` at the repository's own layout (its
`src/`, by a `__file__`-based path or a relative one) is allowed.

Give it the fix too (`fix_patch`) and it checks the bug the strong way: the test must also
pass once the fix is applied, and a fix already in the code ends the run, before any model
call, with the honest result "not reproducible". Without a fix, a test that keeps passing
on today's code ends the run as "not reproducible" too, never as a reproduction.

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory run repro_test/write_test --knob target=<repository> --knob bug=<what is wrong>`

- `target`: the repository or plain folder with the bug. It is only read: the run works in
  its own copy.
- `bug`: the bug, in your words, e.g. "add(2, 3) returns -1".
- `fix_patch`: optional, a patch (as `git diff` writes it) that fixes the bug.
- `test_file`: where the new test goes (default `tests/test_repro.py`).

## Outputs

Each run writes to its run folder, `.factory/interactive/repro_test-write_test/` in the
project unless `--workdir` names another: `result/changes.patch` (the new test, to apply
with `git apply`), the test itself under `result/files/`, `result.json` (with the command
that applies the patch), `result/claim-before.json` (the test on today's code),
`result/claim-after.json` and `result/claim.json` with a fix, and `verdict.json`. Its
score is 1 for a reproducing test (`resolved` with a fix, `reproduced` without), 0 for
"not reproducible".

## Limits

Without a fix it cannot show the test fails *because of this bug*: only that it fails by
an assertion about the code's own values. Give the fix when you have one. Money and other
decimal amounts must be compared as `decimal.Decimal`, other floats with `pytest.approx`.
It runs the test with refactory's own Python, so a repository that needs its own
environment may crash the test. It writes one test file and does not fix the bug.
