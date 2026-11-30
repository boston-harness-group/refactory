# repro_test

Writes one new pytest test that fails on the repository's code as it is today because of
the bug you describe. The test must fail by its own assertion: a test that crashes (an
import error, a `NameError`) or passes is not a reproduction, and the run tries again with
what the test run said. Source files are never changed.

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory ceo repro_test/write_test --knob target=<repository> --knob bug=<what is wrong>`

- `target`: the repository or plain folder with the bug. It is only read: the run works in
  its own copy.
- `bug`: the bug, in your words, e.g. "add(2, 3) returns -1".
- `test_file`: where the new test goes (default `tests/test_repro.py`).

## Outputs

Each run writes to its run folder, `.factory/interactive/repro_test-write_test/` in the
project unless `--workdir` names another: `result/changes.patch` (the new test, to apply
with `git apply`), the test itself under `result/files/`, `result.json` (with the command
that applies the patch) and `verdict.json` (how the test failed).

## Limits

It runs the test with refactory's own Python, so a repository that needs its own
environment to import may crash the test. It writes one test file and judges only that
file; it does not fix the bug.
