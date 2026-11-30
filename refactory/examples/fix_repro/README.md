# fix_repro

Fixes the code of a repository so that a test that fails today passes. It first
reproduces the failure in its own copy of the repository: the test must fail by its own
assertion. A test that already passes, or that crashes (an import error, a `NameError`),
stops the run with an error instead of a "fix". The run then proceeds only when the test
and the rest of the suite pass with nothing crashed, and the test itself was not changed.

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory ceo fix_repro/fix --knob target=<repository> --knob test=<tests/test_x.py::test_y>`

- `target`: the repository or plain folder to fix. It is only read: the run works in its
  own copy.
- `test`: the failing test, as a pytest node id.
- `suite`: the tests that must keep passing (default `tests`).

## Outputs

Each run writes to its run folder, `.factory/interactive/fix_repro-fix/` in the project
unless `--workdir` names another: `result/changes.patch` (the fix, to apply with
`git apply`), the changed files under `result/files/`, `result.json` (with the command
that applies the patch), `reproduced.json` (how the test failed before) and
`verdict.json` (how the tests ran after).

## Limits

It runs the tests with refactory's own Python, so a repository that needs its own
environment may crash its tests, and the run then stops. It fixes against one test; it
does not judge whether the fix is the right design.
