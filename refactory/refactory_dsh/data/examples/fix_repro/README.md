# fix_repro

Fixes the code of a repository so that a test that fails today passes. Before any model
call it runs the test in its own copy of the repository and keeps that run
(`result/claim-before.json`). A test that already passes ends the run with the honest
result, "not reproducible" (`result/claim.json`), no change and no fix claimed. A test that
crashes (an import error, a `NameError`) stops the run with an error. Only source files
may change: a change to a test, a `conftest.py`, pytest's configuration, or a deleted
file, is refused, so a fix cannot pass by changing what checks it. The run proceeds only
when the test and the rest of the suite pass with nothing crashed; that run is kept too
(`result/claim-after.json`).

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory run fix_repro/fix --knob target=<repository> --knob test=<tests/test_x.py::test_y>`

- `target`: the repository or plain folder to fix. It is only read: the run works in its
  own copy.
- `test`: the failing test, as a pytest node id.
- `suite`: the tests that must keep passing (default `tests`).

## Outputs

Each run writes to its run folder, `.factory/interactive/fix_repro-fix/` in the project
unless `--workdir` names another: `result/changes.patch` (the fix, to apply with
`git apply`), the changed files under `result/files/`, `result.json` (with the command
that applies the patch), `result/claim-before.json` and `result/claim-after.json` (the
test before and after), `result/claim.json` (`resolved`, or `not_reproducible`) and
`verdict.json`. Its score is 1 for a fix, 0 for "not reproducible".

## Limits

It runs the tests with refactory's own Python, so a repository that needs its own
environment may crash its tests, and the run then stops. It fixes against one test and
the suite; it does not judge whether the fix is the right design. Only `.py` source
files may change.
