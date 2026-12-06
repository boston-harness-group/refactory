# check_writer

Writes a check script that catches a defect in a repository and passes once the defect
is fixed. Before any model call it checks that your fix patch applies to its own copy of
the repository: a fix that is already in the code ends the run with the honest result,
"not reproducible", and no check. The script is then run twice: on the code as it is, it
must exit 1 on purpose (a crash such as an import error is not a detection), and on a copy
with your fix applied, it must exit 0. The new script is the only change allowed. Anything
else goes back to the model with what the runs said.

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory run check_writer/write_check --knob target=<repository> --knob fix_patch=<patch> --knob defect=<what is wrong>`

- `target`: the repository or plain folder with the defect. It is only read: the run
  works in its own copy.
- `fix_patch`: a patch (as `git diff` writes it) that fixes the defect.
- `defect`: the defect, in your words.
- `check_file`: where the script goes, under `checks/` (default `checks/check_defect.py`).

## Outputs

Each run writes to its run folder, `.factory/interactive/check_writer-write_check/` in the
project unless `--workdir` names another: `result/changes.patch` (the new check, to apply
with `git apply`), the script under `result/files/`, `result.json` (with the command that
applies the patch), `result/claim-before.json` and `result/claim-after.json` (the script
on the defect and on the fix), `result/claim.json` and `verdict.json`. Its score is 1 for a
working check, 0 for "not reproducible".

## Limits

The check runs with refactory's own Python from the repository's root. It needs a patch
that fixes the defect; without one it cannot show the check passes once fixed, and stops.
That the patch applies is all it checks before the model writes the script: whether the
defect shows is decided by the script's two runs.
