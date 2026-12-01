"""check_writer: write a check script that catches a defect and passes once it is fixed.

A worked example of a built mode that writes a check (create's `reference.md` shows it to
a builder whose brief is that kind). Before any model call it checks the person's fix
applies to the run's own copy of the repository (`repo_change.locate`); a fix already in
the code ends the run "not reproducible" (`outcomes.not_reproducible`). The model then
writes one script, and `refactory_dsh.outcomes.run_script` decides, twice: on today's code
it must exit non-zero on purpose (not crash), and on a copy with the fix applied it must
exit 0. Both runs are kept (`outcomes.record_claim`). The script comes back as
`result/changes.patch` and `result/files/` (`repo_change.report`).
"""

from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import WriteCheck

PACKAGE = Package(
    name="check_writer",
    description="Write a check script that fails on purpose on the defect and passes once it is fixed.",
    modes=(WriteCheck,),
    ops=("refactory_packages.check_writer.ops", "refactory_dsh.repo_change"),
)
INPUTS = ("target", "fix_patch")
