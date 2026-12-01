"""repro_test: write a new test that fails on today's code because of the bug.

A worked example of a built mode that writes tests (create's `reference.md` shows it to
a builder whose brief is that kind). It reads the person's repository only through the
run's own copy (`repo_change.locate`), lets the model write one new test file there, and
decides with `refactory_dsh.outcomes` and the test's own code: every assertion is about a
value the repository's code produced, no float is compared with `==`, the test fails by
its own assertion and, given the fix, passes once it is applied. A test that never fails
ends the run "not reproducible". The test comes back as `result/changes.patch` and
`result/files/` (`repo_change.report`).
"""

from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import WriteTest

PACKAGE = Package(
    name="repro_test",
    description="Write a test that fails on today's code because of the bug; source untouched.",
    modes=(WriteTest,),
    ops=("refactory_packages.repro_test.ops", "refactory_dsh.repo_change"),
)
INPUTS = ("target", "fix_patch")
