"""repro_test: write a new test that fails on today's code, for the right reason.

A worked example of a built mode that writes tests (create's `reference.md` shows it to
a builder whose brief is that kind). It reads the person's repository only through the
run's own copy (`repo_change.locate`), lets the model write one test file there, and
decides whether that test reproduces the bug with `refactory_dsh.outcomes`: the test must
fail by its own assertion, never crash, and touch no source file. The test comes back as
`result/changes.patch` and `result/files/` (`repo_change.report`).
"""

from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import WriteTest

PACKAGE = Package(
    name="repro_test",
    description="Write a test that fails on today's code for the right reason; source untouched.",
    modes=(WriteTest,),
    ops=("refactory_packages.repro_test.ops", "refactory_dsh.repo_change"),
)
