"""java_repro_test: write a new JUnit test that fails on today's code because of the bug.

A worked example of a built mode whose target is not Python: the mode is Python, the
repository it works on is a Maven project in Java (create's `reference.md` shows it to a
builder whose brief names such a target). It reads the person's repository only through
the run's own copy (`repo_change.locate`), lets the model write one new test class there,
and decides with `refactory_dsh.outcomes` and Maven's own test report: the test uses the
project's code, fails by a JUnit assertion (a test that does not compile or throws
anything else has crashed) and, given the fix, passes once it is applied. A test that
never fails ends the run "not reproducible". The test comes back as
`result/changes.patch` and `result/files/` (`repo_change.report`).
"""

from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import WriteJUnitTest

PACKAGE = Package(
    name="java_repro_test",
    description="Write a JUnit test that fails on today's code because of the bug; source untouched.",
    modes=(WriteJUnitTest,),
    ops=("refactory_packages.java_repro_test.ops", "refactory_dsh.repo_change"),
)
INPUTS = ("target", "fix_patch")
#: Maven fetches the plugins and dependencies that are not in the person's own
#: repository yet: a run writes its own, inside its folder.
NETWORK = True
