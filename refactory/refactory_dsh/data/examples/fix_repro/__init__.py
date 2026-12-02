"""fix_repro: change the person's code so a failing test passes, reproducing first.

A worked example of a built mode that changes code (create's `reference.md` shows it to
a builder whose brief is that kind). Before any model call it runs the person's failing
test in the run's own copy of the repository (`repo_change.locate`) and keeps that run
(`outcomes.record_claim`): a test that passes ends the run "not reproducible"
(`outcomes.not_reproducible`), one that crashes stops it. Then the model writes a fix,
which may touch source files only (never tests, conftest.py or pytest's configuration),
and the run proceeds only when the test and the suite pass with nothing crashed. The fix
comes back as `result/changes.patch` and `result/files/` (`repo_change.report`).
"""

from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import Fix

PACKAGE = Package(
    name="fix_repro",
    description="Reproduce a failing test, then change the code until it and the suite pass.",
    modes=(Fix,),
    ops=("refactory_packages.fix_repro.ops", "refactory_dsh.repo_change"),
)
INPUTS = ("target",)
