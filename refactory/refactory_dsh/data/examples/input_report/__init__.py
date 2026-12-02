"""input_report: report every line of the person's files that matches a pattern, none invented.

A worked example of a built mode that reads inputs and writes a report (create's
`reference.md` shows it to a builder whose brief is that kind). A deterministic scan of
the run's own copy of the folder (`repo_change.locate`) finds the lines before any model
call; none found ends the run with an empty report, "not reproducible". The model writes
`report.json`, a finding per line, and the gate checks that every scanned line is covered
and every quote is a whole line of its file. The report comes back as
`result/files/report.json` and `result/changes.patch` (`repo_change.report`).
"""

from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import Report

PACKAGE = Package(
    name="input_report",
    description="Report every line of a folder that matches a pattern, as JSON, each finding quoting its line.",
    modes=(Report,),
    ops=("refactory_packages.input_report.ops", "refactory_dsh.repo_change"),
)
INPUTS = ("target",)
