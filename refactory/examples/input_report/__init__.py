"""input_report: read the person's files and report findings in a stated format, none invented.

A worked example of a built mode that reads inputs and writes a report (create's
`reference.md` shows it to a builder whose brief is that kind). The model reads the run's
own copy of the folder (`repo_change.locate`) and writes `report.json`: a list of
findings, each with the file it is in and a quote copied from that file. The gate checks
every quote against the file, so a finding the input does not hold sends the report back;
the agent's own claims decide nothing. The report comes back as `result/files/report.json`
and `result/changes.patch` (`repo_change.report`).
"""

from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import Report

PACKAGE = Package(
    name="input_report",
    description="Report findings in a folder as JSON, each quoting the file it is in; nothing invented.",
    modes=(Report,),
    ops=("refactory_packages.input_report.ops", "refactory_dsh.repo_change"),
)
