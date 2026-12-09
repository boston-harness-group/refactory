from __future__ import annotations

from refactory_dsh.nn import Package

from .chain_mode import SalesChain
from .clean_mode import Clean
from .find_effect_mode import FindEffect
from .pipeline_flat_mode import PipelineFlat
from .report_mode import Report
from .summarize_mode import Summarize

PACKAGE = Package(
    name="sales_v1",
    description="Sales analysis pipeline: clean, summarize, find_effect, report",
    modes=(Clean, Summarize, FindEffect, Report, PipelineFlat, SalesChain),
    ops=("refactory_packages.sales_v1.ops",),
)
