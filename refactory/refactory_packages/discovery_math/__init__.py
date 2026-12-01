"""Discovery-math: three math discovery tasks from Jia et al.

Circle packing, Heilbronn (convex, 13 points) and the second autocorrelation
inequality (C2). Each mode runs a candidate program as a sealed script and
scores the construction.

Starting programs adapted from SkyDiscover (Apache-2.0,
google-deepmind/alphaevolve_results).
"""
from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import C2Program, CirclePackingProgram, HeilbronnProgram

PACKAGE = Package(
    name="discovery_math",
    description="Three math discovery tasks: circle packing, Heilbronn, C2.",
    modes=(CirclePackingProgram, HeilbronnProgram, C2Program),
    ops=("refactory_packages.discovery_math.ops", "refactory_dsh.snippet"),
)
