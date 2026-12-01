from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import Solve

PACKAGE = Package(
    name="game24",
    description="Game of 24: combine four numbers with +-×÷ to make 24",
    modes=(Solve,),
    ops=("refactory_packages.game24.ops",),
)
