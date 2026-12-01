from __future__ import annotations

from refactory_dsh.nn import Package

from .mode import Route

PACKAGE = Package(
    name="banking77",
    description="Banking77: classify support messages among 12 confusable intents",
    modes=(Route,),
    ops=("refactory_packages.banking77.ops",),
)
