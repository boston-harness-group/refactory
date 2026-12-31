"""Problem files: Swarm Refactory's problem files as scored packs.

What runs model-written code -- a problem file's own graders through ``kit.run_harness``
-- runs it under refactory's seal with Python 3.12, numpy and scipy (`kit`, Swarm's
``swarm.problems.kit`` ported).

Boundary: ``product`` (``refactory_dsh/data/boundary.json``). The pack declares no mode
of its own.
"""

from refactory_dsh.nn import Package

__all__ = ["PACKAGE"]

PACKAGE = Package(
    name="problem_files",
    description="Swarm Refactory problem files as scored packs.",
    modes=(),
)
