"""Problem files: Swarm Refactory's problem files as scored packs.

A Swarm problem file is a Python module with a ``BRIEF``, a ``SEED``, one grader --
``score(output)`` or ``evaluate(program)`` -- and optionally the hidden graders
``validate`` and ``test``, ``FILES``, ``TIMEOUT_S``, ``BEST``, ``SCALE`` and ``NAME``
(`problem_file`). This pack turns one into a pack of its own (`generate`)::

    python -m refactory_packages.problem_files job_shop.py <project>/.factory/packages
    refactory optimize job_shop/job_shop --strategy team --project <project>

or, from Python, ``generate_pack(problem_file, out_dir, name=None)``. The generated pack's
mode has a ``program`` code knob (SEED, or a stub that scores 0 where there is none),
written into its mode.py as code so ``refactory adopt`` writes a winner back into it, and
runs it as discovery-math runs its programs (`mode`): a ``score`` problem's ``main()``
runs sealed and the Task's ``score`` grades what it returned; an ``evaluate`` problem's
grader gets the program's source and runs it itself. Its Task has one item per part
(`task`): train graded by ``score|evaluate``, val by ``validate`` (by the train grader
where there is none, so val then equals train, as Swarm chooses on the visible score), and
test by ``test`` (no test part where there is none). The generated README says which.

What runs model-written code -- the ``run`` step, and a problem file's own graders
through ``kit.run_harness`` -- runs it under refactory's seal with Python 3.12, numpy and
scipy (`kit`, Swarm's ``swarm.problems.kit`` ported; a problem file importing that
module gets this one where Swarm is not installed). One of Swarm's benchmarks comes with
it, ``benchmarks/job_shop.py``, its imports adapted. Swarm's vm_sort is a fixture of the
tests instead: its grader turns the candidate's program into Python and runs it in the
grading process, outside the seal. A problem file a person converts is graded by its own
grader, their code.

Boundary: ``product`` (``refactory_dsh/data/boundary.json``). The pack declares no mode
of its own: its modes are the ones it generates.
"""

from refactory_dsh.nn import Package

from refactory_packages.problem_files.generate import generate_pack

__all__ = ["PACKAGE", "generate_pack"]

PACKAGE = Package(
    name="problem_files",
    description="Swarm Refactory problem files as scored packs (generate_pack).",
    modes=(),
)
