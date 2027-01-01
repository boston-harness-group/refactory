"""The team for design runs: a team of agents builds a repository change, where a design
run's single builder would.

A product pack (akashgit/refactory#14, #15). Its op, ``team_build`` (``ops.py``), stands
where the build loop's first ``emit`` is: it runs the team engine of the ``team`` pack
(``team/engine.py``) over two seams of its own and writes the kept build's change into
``emit.txt`` exactly as the single builder's is written, for materialise to apply. Its
mode, ``team_design/design`` (``design.py``), is design with that op building the first
attempt from a brief and a grader the person approves at the strategy gate.

- ``store.py``: candidates are commits in a store inside the run; a build or a grading
  works in a clone of its own outside it.
- ``git_workspace.py``: the engine's workspace over the store (``seams.Workspace``): each
  request (``requests.py``), each build's clone and sealed session, what it left read back
  as a single-agent emit collects it, the new commit, and the winner's emission.
- ``grader.py``: the engine's grader (``seams.Grader``): the run's test command run sealed in
  a clone of each candidate (``sealed_check.py``), scored by its pass fraction
  (``pass_fraction.py``, from a report ``reports.py`` asks the runner for), with the
  pairwise judge and a hidden rubric to break ties; the judge compares the builds, on the
  rubric or the brief, when the tests cannot grade them (``dependencies.py`` reads one
  reason: a declared dependency not installed where the tests run).
- ``approved_tests.py``: the grader's tests: the files and runner configuration no build
  changes, and the approved new tests laid over every graded tree.
- ``driver.py``: the engine as the op drives it, with no ``Run``: its room (a build cap,
  a time envelope under the op's timeout, the run's shared budget), a person's steering
  as board notes, and its journal.
- ``design.py``: the mode, design's graph with the team's files written by the design step
  and read by the strategy gate, and the first attempt routed to the op.
- ``gate_ops.py``: the mode's small ops: the team's files on the gate's card, with how
  builds will be compared, and the route of the first attempt to the team.
- ``preflight.py``: what the team will do, found with no model before it costs anything:
  the seal, before the run starts; the seed's grading -- by the tests or by the judge --
  on the gate's card.
- ``summary.py``: the ``build_summary`` and ``new_tests_on_base`` facts, from counts and
  fixed sentences alone.
- ``held_tests.py``: the node after every materialise that puts the approved tests back as
  approved; ``added_tests.py``: the new tests a later round wrote into one, moved to a new
  file beside it that passes on its own and changes no approved test's outcome.

Its known limits are listed where design's architecture describes it
(``docs/architecture.md``, "A team can build the first attempt").

Its ``journals`` name the op's folder, ``team_build/``, as the op's own resumable journal,
which an acknowledged stop leaves in place (``recovery.kept_journals``).

Its ``ops`` name every module its mode's nodes call -- its own three, and the library's that
design's nodes call, which the mode runs as design does -- and ``repo_change``, through which
design's steps change the repository, as ``default_pack`` names them for design: a resumed
run pins the modules ``ops`` names (``recovery.configuration_fingerprints``), so a design
module could not change under a team_design run any more than under a design run.

Boundary: ``product`` (``refactory_dsh/data/boundary.json``). It imports product modules
(``worktree``, ``create_ops``, ``check_digest``, ``repo_change``) and the ``team`` pack, a
core pack, which never imports it; nothing in core does.
"""

from refactory_dsh.nn import Package

from refactory_packages.team_design import ops
from refactory_packages.team_design.design import TeamDesignMode

PACKAGE = Package(
    name="team_design",
    description="Team build for design runs: a team of agents builds a repository change "
                "where a design run's single builder would.",
    modes=(TeamDesignMode,),
    ops=("refactory_packages.team_design.ops", "refactory_packages.team_design.gate_ops",
         "refactory_packages.team_design.held_tests",
         "refactory_dsh.code_graph", "refactory_dsh.create_ops", "refactory_dsh.design_claims",
         "refactory_dsh.design_ops", "refactory_dsh.repo_change", "refactory_dsh.delivery"),
    requires=("team",),
    # The op's folder is its own resumable journal: an acknowledged stop leaves it in place,
    # and the op reads it back and validates it (``ops.py``, "Resume").
    journals=((f"{ops.__name__}:team_build", f"{ops.FOLDER}/"),),
)
