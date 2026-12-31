"""The team for design runs: a team of agents builds a repository change, where a design
run's single builder would.

A product pack (akashgit/refactory#14), for an op that runs the team engine of the ``team``
pack (``team/engine.py``) over two seams of its own. What ships so far are the seams:

- ``store.py``: candidates are commits in a store inside the run; a build or a grading
  works in a clone of its own outside it.
- ``git_workspace.py``: the engine's workspace over the store (``seams.Workspace``): each
  request (``requests.py``), each build's clone and sealed session, what it left read back
  as a single-agent emit collects it, the new commit, and the winner's emission.
- ``grader.py``: the engine's grader (``seams.Grader``): the run's test command run sealed in
  a clone of each candidate (``sealed_check.py``), scored by its pass fraction
  (``pass_fraction.py``), with the pairwise judge and a hidden rubric to break ties.

Boundary: ``product`` (``refactory_dsh/data/boundary.json``). It imports product modules
(``worktree``, ``create_ops``, ``check_digest``) and the ``team`` pack, a core pack, which never imports it;
nothing in core does.
"""

from refactory_dsh.nn import Package

PACKAGE = Package(
    name="team_design",
    description="Team build for design runs: a team of agents builds a repository change "
                "where a design run's single builder would.",
    modes=(),
    requires=("team",),
)
