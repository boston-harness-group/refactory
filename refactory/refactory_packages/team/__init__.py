"""The team method: a team of agents on a shared board, as an outer-loop strategy.

A *strategy* package, not a mode package: it declares no modes, only ``TeamLoop``
(``loop.py``), which drives any mode with an open text or code knob. The package
contributes it through ``Package.strategies``, so ``strategies.resolve("team")`` (and
``--strategy team`` on the command line) finds it by package discovery; it is not in the
library's own ``STRATEGIES`` table.

What ships now: a gated loop over the core blocks (akashgit/refactory#3) whose steps are
the team's stage tasks (#5) -- research, strategize, review and build, chosen by a stage
policy (``policy.py``: the swarm's rules, or fixed or adaptive shares) -- on the team's
shared board (#4, ``board.py``), which records every note, strategy, candidate, review and
refused build and feeds the next task. Research, strategize and review are one text-only
model call each (``stages.py``); a build is an agent session sealed to a folder of knob
files (``build.py``, ``workdir.py``, #6), in the mode the swarm's bandit picks
(``bandit.py``: a fresh line, a refinement or a crossover), whose changed files become
the proposal. Several agents work at once (``scheduler.py``, #7): agent threads make the
tasks' calls and the strategy's own thread applies them in task order, on one board or on
isolated islands (``island.py``); see ``loop.py``. The team at work is an engine
(``engine.py``, #13) that reaches candidates only through two seams (``seams.py``): a
workspace, where they live, and a grader, how they are scored. ``TeamLoop`` drives it over
a mode state in a run (``mode_state.py``); the design-run op drives it over git clones
and a test command (#14).

Boundary: ``core`` (``refactory_dsh/data/boundary.json``). The pack holds the team
*method* -- the outer-loop strategy, its board and its scheduler -- and a method is a core pack, as ``gepa`` and ``skillopt`` are (``docs/methods.md``). So it
never imports a product module (``tests/test_boundary.py`` scans core packs): the
design-run op that needs product modules (``clones``, ``build_loop``, ``repo_change``)
goes in a separate product pack (#14).
"""

from refactory_dsh.nn import Package

from refactory_packages.team.loop import TeamLoop

PACKAGE = Package(
    name="team",
    description="Team outer-loop strategy: a team of agents on a shared board (use: "
                "refactory optimize <pkg>/<mode> --strategy team).",
    modes=(),
    strategies=(TeamLoop,),
)
