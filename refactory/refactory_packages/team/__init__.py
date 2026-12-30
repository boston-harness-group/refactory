"""The team method: a team of agents on a shared board, as an outer-loop strategy.

A *strategy* package, not a mode package: it declares no modes, only ``TeamLoop``
(``loop.py``), which drives any mode with an open text or code knob. The package
contributes it through ``Package.strategies``, so ``strategies.resolve("team")`` (and
``--strategy team`` on the command line) finds it by package discovery; it is not in the
library's own ``STRATEGIES`` table.

What ships now is the skeleton (akashgit/refactory#3): a gated loop over the core blocks
whose proposals come from one model call a round, and the team's shared board (#4,
``board.py``), which records every candidate and feeds the next build. The stages and the
scheduler replace that proposer (#5-#7); see ``loop.py``.

Boundary: ``core`` (``refactory_dsh/data/boundary.json``). The pack holds the team
*method* -- the outer-loop strategy and its board, and later its scheduler and engine --
and a method is a core pack, as ``gepa`` and ``skillopt`` are (``docs/methods.md``). So it
never imports a product module (``tests/test_boundary.py`` scans core packs): the
design-run op that needs product modules (``clones``, ``build_loop``, ``repo_change``)
goes in a separate product pack (#14).
"""

from refactory_dsh.nn import Package

from refactory_packages.team.loop import TeamLoop

PACKAGE = Package(
    name="team",
    description="Team outer-loop strategy: a team of agents on a shared board (skeleton).",
    modes=(),
    strategies=(TeamLoop,),
)
