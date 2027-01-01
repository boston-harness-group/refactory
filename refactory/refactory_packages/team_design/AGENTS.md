# team_design (a team builds a design run's first attempt)

Area guide for `refactory/refactory_packages/team_design/`. The root
[AGENTS.md](../../../AGENTS.md), [the packs' guide](../AGENTS.md) and
[the team's guide](../team/AGENTS.md) apply too.

- The pack is `product`: it drives the `team` pack's engine over git commits
  (`git_workspace.py`, `store.py`) and a test command (`grader.py`), through the seams.
- A refusal the person can avoid goes as early as it can: at the run's start
  (`TeamDesignMode.start_refusal`), on the strategy gate's card (`gate_ops.show_team`),
  then in the op. Only what the team cannot build on is refused (no worktree, no seal).
  The team never hands the first attempt to design's builder: when the tests cannot grade
  the builds, the judge compares them (`CommandGrader.graded_by`), and when no build beats
  the starting project its best attempt is kept (`ops.deliver`). The starting project may
  be empty; nothing may assume existing code.
- Model-written code runs sealed, under the whole-step cap, through the core block
  (`refactory_dsh/sealed_command.py`); do not add another sealed runner.
- The user-facing rules live in [the operating guide](../../docs/ceo-guide.md), its
  limits in [known gaps](../../docs/known-gaps.md#team-design), and its internals in
  [architecture](../../docs/architecture.md#the-exceptions-this-package-needs).
