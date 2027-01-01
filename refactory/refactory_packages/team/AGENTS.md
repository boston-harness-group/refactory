# team (the team strategy)

Area guide for `refactory/refactory_packages/team/`. The root [AGENTS.md](../../../AGENTS.md)
and [the packs' guide](../AGENTS.md) apply too.

- The pack is `core`: it never imports a product module. What needs one (git clones,
  design's build loop) goes in a product pack that names `team` in `Package.requires`,
  as `team_design` does.
- The engine reaches candidates only through the seams (`seams.py`: `Workspace`,
  `Grader`). Two implement them: `mode_state.py` (a mode state in a run) and
  `team_design` (git commits and a test command). A change to a seam changes both.
- How the pieces fit, and what adding a stage touches:
  [the team's pieces](../../docs/methods.md#the-teams-pieces) and
  [adding a stage](../../docs/methods.md#adding-a-stage-to-the-team).
- The user-facing rules live in
  [the outer loop's team section](../../docs/outer-loop.md#the-team---strategy-team);
  a change of behaviour updates it.
