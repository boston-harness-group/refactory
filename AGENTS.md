<!-- CLAUDE.md imports this file; keep the guidance here. -->
# AGENTS.md

Guidance for coding agents working in this repository.

- **The outer loop searches on graph data; the code is the output.** A harness is defined
  by its code (`mode.py`: `declare()`, `build()`). Only the outer loop's edits
  (`refactory/refactory_dsh/nn/edits.py::apply`) operate on graph data, and an adopted
  winner is written back as code (`refactory/refactory_dsh/writeback.py::write_back`). An
  agent never hand-edits a state dict or a graph — not a copy, not to plan, not as a
  fallback. If the code path cannot do something, refuse with a reason or fix the root.
  ([Search on graph data, write the winner back as code](refactory/docs/code-edits.md).)
- Read [contributing.md](refactory/docs/contributing.md) first: commands, invariants,
  where each change goes, the review checklist.
- Iterate with `pnpm test:changed`; run the whole Python suite at most once before
  pushing (CI binds). Eight workers, except `--toolchain-gate`: one process.
- A new outer-loop method follows [methods.md](refactory/docs/methods.md) and reuses the
  core blocks; a duplicated helper is a review finding.
- A module has one job; a different job goes in its own module
  ([what not to do](refactory/docs/contributing.md#what-not-to-do)).
- `v1/` is legacy ([v1/AGENTS.md](v1/AGENTS.md)).
- Before changing an area, run `uv run refactory playbook query <paths> --phase <phase>`
  for its guide and lessons. A change that breaks a lesson fixes it in the same change
  (`uv run refactory playbook verify` says how). A rule your change taught that the code
  does not show goes in a lesson ([how](refactory/docs/contributing.md#add-a-lesson)).
