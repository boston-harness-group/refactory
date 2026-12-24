# refactory_dsh (the core package)

Area guide for `refactory/refactory_dsh/`. The root [AGENTS.md](../../AGENTS.md) applies too.

- Every new module is classified in [data/boundary.json](data/boundary.json) as `core` or
  `product`, and core never imports product (`refactory/tests/test_boundary.py`).
- Any non-Python file here (this guide included) needs a `non_python_files` entry in
  the same file.
- A new `refactory` verb or flag needs a section in
  [the command reference](../docs/cli.md), a reviewed entry in
  [data/coverage.json](data/coverage.json), and `pnpm run docs:generate`.
- A file that says it is generated and not to be edited is regenerated, never edited by
  hand (`refactory/refactory_dsh/changed_functions.py::_GENERATED_MARK`).
- A tool that works on a repository takes an explicit root (`--root`, or the git top
  level), never `refactory/refactory_dsh/paths.py::REPO_ROOT`, which is this checkout.
- A module has one job; the big ones take small fixes only
  ([what not to do](../docs/contributing.md#what-not-to-do)).
