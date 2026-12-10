# Stability promise

This page says what stays the same through every 1.x release, and what may
change. Everything refactory has falls into one of four tiers.

## Stable

Stable items keep working through 1.x. One changes only after a deprecation
period (see [Deprecation](#deprecation)).

- **Commands:** `refactory design`, `create`, `edit`, `run`, `optimize`, `list`,
  `package …` (`list`, `verify`, `show`, `tools`, `add`, `import`, `remove`, `enable`,
  `disable`, `smoke`), `mode card`, `task from`, `task check`, `doctor` and
  `trust`.
- **Exit codes** of a run, and what its last line means:

  | code | meaning |
  |---|---|
  | 0 | the run finished: create or edit installed the package; design's pull request or branch is ready |
  | 4 | it delivered its best attempt as a draft, not installed (or a design's draft pull request) |
  | 5 | done, but unverified (`--unverified-ok` turns this into 0) |
  | any other | it did not finish |

  The run's last line always says which of these happened, and what to do next.
  See [Exit codes](cli.md#exit-codes).
- **Core flags:** `--name`, `--check`, `--target`, `--task`, `--single`,
  `--revise`, `--knob`, `--model`, `--provider`, `--approve`, `--headless` and
  `--workdir`.
- **The Python authoring core:** `Mode`, `Node`, `Graph`, `Knob` and `Package`
  from `refactory_dsh.nn`.
- **The tasks API:** `Task` and `Dataset` from `refactory_dsh.tasks`, a scorer
  function (it takes the item and a `ScorerOutput` and returns a `Verdict`), and
  TOML task cards. See [Tasks](tasks.md).
- **On-disk formats:** each is read as before, migrated, or refused with a named
  reason, as [On-disk format compatibility](compatibility.md) describes.
- **Contract cards**, version 1. See [Contracts](contracts.md).

After 0.6.0, the public import path will be `refactory`; `refactory_dsh` keeps
working.

## Advanced

Every other flag is documented and supported, but may change in a minor release.
The [command reference](cli.md) marks these flags *advanced*. A change to one is
listed in the CHANGELOG.

## Experimental

These are available to try, and may change or go away in any release:

- the browser GUI (`refactory ui`);
- the OpenShell worker backend;
- [chains](chains.md);
- edit mode;
- structural graph edits (`refactory graph-op`, and create's and edit's
  `structure_via_operators` setting).

## Internal

Everything else under `refactory_dsh.*` is internal, including the
`python -m refactory_dsh.…` entry points. Internal code may change in any release.
Use the `refactory` commands and the stable Python names above instead.

## Deprecation

Before a stable item is removed or changed:

1. it keeps working for at least one minor release, with a plain warning that
   names its replacement;
2. the CHANGELOG lists it under **Deprecated** in the release that warns, and
   under **Removed** in the release that removes it.

## Aliases

These older forms stay as documented aliases:

- `refactory ceo` runs `refactory run`;
- `refactory run "<what>" --mode create`, `--mode edit` and
  `--mode <package>/<mode>`.

Prefer `refactory create`, `refactory edit` and `refactory run <package>/<mode>`.
