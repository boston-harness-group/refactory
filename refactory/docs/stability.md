# Stability promise

This page says what stays the same from 0.6.0 until 1.0, and what may change.
1.0 will restate this list, and a stable item changes only after the deprecation
period below. Everything refactory has falls into one of four tiers.

## Stable

Stable items change only by deprecation (see [Deprecation](#deprecation)).

- **Commands:** `refactory design`, `create`, `edit`, `run`, `optimize`, `list`,
  `package …` (`list`, `verify`, `show`, `tools`, `add`, `import`, `remove`, `enable`,
  `disable`, `smoke`), `mode card`, `task from`, `task check`, `adopt`, `best`,
  `leaderboard`, `status`, `stop`, `model set`, `model show`, `doctor` and `trust`.
  The `edit` command and `--revise` are reserved names; edit's behaviour and
  results are experimental (see [Experimental](#experimental)).
- **Exit codes** of a run, and what its last line means:

  | code | meaning |
  |---|---|
  | 0 | the run finished: create installed the package; design's pull request or branch is ready |
  | 4 | it delivered its best attempt as a draft, not installed (or a design's draft pull request) |
  | 5 | done, but unverified (`--unverified-ok` turns this into 0) |
  | any other | it did not finish |

  The run's last line always says which of these happened, and what to do next.
  See [Exit codes](cli.md#exit-codes).
- **Flags:** `--name`, `--check`, `--target`, `--task`, `--single`, `--revise`,
  `--knob`, `--model`, `--provider`, `--approve`, `--headless` and `--workdir` on
  the authoring commands; `--model`, `--provider` and `--knob` on `optimize`;
  `--model` and `--provider` on `doctor`; and `--run` on `adopt`, `best`,
  `leaderboard`, `status` and `stop`.
- **The Python authoring core:** `Mode`, `Node`, `Graph`, `Knob`, `Package`,
  `RunResult`, `Verdict`, `Port`, `RUN`, `GATE` and `VERDICT` from
  `refactory_dsh.nn`; the rest of `refactory_dsh.nn.__all__` is advanced, not
  internal.
- **The tasks API:** `Task`, `Dataset`, `ScorerOutput`, `Verdict`, `answer_match`,
  `exact_match`, `numeric_close` and `ToolEnvironment` from `refactory_dsh.tasks`:
  a scorer takes the item and a `ScorerOutput` and returns a `Verdict`; task cards
  are TOML. See [Tasks](tasks.md).
- **On-disk formats:** each is read as before, migrated, or refused with a named
  reason, as [On-disk format compatibility](compatibility.md) describes.
- **Contract cards**, version 1: fields may be added within version 1, and a
  card's hash is comparable only between cards made by the same release. See
  [Contracts](contracts.md).

In a later release `refactory` becomes the preferred import name. `refactory_dsh`
stays importable for all of 1.x, and both names give the same classes. Files on
disk keep their current names and contents. The pip package name may change; the
`refactory` command will not.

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

Everything else under `refactory_dsh.*` and `refactory.*` is internal, including
the `python -m refactory_dsh.…` entry points. `design-contract.json`,
`.origin.json` and the files in a run folder are internal, other than those
[compatibility.md](compatibility.md) lists. Internal code may change in any
release. Use the `refactory` commands and the stable Python names above instead.

## Deprecation

Before a stable item is removed or changed:

1. it keeps working for at least two minor releases and at least 90 days, with a
   plain warning that names its replacement;
2. the CHANGELOG lists it under **Deprecated** in the release that warns, and
   under **Removed** in the release that removes it.

## Aliases

These older forms stay as documented aliases and follow the deprecation period
above:

- `refactory ceo` runs `refactory run`;
- `refactory run "<what>" --mode create`, `--mode edit` and
  `--mode <package>/<mode>`.

Prefer `refactory create`, `refactory edit` and `refactory run <package>/<mode>`.
