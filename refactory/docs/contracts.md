# Contracts: what a mode takes and gives

Every mode has a **contract card**. The card says what the mode needs from
outside, what it produces, and whether it has a score. Refactory generates the
card from the mode's code, so it always matches the code. You never write a
card yourself.

Read a card before you run a mode someone else wrote, before you put a mode in a
[chain](chains.md), or to check what create built for you.

## See a card

Name the mode as `<package>/<mode>`:

```bash
uv run refactory mode card game24/solve
```

```text
Contract for game24/solve

Takes:
  (none)

Gives:
  answer.txt (text)
  current_item.json (json)
  done.json (json)
  answer
  done
  item_scores
  numbers_str

Item:
  fields: numbers, numbers_str

Needs:
  model
  roles: solver

Scored: yes

Metrics:
  solved: maximize

Constraints:
  (none)

Objective:
  maximize solved; no limits

Version: contract 1, 42999cd3847d
```

Add `--json` for the same card as JSON, for a script or another tool:

```bash
uv run refactory mode card game24/solve --json
```

You can also point it at a package folder. It prints one card for each mode in
the package (with `--json`, a list of cards):

```bash
uv run refactory mode card refactory/refactory_packages/review_pack
```

Making a card loads the package: its `__init__.py` and each mode's `build()` run.
On Linux, a package a model wrote (one create or edit built, in this release or
an earlier one, or a delivered draft) is loaded behind the same wall that keeps
model-written code from your keys, whether you give its name or its folder
([Safe by default](getting-started.md#safe-by-default-model-written-code-is-kept-from-the-usual-key-locations)).
A card from a folder is always made behind the wall on Linux. A card by name for
a package with no `.origin.json` (one you put there yourself) loads it in your
own process, as running it would. On macOS every card loads the package in your
own process. For a package that create built, you can also read the card create
saved: `CONTRACT.md` in the package folder, or **What it takes and gives** in the
run's `delivery.md`.

A `<package>/<mode>` name is looked up in the project you stand in once you trust
it (`refactory trust <folder>`), or in the project `REFACTORY_PROJECT` names, else
in this checkout. A name that does not resolve exits with code 2 and says to run
`refactory list`.

## The fields

| Field | What it says |
|---|---|
| **takes** | Files and facts the mode needs from outside it. Each is marked required or optional, with a format when one is known. A file marked `[from item]` comes from the item being worked on. |
| **gives** | Files the mode writes (with their format) and facts it produces. A file marked `[published]` is one the mode declares as an output in its `ports()`: the result another mode or a person should use. |
| **item** | The item fields the mode reads when it runs once per item of a task. `(no data pass)` means it runs once, not per item. `undeclared` means its task does not list its item fields yet. Answer fields (the task's `grader_fields`) are never shown. |
| **needs** | What the mode requires to run: `model` (it has agent steps), `tools` and `roles` for its agents, `network` (its package sets `NETWORK = True`), `secrets` (the keys its package asks for), and `writes_outside_workdir` (it changes a repository). Empty when it needs nothing. |
| **scored** | `yes` when the mode has its own `score()`, so the outer loop can optimize it. Authoring modes such as create are not scored. |
| **metrics** | For a scored mode: what its score measures, as its task declares it. Each metric is listed with its direction (`maximize` or `minimize`) and the names of its components. `undeclared` means nothing is declared, and the outer loop refuses the mode until it is. See [Objectives](objectives.md). |
| **constraints** | The names of the constraints the task declares. An item that breaks one fails and scores 0. `(none)` when it declares none. |
| **objective** | What a run optimizes: the primary metric it maximizes, and the task's default limits on other metrics, on `time` or on `cost`. |
| **version** | The card format (`contract 1`) and a hash of everything above. Two cards with the same hash say the same thing. |

A mode that is not scored has no metrics, constraints or objective, and its card
leaves the three sections out. With `--json` they are the keys `metrics`,
`constraints` and `objective`. A card for a package behind the wall carries them too,
read there with the item fields.

For a mode create built, the inputs you pass with `--knob` (for example `target` or `bug`) are listed in its README; its contract card does not list them yet.

A *fact* is a named value a step returns (such as `answer` above). A *file* is
written in the run folder. A format comes from a file's extension (`.json`,
`.md`, `.csv`, ...) or from the media type of the mode's port for it.

To give a mode's output a format the card can show, declare it as a port:

```python
def ports(self):
    return (nn.Port("report", "report.md", media_type="text/markdown"),)
```

## Compatible and breaking changes

When a mode changes, its card changes too. Compared with the card before, a
change is one of three kinds:

- **Same**: nothing on the card changed.
- **Compatible**: anything that used the mode still works. Examples: a new
  optional input, a new output, an input that became optional, a need that went
  away, a mode that became scored, or a change to its declared metrics,
  constraints or limits that keeps the primary metric.
- **Breaking**: something that used the mode may stop working. Examples: an input
  removed or made required, a new required input, an output removed or renamed,
  a format changed, a new need (for example, it now needs the network), a
  mode that is no longer scored, or a different primary metric.

In this release the comparison exists in the library
(`refactory_dsh.nn.contract.classify`), but no command shows it for you yet, and
chains are not warned when a stage makes a breaking change. Compare the cards
yourself before you swap a stage. See [Known gaps](known-gaps.md).

## Contracts in create

Create uses the contract at two points.

1. **At the design gate.** With the design, the planner drafts what each new
   mode will take and give (`design-contract.json` in the run folder). The
   approval card shows it under **Takes and gives**. A correction you give at
   the gate updates the draft along with the design.
2. **When it checks the build.** Create generates the built package's cards and
   holds them to the draft you approved. A mode that never writes an output it
   promised, writes it without declaring it, gives it with no format or the wrong
   one, has no input it promised, or declares an output the draft does not list
   goes back to the builder with what to fix. This check makes no model call and
   runs no mode.

When create installs the package, it saves the card as `CONTRACT.md` in the
package folder and adds it to `delivery.md` under **What it takes and gives**.

## What the card does not do yet

The card describes the code; it does not police it at run time. A step can still
read or write a file its node did not declare: refactory warns about undeclared
files an agent wrote, but does not stop them. Schemas beyond a format, settings
and gates are not on the card yet. These come after this release
([Known gaps](known-gaps.md)).
