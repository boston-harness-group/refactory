# On-disk format compatibility

Every user-facing on-disk format carries a `schema_version` field. Within a
stable series, files written by an older release keep loading.

A file whose `schema_version` is higher than the running refactory's is refused
with a message naming the file, its version and the highest version this build
reads. A missing `schema_version` is treated as 1 (every pre-versioned file
keeps working).

## User-facing formats

| Format | File | Version field | Current | Module |
|---|---|---|---|---|
| Profile | `.refactory/profiles/<name>/<n>.json` | `schema_version` | 1 | `profiles.py` |
| Task card | `*.toml` (TOML card) | `schema_version` | 1 | `tasks.py` |
| Parts manifest | `parts.json` | `schema_version` | 1 | `task.py` |
| Workers config | `refactory.workers.json` | `schema_version` | 1 | `worker_config.py` |
| Run record | `report.json` &rarr; `run_record` | `schema_version` | 1 | `loop/report.py` |

**Profile.** Older file: read as is; unknown settings are dropped in memory.
Newer file: refused. Unknown top-level fields: refused at save time.

**Task card.** Older file: read as is. Newer file: refused. Unknown keys:
one warning per key naming the key and the file; the card still loads.

**Parts manifest.** Older file (no `schema_version`): read as version 1.
Newer file: refused. The manifest carries only part id lists; unknown keys
are ignored.

**Workers config.** Older file: read as is. Newer file: refused. Unknown
routing fields: refused with a message.

**Run record.** Written once per completed run inside `report.json`. No
reader validates the version today; the field is recorded for future
readers that will need to distinguish record layouts.

## Verdict types

Three classes named `Verdict` exist; they are unrelated and intentionally
not merged.

| Class | Module | What it is | Public API |
|---|---|---|---|
| `refactory_dsh.tasks.Verdict` | `tasks.py:126` | What one item's pass was worth (frozen dataclass: `score`, `passed`, `prediction`). | Yes — the task-authoring one; exported from `refactory_dsh` and `refactory_dsh.tasks`. |
| `refactory_dsh.nn.Verdict` | `nn/executor/context.py:405` | A gate's verdict label (`str` subclass carrying a `reason`). | Yes — exported from `refactory_dsh.nn`. |
| `refactory_dsh.outerloop.Verdict` | `outerloop.py:1050` | What `ValidationGate.judge` decided about one candidate (frozen dataclass: `accepted`, `score`, `cached`, `incumbent`, `best`). | No — internal to the outer loop. |

`refactory_dsh.tasks.Verdict` is the one a Task author uses in a scorer.
`refactory_dsh.nn.Verdict` is what a gate node returns to the graph runner.
`outerloop.Verdict` is what the validation gate returns to the search loop.

## Internal formats

These are written and read only by refactory's own runtimes; external tools
should not depend on their shape.

| Format | File | Version field | Current |
|---|---|---|---|
| Mode state | state dict | `version` | 1 |
| Run state | `status.json` | `schema_version` | 1 |
| Live events | `events.jsonl`, provenance, overview | `schema_version` | 1 |
| Run history | `run.json` | `version` | 1 |
