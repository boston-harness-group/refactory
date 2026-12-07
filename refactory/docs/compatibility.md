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

## Internal formats

These are written and read only by refactory's own runtimes; external tools
should not depend on their shape.

| Format | File | Version field | Current |
|---|---|---|---|
| Mode state | state dict | `version` | 1 |
| Run state | `status.json` | `schema_version` | 1 |
| Live events | `events.jsonl`, provenance, overview | `schema_version` | 1 |
| Run history | `run.json` | `version` | 1 |
