---
name: diagnose-a-failed-run
description: Find out where a failed refactory run stopped and how to recover or replay it, using the documented status and recovery commands.
---

# Diagnose a failed run

The guidance is in the docs; this skill only points at it.

1. See where the run is with `refactory status --run <id>` (the
   [command reference](../../../refactory/docs/cli.md)).
2. Read [Recover a known boundary](../../../refactory/docs/live-control.md#recover-a-known-boundary)
   to tell a live owner from one that needs recovery.
3. Replay or resume as [Replay a failed run](../../../refactory/docs/live-control.md#replay-a-failed-run)
   says.
