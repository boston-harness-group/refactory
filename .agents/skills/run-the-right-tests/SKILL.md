---
name: run-the-right-tests
description: Choose and run the tests a change in this repository touches, without running the whole suite repeatedly.
---

# Run the right tests

The guidance is in the docs; this skill only points at it.

1. Read [Run the tests your change touches](../../../refactory/docs/contributing.md#run-the-tests-your-change-touches)
   and select with `pnpm test:changed --list`.
2. Run the selection with `pnpm test:changed`; a change under `packages/` also needs
   `pnpm test`.
3. Use [the commands](../../../refactory/docs/contributing.md#the-commands) for the whole
   suite, at most once before pushing.
