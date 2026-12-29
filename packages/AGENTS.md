# packages (the TypeScript workspace)

Area guide for `packages/`. The root [AGENTS.md](../AGENTS.md) applies too.

- A change here is tested with `pnpm test` (vitest); `pnpm test:changed` runs the Python
  suite only ([run the tests your change touches](../refactory/docs/contributing.md#run-the-tests-your-change-touches)).
- `refactory/tool-refactory/src/generated-help.ts` is produced by
  `pnpm run docs:generate`; never edit it by hand.
- Each shipped package keeps an English `README.md` and no translation side
  (`refactory/tests/test_docs_english_only.py`).
