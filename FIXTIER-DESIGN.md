# Fix tier (C51) and parallel judges (C52)

Base: `create/m2-integrated-2` @ 29120dde89.

**What the m6_1130_1422 runs show:**
- Self-check fix-ups each start a fresh full builder: 3 in c1 (23.5 min) and 4 in c2 (46 min).
- The coverage rerun plus a second judge cost 7.0 min (c1) and 14.4 min (d1). Every item it chased ended as an advisory follow-up.
- A redo in d2 over broken probes (C50) cost a whole round of about 50 min.

## C52: parallel judges

**Today the overwatch depends on the QA judge in three ways:**
1. It reads `qa-judge.json`: follow-ups, and the probes the judge dismissed as brief conflicts.
2. It reads `intent-audit.json`, which the QA judge writes.
3. Its `{{correction_audit}}` is the measurement of that same map.

**New flow:** `gate_check → rerun_probes → audit_corrections → synthesize_qa → fork_judges[qa_judge→read_qa ∥ overwatch→read_overwatch] → join_judges → gate_judges`.

**How each dependency is removed:**
1. **Conflicts:** both judges get the same rule. A failing probe is cleared only if both dismissed it.
2. **The evidence map:** the overwatch writes it, as it does in the other modes.
3. **The correction audit:** it stays code but runs before the fork. It measures sites the code reviewer lists in `reviews/correction-sites.json`, only when corrections exist, so both judges keep it as evidence. **This differs from "audit in parallel"**: run in parallel, it could not feed either judge. It took 0.0 min in all four runs.

**Gates:**
- **Rereads:** the read gates reread only the judge that wrote nothing readable. The reread stays inside that judge's branch, which V16 allows.
- **`gate_judges`:**
  - keeps the structural checks (input damage, `UNAVAILABLE:`, stale reviews, late corrections);
  - merges the blocking items and unmet corrections from both judges into one send-back;
  - proceeds only when nothing blocks;
  - turns unverified coverage into follow-ups;
  - `qa_director_rerun` is deleted.

## C51: narrow fix rounds

**"Exact" is decided in code** (`fix_tier.classify`), from the structured items: judge `must_fix`, probe failures, unmet corrections, and named failing tests. A round is narrow only when all of these hold:
- every item's `where` is a file in the attempt, not a run document or a probe file;
- every item's `kind` is `defect`, `check` or `test` (`ask` and corrections are never exact);
- there are at most 5 items in at most 3 files;
- nothing is structural;
- no judge marked an item `"scope": "broad"` (a judge can only widen the round);
- the previous round was not a failed narrow round.

**No new nodes.** The same `emit`, workspace and `fork_qa` are used. Facts `fix_round`, `fix_items`, `fix_files` and `fix_base` switch the prompts with `{% if fix_round %}`.

**Session resume.** It is one change in Python, shared by both runtimes, because both dispatch through `ModelClient`.
- **DSH:** the earlier emit receipt records `runtime_session_id`. Its store `<receipt>.dsh` is keyed by the same workspace path. The fixer copies that store and passes `--session-id`.
- **claude_code:** `--resume`.
- **Codex, an adopt error, or a timeout retry:** a fresh small fixer with the same prompt.

**What each rerun reads:**

| Rerun | What it reads |
|---|---|
| Fixer | about 1.5 KB: the items, the files they name, a one-line brief, and the workspace and stop rules. No api, reference or design inlined. |
| Self-check | Tests: the current selection plus the test ids in the items. Package: structure only, since the full package check follows. |
| Full check | Unchanged and binding. |
| Reviewers | Only those that raised items, each reading its own items, its last report and `fix.diff` (`fix_base..HEAD`). The others get a one-line prompt and stop in seconds. |
| Probes | All rerun (code, under 1.1 min). |
| Judges | They confirm each item from `fix.diff`, the re-reviews and the check. Anything the fix diff breaks is must-fix. Corrections whose sites the fix diff doesn't touch keep last round's verdict. |

**Falling back.** An unconfirmed item, a failing check, or a new must-fix means the narrow round failed, and the next round is full.

**Caps.** A narrow round goes through `_send_back`, so it counts in `fix_rounds`, `review_attempts` and `attempts_used`. With the default `fix_rounds=1`, a failed narrow round becomes a draft, as a full round does today.

**Proposed: self-check fix-ups use the same short, resumed prompt.** This is the biggest cost in the measured runs. They keep their own `self_check_fixups` counter.

## Snapshots, tests, risks

**Snapshots:**
- Regenerate `default_pack-{design,create,create_smoke1800,edit,edit_smoke1800}`. C52 changes their topology; C51 changes only prompt text.
- Fast modes: no change expected; this will be verified.

**Tests:**
- **`classify` table:** each rule mutation-checked.
- **`gate_judges`:**
  - the union of items, and one send-back;
  - proceeds only when both judges proceed;
  - rereads each judge on its own;
  - unverified items become follow-ups;
  - a conflict needs both judges' dismissal;
  - a draft at the limit.
- **Counters:** a narrow round counts; narrow after a failed narrow goes full.
- **Prompts:** the fix prompt is under 2 KB; the full prompt is byte-identical to today's.
- **Resume:** the command line against a fake DSH, plus the fallback.
- **Both runtimes:** one walker run and one spine run of a stub loop that takes a narrow round.

**Risks:**
- **Large resumed context:** the emit used 5.5 M tokens over 83 calls. Fallback: a fresh fixer.
- **A regression outside the items:** guarded by the binding full check, every rerun reading the whole fix diff, and a strict "exact" rule.
- **Spine support for a reread inside a branch:** to be proven first. Fallback: the reread goes after the join.
- **Package check time:** the full package check (10–20 min) limits how fast a narrow create round can be.

## Overlap with other builders

- **L (C50):** `probe_rerun` is untouched, and probe items never take the narrow path.
- **P (codespec):** we both touch the `create.py` `review_notes` key, `CREATE_EMIT_PROMPT`, and the create and edit snapshots.
- **D (pre-gate):** we both touch `prepare_check`'s scoped selection, the package structure-only self-check, and the fix-up prompt.
