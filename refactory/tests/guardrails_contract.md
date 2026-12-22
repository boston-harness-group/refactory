# Agent guardrails test contract

This review reference describes [`nn.guards`](../refactory_dsh/nn/guards.py) and the IDs in
[`test_guards.py`](test_guards.py) and [`test_guards_live.py`](test_guards_live.py). Guardrails
are opt-in; they do not add a node kind, change the runtime schema, or change existing modes.

## Declaration and wiring (§4.1–§4.2; R-1–R-3)

`wire_guards(graph, agent=..., then=..., guards=..., max_iterations=3)` connects an agent to
a fork, one checker per rule, a join, and a function gate. The gate proceeds to `then` or
reloops to the agent. The returned `GuardStage` identifies the generated nodes and verdict
paths. The guarded prompt shows the ordered rules under `## Guardrails (binding)` on every
visit. Each checker judges only its rule against the agent's declared reads and writes,
deduplicated in order, and inherits the agent's role, route, and timeout. An unverifiable
rule is a violation.

`Guard(rule, audit_hint="")` accepts text up to 4,096 characters per field; the rule must not
be blank. IDs and paths are deterministic. Lowercase the agent ID, replace runs outside ASCII `a-z` and `0-9` with `_`,
and trim `_` for its segment. Join lowercase ASCII alphanumeric rule tokens with `_`
within 40 characters for the verdict slug; truncate an overlong first token and use `guard` if
there are no tokens. Reserved names (`fork`, `join`, `gate`) and duplicates take numbered suffixes.

## Verdict delivery and gate decisions (§4.3–§4.4; R-4–R-8)

Each checker delivers `guards/<segment>/<slug>.json` for the current round. A prior round's
file cannot count. On the `dsh` backend, the final reply can supply an otherwise unwritten
verdict; on the other supported backends the checker must write its file. The complete
file must be one JSON object with a Boolean `violated` field. `evidence` and `fix` are
optional strings; absent or non-string values are treated as empty. Extra keys are ignored.

- If every verdict is clean, the gate proceeds. If all verdicts are readable and any is a
  violation, it reloops with the fixes, available evidence, and a pointer to the full verdict files.
- Missing verdict delivery or a checker failure stops the work before proceeding. Required
  reads prevent an absent file from reaching the gate. If the callable encounters an
  unreadable or malformed verdict, it raises `GuardVerdictError` even when other verdicts
  are valid violations. It names affected guards up to the message limit and counts any
  omitted guards.
- At most `max_iterations` reloops are allowed. A further reloop halts the run. In a data
  pass, a guard failure or exhaustion ends only that item. The stage must precede the item's
  exit step.
- The reason is bounded to 1,900 characters. Keep fixes before evidence, share budget among
  the listed guards, and report how many names were omitted when they do not fit. Full
  verdicts stay in their files. The guarded agent receives the latest reason and its rules
  again on the next visit.

## Build-time refusals (§4.5; R-9)

Refuse before altering the graph: a missing or non-agent source; a missing successor or a
successor equal to the agent; an existing source out-edge; a non-blocking agent; an empty
or invalid guard list; a canonical serialized rules payload over 64 KiB; a retry limit that
is not a positive integer (including Booleans); a knob-bound prompt; an existing binding
heading; an empty derived segment; or a generated ID collision. Rule and hint text must
be literal. The composed prompts are also rejected if template syntax can change the binding
or checker text, make it conditional, or if they contain reserved runtime markers. Ordinary
slots and balanced conditionals confined to the author's text are allowed when they leave the
guard text intact.

## Verification map (R-1–R-10)

| Tests | Expected behavior |
| --- | --- |
| T-1–T-3, T-5, T-10 | Stable stage shape, ordered rules, checker inputs, IDs and slugs, and valid lowering (UC-11). |
| T-4 | Refuse invalid fields, graph wiring, or prompt composition atomically (UC-9). |
| T-6 | Strict whole-file verdict parsing and bounded feedback; malformed or unavailable inputs win over violations (UC-5, UC-6, UC-15). |
| T-7, T-8, T-13 | Clean proceed (UC-2), violation then repair (UC-3), exhaustion (UC-4), malformed verdict (UC-5), checker or draft failure (UC-7, UC-8), and spine node-runner behavior (UC-10). |
| T-9, T-12, T-14 | Opt-in protection (UC-14), writing from non-DSH checkers (UC-13), and item-local failure (UC-16). |
| Existing mode and lowering checks | Unguarded graphs are unchanged (UC-1, R-10). |

### Live criteria (SD-14, UC-12, T-15; S-1/S-2)

T-15 is skipped by default. With `--run-integration`, install the workspace or provide
`DSH_CLI` (S-1), then verify a complete headless DSH model route and credentials (S-2).
Missing setup fails the opted-in test before launching a run. Accept one of these outcomes:

- **O1:** both guards pass on the first draft and the successor runs.
- **O2:** a violation causes one or more reloops, then both guards pass and the successor runs.
- **O3:** fail closed, either by exhausting the reloop budget with a remaining violation or
  by failing the gate on an unreadable verdict. The successor must not run.

A checker, model or transport error is not an accepted live outcome. The focused tests and
live smoke do not replace the full isolated Linux suite required before merging (G-10).
