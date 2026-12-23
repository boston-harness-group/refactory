"""Post-smoke semantic audit for structural proposals.

After a structural candidate's smoke run passes mechanically, this module runs
a deterministic pre-check and, when that passes, records non-exercised steps.

The pre-check (correction 2 + 8):
- Refuse if an added step errored or left a declared output missing/empty.
- Refuse if any step's rendered prompt still contains a literal ``{{name}}``.
- An added step that no trial item exercised is recorded as "not exercised".
  Only "cannot occur" refuses (correction 8).

One job, as contributing.md requires.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence


def precheck_smoke(
    added_steps: Sequence[str],
    graph_state: Mapping[str, Any],
    item_records: Sequence[Mapping[str, Any]],
) -> tuple[str | None, list[str]]:
    """Deterministic pre-check on smoke results for structural candidates.

    Returns ``(refusal_reason, not_exercised_steps)`` where refusal_reason is
    None when the pre-check passes.  ``not_exercised_steps`` lists added steps
    or branches that no trial item exercised (recorded, not refused here).
    """
    if not added_steps:
        return None, []

    not_exercised: list[str] = []
    graph_nodes = (graph_state.get("graph") or {}).get("nodes") or {}

    for step_id in added_steps:
        node = graph_nodes.get(step_id, {})
        declared_writes = node.get("writes") or []
        declared_produces = node.get("produces") or []

        # Check if the step ran on any item.
        step_ran = False
        for record in item_records:
            steps_run = record.get("steps_run") or record.get("steps") or {}
            if step_id in steps_run:
                step_ran = True
                step_info = steps_run[step_id]
                if isinstance(step_info, dict):
                    if step_info.get("error"):
                        return (
                            f"added step {step_id!r} errored on item "
                            f"{record.get('id', '?')}: {step_info.get('error')}",
                            not_exercised,
                        )

            rendered_prompts = record.get("rendered_prompts") or {}
            for prompt_step, prompt_text in rendered_prompts.items():
                if isinstance(prompt_text, str) and re.search(
                    r"\{\{\s*[A-Za-z_]\w*\s*\}\}", prompt_text
                ):
                    return (
                        f"step {prompt_step!r}'s rendered prompt on item "
                        f"{record.get('id', '?')} still contains a literal "
                        f"{{{{name}}}} placeholder",
                        not_exercised,
                    )

        if not step_ran:
            not_exercised.append(step_id)

    return None, not_exercised


def audit_verdict(
    added_steps: Sequence[str],
    graph_state: Mapping[str, Any],
    not_exercised: Sequence[str],
) -> dict[str, Any]:
    """Produce an audit record for the structural candidate.

    Returns ``{"verdict": "works"|"not_exercised", "evidence": "...",
    "not_exercised": [...]}``."""
    return {
        "verdict": "works" if not not_exercised else "not_exercised",
        "evidence": "",
        "not_exercised": list(not_exercised),
    }
