"""A clone builder's attempt stays in its working tree, where the run collects it.

An agent that works in a prepared clone (`workspace.py`, ``kind: clone``) answers with the
clone's working tree: `workspace.collect` takes its diff from the base when the session
ends. A builder that stashed its attempt to rerun the tests on the base (``git stash -u &&
uv run pytest ...; git stash pop``) left the clone with no change while the tests ran: a
session stopped then (its inactivity limit, a stop) leaves an empty diff and the attempt in
``stash@{0}``. The briefing already asks for no revert-and-rerun proofs
(`fix_tier.TEST_SCOPE`); the self-check, the full check and test guardedness compare with
the base afterwards. Two pieces keep the attempt where the run looks for it:

- **The guard** (`attempt_guard_plugin.mjs`, inserted by `workers.write_patch` through
  `plugin_row` for such a session on the dsh backend): a shell command that would set the
  working tree aside or replace it wholesale -- a ``git stash`` that saves, a checkout of
  another ref, ``git reset --hard``, restoring the whole tree -- is refused before it runs,
  with the reason. Reads (``git diff``, ``git status``, ``git stash list``) and restoring a
  named file run as before.
- **The backstop** (`stash_refusal`, asked by `workspace.collect` before it takes the
  diff): a clone that holds stash entries is not collected, because the attempt may be in
  them. Its collection is refused with the reason, as a change the emission cannot carry is
  (`workspace.refusal_for`): nothing of it is applied, the clone stays as the agent left it
  (the run's head did not move, so the next dispatch keeps it, stash and all), and the
  builder is sent back told how to put the work back. Restoring the stash here instead
  would be a repair the next session could not attribute, and could conflict with what the
  session changed after the stash. A clone is made with its own refs (`clones.clone_shared`),
  so its stash holds only what agents of this run put there.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from refactory_dsh import clone_git

#: The DSH plugin that refuses the commands, and the id its patch row inserts it under.
PLUGIN = Path(__file__).with_name("attempt_guard_plugin.mjs")
PLUGIN_ID = "refactory-attempt-guard"

#: How many stash entries a refusal names; the rest are counted.
NAMED = 3


def plugin_row(workspace: Path) -> dict[str, Any]:
    """The patch row that inserts the guard for a session working in the clone ``workspace``."""
    return {"insert": [{"id": PLUGIN_ID, "name": str(PLUGIN), "config": {"workspace": str(workspace)}}]}


def stash_entries(repo: Path) -> list[str]:
    """``repo``'s stash entries as ``git stash list`` prints them, newest first; [] for none.

    Raises ValueError when git cannot list them: a clone whose stash cannot be read is not
    known to hold its attempt in its working tree. Git runs as on every clone after its
    agent's session (`clone_git`): the agent could write the clone's git directory."""
    try:
        result = clone_git.run(repo, "stash", "list", timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"git stash list could not run in {repo}: {error}") from error
    except ValueError as error:
        raise ValueError(f"git stash list failed in {repo}: {error}") from error
    if result.returncode != 0:
        raise ValueError(f"git stash list failed in {repo}: "
                         f"{result.stderr.decode(errors='replace').strip()}")
    return [line for line in result.stdout.decode(errors="replace").splitlines() if line.strip()]


def stash_refusal(repo: Path) -> str:
    """Why the clone ``repo``'s diff is not collected while it holds stash entries; "" when
    it holds none."""
    entries = stash_entries(repo)
    if not entries:
        return ""
    named = "; ".join(entries[:NAMED]) + (f"; and {len(entries) - NAMED} more" if len(entries) > NAMED else "")
    count = "1 stash entry" if len(entries) == 1 else f"{len(entries)} stash entries"
    return (f"your workspace holds {count} ({named}), which may hold your attempt, so nothing of it "
            "was applied: the run collects only the working tree. Put the work back with "
            "`git stash pop` (or `git stash drop` an entry your working tree already holds), "
            "then stop; the run's check compares with the base itself")
