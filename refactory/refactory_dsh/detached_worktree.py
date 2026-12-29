"""A throwaway detached git worktree at one commit: add it, use it, remove it.

Shared by the commands that read one commit's files without touching the person's
checkout: the replayed verifier (`cli._replay_verifier_checkout`), the playbook's proposer
(the head side of a merged PR) and its evaluator (a PR's parent). The run's own
worktrees (`worktree`, `repo_change`, `pin`, `base_check`) and `replay_harness`'s script
keep their helpers: they set up more than a throwaway checkout.
The worktree lives in its own temporary folder, so removing it never reaches the
repository it came from. No git hook runs while it is added (`git_hooks.NO_HOOKS`: a
post-checkout hook fires on ``worktree add``), and hook managers are told not to run
(`invocations.HOOK_SUPPRESS`): adding a worktree must not run or rewrite the person's
shared git hooks.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def add(source: Path, commit: str, *, prefix: str) -> Path:
    """Add a detached worktree of *source* at *commit* in a new temporary folder.

    Returns the checkout (``<tmp>/worktree``). Raises ``subprocess.CalledProcessError``
    when git refuses (an unknown commit, not a repository); nothing is left behind then.
    """
    from refactory_dsh.git_hooks import NO_HOOKS
    from refactory_dsh.invocations import HOOK_SUPPRESS

    parent = Path(tempfile.mkdtemp(prefix=prefix))
    checkout = parent / "worktree"
    try:
        subprocess.run(["git", *NO_HOOKS, "-C", str(source), "worktree", "add", "--detach",
                        str(checkout), commit],
                       check=True, capture_output=True, timeout=60,
                       env={**os.environ, **HOOK_SUPPRESS})
    except BaseException:
        shutil.rmtree(parent, ignore_errors=True)
        raise
    return checkout


def remove(source: Path, checkout: Path) -> None:
    """Remove *checkout* from the repository it was added to, then its temporary folder."""
    try:
        subprocess.run(["git", "-C", str(source), "worktree", "remove", "--force", str(checkout)],
                       capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass
    shutil.rmtree(checkout.parent, ignore_errors=True)


@contextmanager
def detached(source: Path, commit: str, *, prefix: str = "refactory-playbook-") -> Iterator[Path]:
    """A detached worktree of *source* at *commit* for the ``with`` block, removed after."""
    checkout = add(source, commit, prefix=prefix)
    try:
        yield checkout
    finally:
        remove(source, checkout)
