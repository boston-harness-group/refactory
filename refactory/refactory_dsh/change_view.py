"""A protocol for what a run changed, and its implementation.

``ChangeView`` abstracts the diff, the file list and the probe checkout that
design mode's QA subgraph uses.  ``WorktreeChangeView`` wraps the git worktree
(design mode).

These are public reusable blocks, alongside ``wire_reviews``
(``authoring_evidence``) and ``wire_judged_qa`` (``design``).  A mode that
builds its own QA subgraph passes one of these views to the ops that inspect
the change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ChangeView(Protocol):
    """What a run changed, as the QA ops see it."""

    def diff_stat(self, ctx: Any) -> str:
        """A ``git diff --stat``-style summary of the change."""
        ...

    def diff_text(self, ctx: Any) -> str:
        """The full diff text (``changes.diff`` or the staging diff)."""
        ...

    def files(self, workdir: Path) -> Any:
        """The worktree record, or ``None`` when there is none."""
        ...

    def base_files(self, repo: Path, base: str) -> list[str]:
        """The file names at the base commit."""
        ...

    def checkout_for_probes(
        self, workdir: Path, root: Path, label: str, *, facts: dict[str, Any], **kw: Any,
    ) -> dict[str, Any]:
        """Prepare a checkout the probe runner can use."""
        ...

    def revert(self, ctx: Any, site: str) -> None:
        """Revert a single site to its base content.

        The site contract differs between views:

        - **Staged view** (create/edit mode): ``site`` is a file path relative
          to the package root (e.g. ``"main.py"``).  Revert is permanent: the
          file on disk is overwritten from the baseline or removed.
        - **Worktree view** (design mode): ``site`` is ``path:start-end``
          (line range inside a file).  Revert restores the original lines and
          is applied by ``compute_site_reverts`` in ``base_check.py``.
          ``WorktreeChangeView.revert`` raises ``NotImplementedError`` today
          because ``compute_site_reverts`` has no single-site entry point.
        """
        ...


# ---------------------------------------------------------------------------
# WorktreeChangeView — design mode
# ---------------------------------------------------------------------------


class WorktreeChangeView:
    """Wraps the git worktree that design mode works in.

    ``diff_stat`` and ``diff_text`` delegate to ``worktree.recorded`` /
    ``worktree.git`` and ``ctx.read_text("changes.diff")``; ``files`` to
    ``worktree.recorded``; ``base_files`` to ``probe_rerun._base_files``;
    ``checkout_for_probes`` to ``clones._prepare``.
    """

    def diff_stat(self, ctx: Any) -> str:
        from refactory_dsh import worktree

        found = worktree.recorded(ctx.workdir)
        if found is None:
            files = ctx.facts.get("files") or []
            return "\n".join(str(name) for name in files) if isinstance(files, list) else str(files)
        try:
            return worktree.git(Path(found.path), "diff", "--stat", found.base, "HEAD").strip("\n")
        except Exception as exc:
            return f"(the diff stat could not be computed: {exc})"

    def diff_text(self, ctx: Any) -> str:
        return ctx.read_text("changes.diff") if ctx.exists("changes.diff") else ""

    def files(self, workdir: Path) -> Any:
        from refactory_dsh import worktree

        return worktree.recorded(workdir)

    def base_files(self, repo: Path, base: str) -> list[str]:
        from refactory_dsh.probe_rerun import _base_files

        return _base_files(repo, base)

    def checkout_for_probes(
        self, workdir: Path, root: Path, label: str, *, facts: dict[str, Any], **kw: Any,
    ) -> dict[str, Any]:
        from refactory_dsh import clones

        return clones._prepare(workdir, root, label, facts=facts, **kw)

    def revert(self, ctx: Any, site: str) -> None:
        raise NotImplementedError(
            "WorktreeChangeView.revert: compute_site_reverts has no single-site "
            "entry point; listed as an open item"
        )

