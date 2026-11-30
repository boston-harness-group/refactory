"""A protocol for what a run changed, and two implementations.

``ChangeView`` abstracts the diff, the file list and the probe checkout that
design mode's QA subgraph uses.  ``WorktreeChangeView`` wraps the git worktree
(design mode); ``StagedChangeView`` wraps the staging directory's
``package-diff.json`` and ``source-snapshot.json`` (create/edit mode).

These are public reusable blocks, alongside ``wire_reviews``
(``authoring_evidence``) and ``wire_judged_qa`` (``design``).  A mode that
builds its own QA subgraph passes one of these views to the ops that inspect
the change.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from refactory_dsh.create_ops import SOURCE_BASELINE, _baseline_root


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


# ---------------------------------------------------------------------------
# StagedChangeView — create / edit mode (not wired yet)
# ---------------------------------------------------------------------------


class StagedChangeView:
    """Wraps the staging directory for create/edit mode.

    The real layout (``create_ops.py``) is:

    - ``<run_dir>/staging/package-diff.json`` — structured diff
    - ``<run_dir>/staging/source-snapshot.json`` — text of each source file
      (``None`` for binary/unreadable)
    - ``<package_root>`` — the staged package
      (``<run_dir>/.factory-staging/.factory/packages/<name>``)
    - ``<package_root>/../../../source-baseline`` — untouched copy of the source

    Create mode does not use the change view yet — this implementation exists
    so that a future change can wire it in. Nothing writes this layout any more: it was
    create's old build tail, deleted when create moved onto design's build loop, which
    builds the package in a scratch repository (`package_delivery`).
    """

    def __init__(self, run_dir: Path, package_root: Path) -> None:
        self._run_dir = Path(run_dir)
        self._package_root = Path(package_root)
        self._diff_cache: dict[str, Any] | None = None
        self._snapshot_cache: dict[str, str | None] | None = None

    # -- lazy loaders -------------------------------------------------------

    def _load_diff(self) -> dict[str, Any]:
        if self._diff_cache is None:
            path = self._run_dir / "staging" / "package-diff.json"
            if path.is_file():
                self._diff_cache = json.loads(path.read_text())
            else:
                self._diff_cache = {}
        return self._diff_cache

    def _load_snapshot(self) -> dict[str, str | None]:
        if self._snapshot_cache is None:
            path = self._run_dir / "staging" / "source-snapshot.json"
            if path.is_file():
                self._snapshot_cache = json.loads(path.read_text())
            else:
                self._snapshot_cache = {}
        return self._snapshot_cache

    # -- protocol -----------------------------------------------------------

    def diff_stat(self, ctx: Any) -> str:
        diff = self._load_diff()
        if not diff:
            return "no staging diff recorded"
        changes = diff.get("changes") or []
        if not isinstance(changes, list):
            return "0 files changed"
        counts: dict[str, int] = {}
        for entry in changes:
            if not isinstance(entry, dict):
                continue
            kind = entry.get("kind", "modified")
            counts[kind] = counts.get(kind, 0) + 1
        total = sum(counts.values())
        parts = [f"{total} files changed"]
        for kind in ("added", "modified", "deleted"):
            if kind in counts:
                parts.append(f"{counts[kind]} {kind}")
        return parts[0] + (" (" + ", ".join(parts[1:]) + ")" if len(parts) > 1 else "")

    def diff_text(self, ctx: Any) -> str:
        diff = self._load_diff()
        return diff.get("diff", "")

    def files(self, workdir: Path) -> Any:
        return None

    def base_files(self, repo: Path, base: str) -> list[str]:
        return list(self._load_snapshot().keys())

    def checkout_for_probes(
        self, workdir: Path, root: Path, label: str, *, facts: dict[str, Any], **kw: Any,
    ) -> dict[str, Any]:
        scratch = root / label
        if scratch.exists():
            shutil.rmtree(scratch)
        shutil.copytree(self._package_root, scratch, symlinks=True)
        return {"path": str(scratch)}

    def revert(self, ctx: Any, site: str) -> None:
        """Revert *site* to its baseline content.

        Uses the on-disk baseline (``source-baseline``, three levels above the
        package root via ``create_ops._baseline_root``), not the snapshot JSON,
        because the snapshot stores ``None`` for binary/unreadable files and
        cannot restore them.  A file present in the staged package but absent
        from the baseline (i.e. the run added it) is removed.
        """
        pkg_root = self._package_root.resolve()
        baseline = _baseline_root(self._package_root).resolve()
        # Check containment via the parent (which is a real directory) so a
        # symlink's target does not defeat the traversal guard.
        target = pkg_root / site
        parent_resolved = target.parent.resolve(strict=False)
        if not (parent_resolved / target.name).parent.is_relative_to(pkg_root):
            raise ValueError(f"site {site!r} resolves outside the package root")
        target = parent_resolved / target.name
        if target.is_dir() and not target.is_symlink():
            raise ValueError(f"site {site!r} is a directory, not a file")
        baseline_file = baseline / site
        if baseline_file.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                target.unlink()
            shutil.copy2(baseline_file, target)
        elif target.exists() or target.is_symlink():
            target.unlink()
