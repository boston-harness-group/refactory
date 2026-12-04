"""``refactory-self-check``: the builder's in-session self-check command.

A thin wrapper around the commands ``prepare_check`` uses for each stage:
the script import probe (`probe_script_imports`, shared with
``design_ops._script_import_probe``), then the full ``package_check.check``
pipeline (package mode) or ``refactory-targeted-tests`` (design mode).

Package mode runs the SAME ``package_check.check`` function that
``prepare_check`` runs:  structural, then smoke, empty-input, adversarial
and claim at once, stopping at the first failing stage.  Receipts go to a
scratch directory keyed by the clone's tree hash, so the run directory is
never touched.  On a pass the tree hash and receipts are saved; when
``prepare_check`` later checks the same tree it reuses them instead of
re-running the smoke.

Installed beside ``refactory-package-check`` and ``refactory-targeted-tests``
on the builder's PATH by `clones.prepare`.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

COMMAND = "refactory-self-check"
CONTEXT = "self-check.json"


# ── shared: used by both this command and design_ops._script_import_probe ──


def probe_script_imports(root: Path, changed: list[str]) -> str | None:
    """Check that generated scripts import-resolve from their own directory.

    The same probe as ``design_ops._script_import_probe`` — this IS the shared
    function both call. ``root`` is the checkout; ``changed`` the files that
    changed since the base.
    """
    import ast

    for rel in changed:
        if not rel.endswith(".py"):
            continue
        script_dir = Path(rel).parent
        if script_dir == Path("."):
            continue
        basename = Path(rel).name
        if (basename.startswith("test_") or basename.endswith("_test.py")
                or "tests" in script_dir.parts or "test" in script_dir.parts):
            continue
        script_file = root / rel
        if not script_file.is_file():
            continue
        try:
            tree = ast.parse(script_file.read_text(), rel)
        except SyntaxError:
            continue
        path_fixed_at = _sys_path_modify_line(tree)
        for node in ast.iter_child_nodes(tree):
            if path_fixed_at is not None and node.lineno >= path_fixed_at:
                break
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top in sys.stdlib_module_names:
                    continue
                at_root = (root / top).is_dir() or (root / f"{top}.py").is_file()
                in_script_dir = ((root / script_dir / top).is_dir()
                                 or (root / script_dir / f"{top}.py").is_file())
                if at_root and not in_script_dir:
                    return (
                        f"{rel}:{node.lineno}: `import {name}` resolves from the "
                        f"repo root but not from {script_dir}/ — when run as "
                        f"`python {rel}`, sys.path[0] is {script_dir}/, not the "
                        f"repo root; add the repo root to sys.path explicitly "
                        f"(e.g. `sys.path.insert(0, os.path.dirname("
                        f"os.path.dirname(os.path.abspath(__file__))))`)"
                    )
    return None


def _sys_path_modify_line(tree: Any) -> int | None:
    """The first line that modifies ``sys.path``, or None."""
    import ast

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if node.attr not in ("insert", "append", "extend"):
            continue
        val = node.value
        if (isinstance(val, ast.Attribute) and val.attr == "path"
                and isinstance(val.value, ast.Name) and val.value.id == "sys"):
            return node.lineno
    return None


def _changed_files(root: Path, base: str) -> list[str]:
    """Files changed since ``base`` in ``root``'s checkout."""
    try:
        if base:
            out = subprocess.run(
                ["git", "-C", str(root), "diff", "--name-only", base],
                capture_output=True, text=True, timeout=30, check=False).stdout
        else:
            out = subprocess.run(
                ["git", "-C", str(root), "diff", "--name-only", "HEAD"],
                capture_output=True, text=True, timeout=30, check=False).stdout
        staged = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", "--cached"],
            capture_output=True, text=True, timeout=30, check=False).stdout
        untracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
            capture_output=True, text=True, timeout=30, check=False).stdout
        return sorted({name for name in (out + staged + untracked).splitlines() if name.strip()})
    except (subprocess.TimeoutExpired, OSError):
        return []


def _tree_hash(root: Path) -> str:
    """The tree hash of the WORKING COPY in ``root``, uncommitted and untracked files
    included, ``.refactory/`` and environments excluded — the same content
    ``clones.tree_of`` and the materialise/commit step hash.

    Uses a temporary index so the clone's real index and HEAD are untouched.
    The key must reflect what the self-check actually checked (the working copy),
    not what was last committed (``HEAD^{tree}``), so that a later commit of the
    same content reuses receipts, and a commit of different content does not.
    """
    from refactory_dsh import clones

    try:
        return clones.tree_of(root)
    except (ValueError, OSError):
        return ""


# ── install and main ────────────────────────────────────────────────────────


def install(workdir: Path, root: Path, prepared: dict[str, Any], facts: dict[str, Any]) -> None:
    """Put `COMMAND` on the PATH of the clone that ``prepared`` describes.

    The context carries what `main` needs: the acceptance kind, the checkout
    path (to find ``refactory-package-check``'s and ``refactory-targeted-tests``'
    context files), and the base commit (for the import probe). The other
    commands' contexts are written by their own install functions
    (`clones.prepare`).
    """
    root = Path(root)
    context: dict[str, Any] = {
        "acceptance": str(facts.get("acceptance") or "tests"),
        "path": str(prepared["path"]),
        "base": str(prepared.get("base") or ""),
    }
    (root / CONTEXT).write_text(json.dumps(context, default=str))
    from refactory_dsh.targeted_tests import BIN
    directory = root / BIN
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / COMMAND
    script.write_text(
        "#!/bin/sh\n"
        "# Written by refactory (self_check_command.py): runs the import probe,\n"
        "# then the full package check or targeted tests.\n"
        f"PYTHONDONTWRITEBYTECODE=1 exec {shlex.quote(sys.executable)} -I -m "
        f"refactory_dsh.self_check_command {shlex.quote(str(root / CONTEXT))} \"$@\"\n")
    script.chmod(0o755)
    env = prepared.setdefault("env", {})
    ambient = env.get("PATH") or ""
    if str(directory) not in ambient.split(":"):
        env["PATH"] = f"{directory}:{ambient}" if ambient else str(directory)


def _run_package_check(root: Path, started: float) -> int:
    """Run the full package check pipeline on the builder's clone."""
    from refactory_dsh import package_check

    pc_ctx_file = root / package_check.CONTEXT
    if not pc_ctx_file.exists():
        print(f"{COMMAND}: {package_check.COMMAND}'s context ({pc_ctx_file.name}) is missing.")
        return 2

    pc_context = json.loads(pc_ctx_file.read_text())
    name = str(pc_context.get("name") or "")
    if not name:
        print(f"{COMMAND}: this run names no package, so there is nothing to check.")
        return 2

    tree = _tree_hash(root)
    if not tree:
        print(f"{COMMAND}: cannot read the clone's tree hash.")
        return 2

    scratch = root / ".refactory" / "self-check" / tree
    scratch.mkdir(parents=True, exist_ok=True)

    brief = pc_context.get("brief") or {}
    (scratch / "brief.json").write_text(json.dumps(brief))

    os.environ["REFACTORY_PROJECT"] = str(pc_context["project"])

    facts: dict[str, Any] = {
        "name": name,
        "artifact": str(root),
        "revision_of": pc_context.get("revision_of") or "",
    }
    knobs = pc_context.get("knobs") or {}
    ctx = package_check.CheckContext(scratch, facts, knobs)

    attempt = f"builder-{tree[:12]}"
    try:
        result = package_check.check(ctx, attempt=attempt)
    except Exception as exc:
        elapsed = round(time.monotonic() - started, 3)
        print(f"{COMMAND}: FAILED ({elapsed:.1f}s): {type(exc).__name__}: {exc}")
        return 1

    elapsed = round(time.monotonic() - started, 3)
    stage = str((result.payload or {}).get("stage") or "")

    if result.ok:
        receipts: dict[str, Any] = {}
        for rname in package_check.REUSED_RECEIPTS:
            if ctx.exists(rname):
                receipts[rname] = ctx.read_json(rname, None)
        package_check.save_builder_pass(root, tree, attempt, receipts)
        print(f"{COMMAND}: PASSED ({elapsed:.1f}s)")
        return 0

    if stage == "structure":
        print(f"{COMMAND}: FAILED ({elapsed:.1f}s):")
        print(result.stdout)
    else:
        text = package_check.STAGE_SAYS.get(
            stage, f"the package check failed at {stage}")
        print(f"{COMMAND}: FAILED ({elapsed:.1f}s):")
        print(f"  {text}")
    print(f"\n{COMMAND}: fix the above and run `{COMMAND}` again.")
    return 1


def main(argv: list[str] | None = None) -> int:
    """Run the import probe, then delegate to the mode's existing command.

    Package mode: the full ``package_check.check`` pipeline (structural,
    smoke, empty-input, adversarial, claim) on a view built from the
    builder's clone, with the run's real settings.

    Design mode: ``refactory-targeted-tests`` (test selection, run with
    proper output showing test names and assertions, exit 2 when
    untargetable).
    """
    parser = argparse.ArgumentParser(
        prog=COMMAND, description="Run the same checks prepare_check runs, "
        "inside the builder's session. Fix what it finds and run again until "
        "it passes.")
    parser.add_argument("context", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    context = json.loads(Path(args.context).read_text())

    root = Path(context["path"])
    acceptance = str(context.get("acceptance") or "tests")
    base = str(context.get("base") or "")
    started = time.monotonic()

    # Stage 1: the import probe, shared with design_ops._script_import_probe.
    changed = _changed_files(root, base)
    import_problem = probe_script_imports(root, changed)
    if import_problem is not None:
        elapsed = round(time.monotonic() - started, 3)
        print(f"{COMMAND}: FAILED ({elapsed:.1f}s):")
        print(f"  {import_problem}")
        print(f"\n{COMMAND}: fix the above and run `{COMMAND}` again.")
        return 1

    # Stage 2: delegate to the existing check for this mode.
    if acceptance == "package":
        return _run_package_check(root, started)

    from refactory_dsh import targeted_tests

    ctx_file = root / targeted_tests.CONTEXT
    sub_command = targeted_tests.COMMAND

    if not ctx_file.exists():
        print(f"{COMMAND}: {sub_command}'s context ({ctx_file.name}) is missing.")
        return 2

    print(f"{COMMAND}: running {acceptance} self-check "
          f"(import probe passed; delegating to {sub_command})...", flush=True)

    code = targeted_tests.main([str(ctx_file)])

    elapsed = round(time.monotonic() - started, 3)
    if code == 0:
        print(f"{COMMAND}: PASSED ({elapsed:.1f}s)")
    elif code != 2:
        print(f"\n{COMMAND}: FAILED ({elapsed:.1f}s): fix the above and run `{COMMAND}` again.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
