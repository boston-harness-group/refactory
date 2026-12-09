"""``refactory-self-check``: the builder's in-session self-check command.

A thin wrapper: the script import probe (`probe_script_imports`, shared with
``design_ops._script_import_probe``), then the mode's check:

- **Package mode:** the structural check (``refactory-package-check``): the package's
  files, README, graph and contracts. It never runs the mode: running the mode needs a
  model, a sandbox and case folders, which the builder's shell does not have and must
  not reach. The run runs the full package check itself, once per attempt, after the
  builder stops (`design_ops._package_self_check`).

- **Design mode:** ``refactory-targeted-tests`` (test selection, run with proper
  output showing test names and assertions, exit 2 when untargetable).

Installed beside ``refactory-package-check`` and ``refactory-targeted-tests``
on the builder's PATH by `clones.prepare`.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

COMMAND = "refactory-self-check"
CONTEXT = "self-check.json"

#: What a package builder's passing self-check says comes next: the mode runs only in
#: the run's own check, after the builder stops.
RUN_CHECKS_NEXT = ("This checked the package's structure and imports; it did not run the "
                   "mode. Test what you changed with the package's own tests. When you stop, "
                   "the run runs the mode on the brief's samples and its cases.")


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


# ── install and main ────────────────────────────────────────────────────────


def install(workdir: Path, root: Path, prepared: dict[str, Any], facts: dict[str, Any]) -> None:
    """Put `COMMAND` on the PATH of the clone that ``prepared`` describes.

    The context carries what `main` needs: the acceptance kind, the workspace
    root (where the other commands' context files live), the checkout path and
    the base commit (for the import probe).
    """
    root = Path(root)
    context: dict[str, Any] = {
        "acceptance": str(facts.get("acceptance") or "tests"),
        "workspace_root": str(root),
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
        "# then the static package check or targeted tests.\n"
        f"PYTHONDONTWRITEBYTECODE=1 exec {shlex.quote(sys.executable)} -I -m "
        f"refactory_dsh.self_check_command {shlex.quote(str(root / CONTEXT))} \"$@\"\n")
    script.chmod(0o755)
    env = prepared.setdefault("env", {})
    ambient = env.get("PATH") or ""
    if str(directory) not in ambient.split(":"):
        env["PATH"] = f"{directory}:{ambient}" if ambient else str(directory)


def main(argv: list[str] | None = None) -> int:
    """Run the import probe, then the mode's check.

    Package mode: the structural check (``refactory-package-check``). The mode itself
    runs only in the run's full package check, after the builder stops.

    Design mode: ``refactory-targeted-tests`` (test selection, run with
    proper output showing test names and assertions, exit 2 when
    untargetable).
    """
    parser = argparse.ArgumentParser(
        prog=COMMAND, description="Run the import probe, the structural check "
        "(package mode), or the "
        "targeted tests (design mode).")
    parser.add_argument("context", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    context = json.loads(Path(args.context).read_text())

    # The workspace root is where clones.prepare writes each command's context
    # file; the clone (context["path"]) is one level below it.
    ws_root = Path(context.get("workspace_root") or Path(args.context).parent)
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
        from refactory_dsh import package_check

        ctx_file = ws_root / package_check.CONTEXT
        sub_command = package_check.COMMAND

        if not ctx_file.exists():
            print(f"{COMMAND}: {sub_command}'s context ({ctx_file.name}) is missing.")
            return 2

        print(f"{COMMAND}: running {acceptance} self-check "
              f"(import probe passed; delegating to {sub_command})...", flush=True)

        code = package_check.main([str(ctx_file)])

        elapsed = round(time.monotonic() - started, 3)
        if code != 0:
            if code != 2:
                print(f"\n{COMMAND}: FAILED ({elapsed:.1f}s): fix the above and run `{COMMAND}` again.")
            return code
        print(f"{COMMAND}: PASSED ({elapsed:.1f}s). {RUN_CHECKS_NEXT}")
        return 0

    from refactory_dsh import targeted_tests

    ctx_file = ws_root / targeted_tests.CONTEXT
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
