"""``refactory-self-check``: the builder's in-session self-check command.

A thin wrapper: the script import probe (`probe_script_imports`, shared with
``design_ops._script_import_probe``), then the mode's static check:

- **Package mode:** ``refactory-package-check`` (structural check: files, README,
  graph, contracts — no model, no sandbox).  ``--run`` also runs the mode on ONE
  of the brief's samples in a sandbox, using the same code path as the post-stop
  self-check (`package_check.check` / `sandbox.smoke`), so the builder sees an op
  crash or a confinement violation before it stops.  The post-stop self-check
  still runs all samples, the empty input, the adversarial cases and the probes;
  this only moves one sample's run earlier.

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
    root (where the other commands' context files live), the checkout path,
    the base commit (for the import probe), the run directory (for ``--run``:
    the smoke on one sample, using the same code path as the post-stop check),
    and the smoke settings the run was given.
    """
    root = Path(root)
    context: dict[str, Any] = {
        "acceptance": str(facts.get("acceptance") or "tests"),
        "workspace_root": str(root),
        "path": str(prepared["path"]),
        "base": str(prepared.get("base") or ""),
        "run_dir": str(Path(workdir).resolve()),
        "name": str(facts.get("name") or ""),
        "smoke_timeout_s": int(facts.get("smoke_timeout_s")
                               or facts.get("self_check_timeout_s") or 300),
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


def _run_sample(context: dict[str, Any]) -> int:
    """Run the package on ONE sample in a sandbox: the same code path as the
    post-stop self-check (`package_check.check` → `sandbox.smoke`), restricted
    to one sample, so the builder sees a crash or confinement violation before
    it stops.

    Uses the run's inactivity timeout (``smoke_timeout_s`` in the context,
    defaulting to the ``self_check_timeout_s`` knob, 300 s), the same model
    route, and the same confinement the post-stop check uses.
    """
    import os
    import traceback
    import uuid

    name = str(context.get("name") or "")
    clone = Path(context["path"])
    project_str = str(context.get("project") or "")
    run_dir = Path(context.get("run_dir") or "")
    timeout_s = int(context.get("smoke_timeout_s") or 300)

    if not name:
        print(f"{COMMAND} --run: no package name in the context.")
        return 2
    if not project_str:
        # Fall back to the package-check context for the project path.
        from refactory_dsh import package_check
        ws_root = Path(context.get("workspace_root") or "")
        pc_ctx = ws_root / package_check.CONTEXT
        if pc_ctx.exists():
            pc = json.loads(pc_ctx.read_text())
            project_str = str(pc.get("project") or "")
    if not project_str:
        print(f"{COMMAND} --run: cannot determine the project path.")
        return 2

    started = time.monotonic()
    print(f"{COMMAND} --run: running {name} on one sample in a sandbox "
          f"(inactivity timeout {timeout_s}s)...", flush=True)

    try:
        from refactory_dsh import package_check, registry, sandbox
        from refactory_dsh.model import DshModelClient
        from refactory_dsh.workspace import OWN

        os.environ["REFACTORY_PROJECT"] = project_str
        project = Path(project_str)
        view_dir = clone / OWN / "self-check-run" / "view"
        view = package_check.build_view(view_dir, name, project=project,
                                        source=clone)
        from refactory_dsh import package_env
        package_env.ensure(registry.workspace_root(view) / name)
        described = sandbox.describe_package(name, project=view)
        if not described.ok or not described.payload.get("ids"):
            print(f"{COMMAND} --run: FAILED: the package could not be loaded: "
                  f"{described.problem()}")
            return 1

        identifier = str(described.payload["ids"][0])
        # The brief's samples, from the run directory when available.
        samples: dict[str, str] = {}
        brief_path = run_dir / "brief.json" if run_dir.is_dir() else None
        if brief_path and brief_path.exists():
            brief = json.loads(brief_path.read_text())
            raw = brief.get("samples")
            if isinstance(raw, dict):
                samples = {str(k): str(v) for k, v in raw.items()}

        # The model context from the credential store (the same route the
        # post-stop check uses).
        model_context = DshModelClient().context()

        # Whether the mode has agent nodes (needs a model).
        try:
            with registry.LOAD_LOCK:
                package = registry.load(name, view)
                mode = package.modes[0]()
                has_agents = any(node.kind == "agent"
                                for node in mode.build().nodes.values())
        except Exception:
            has_agents = False

        workdir = clone / OWN / "self-check-run" / uuid.uuid4().hex
        workdir.mkdir(parents=True, exist_ok=True)

        from refactory_dsh import run_confine
        run_confine.mark(workdir, package=name, by=run_confine.SMOKE,
                         allow=(str(view),) if run_confine.in_a_run(view) else (),
                         network=run_confine.declares_network(
                             registry.workspace_root(view) / name))

        result = sandbox.smoke(
            identifier, workdir, project=view, model=has_agents,
            knobs=samples or None, model_context=model_context,
            timeout_s=timeout_s,
        )
        elapsed = round(time.monotonic() - started, 1)
        if result.ok:
            score = result.payload.get("score")
            print(f"\n{COMMAND} --run: PASSED ({elapsed}s, score {score})")
            return 0
        error = result.problem() or str(result.payload.get("error") or "")
        tail = str(result.stdout or "")[-2000:]
        print(f"\n{COMMAND} --run: FAILED ({elapsed}s):")
        print(f"  {error}")
        if tail.strip():
            print(f"\nOutput tail:\n{tail}")
        print(f"\n{COMMAND} --run: fix the above and run `{COMMAND} --run` again.")
        return 1
    except Exception:
        elapsed = round(time.monotonic() - started, 1)
        print(f"\n{COMMAND} --run: CRASHED ({elapsed}s):")
        traceback.print_exc()
        return 1


def main(argv: list[str] | None = None) -> int:
    """Run the import probe, then delegate to the mode's existing command.

    Package mode: ``refactory-package-check`` (structural check: files, README,
    graph, contracts — fast, no model).  ``--run`` also runs the mode on ONE of
    the brief's samples in a sandbox, the same code path as the post-stop check,
    so the builder sees a crash before it stops.

    Design mode: ``refactory-targeted-tests`` (test selection, run with
    proper output showing test names and assertions, exit 2 when
    untargetable).
    """
    parser = argparse.ArgumentParser(
        prog=COMMAND, description="Run the import probe and the static package "
        "check (package mode) or the targeted tests (design mode). --run also "
        "runs the mode on one sample in a sandbox.")
    parser.add_argument("context", help=argparse.SUPPRESS)
    parser.add_argument("--run", action="store_true", dest="run_sample",
                        help="(package mode) also run the mode on one of the "
                        "brief's samples in a sandbox, using the same code path "
                        "as the post-stop self-check")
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
        if code == 0:
            print(f"{COMMAND}: PASSED ({elapsed:.1f}s)")
        elif code != 2:
            print(f"\n{COMMAND}: FAILED ({elapsed:.1f}s): fix the above and run `{COMMAND}` again.")
            return code

        # Stage 3 (--run): run the mode on one sample in a sandbox.
        if args.run_sample and code == 0:
            # Merge the package-check context (which has the project path) into
            # the self-check context for _run_sample.
            pc_context = json.loads(ctx_file.read_text()) if ctx_file.exists() else {}
            merged = {**context, "project": pc_context.get("project", "")}
            return _run_sample(merged)
        return code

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
