"""``refactory-self-check``: the builder's in-session self-check command.

A thin wrapper: the script import probe (`probe_script_imports`, shared with
``design_ops._script_import_probe``), then the mode's check:

- **Package mode:** structural check (``refactory-package-check``), then the full
  package check (`package_check.check`) with the default samples: smoke,
  empty-input run, adversarial cases, input probe — the same code path and
  the same sample count as the post-stop self-check.  A failure exits non-zero
  with the same fix-up message the post-stop check would produce (``stage_says``).

- **Design mode:** ``refactory-targeted-tests`` (test selection, run with proper
  output showing test names and assertions, exit 2 when untargetable).

Installed beside ``refactory-package-check`` and ``refactory-targeted-tests``
on the builder's PATH by `clones.prepare`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

COMMAND = "refactory-self-check"
CONTEXT = "self-check.json"
#: Where the builder's shell leaves full-check requests for the run's own process
#: (`serve`), under the workspace root.
REQUESTS = "self-check-requests"
#: How long one full check may take in the run's process.
FULL_CHECK_TIMEOUT_S = 3600
#: How long the shell waits for the run's process to pick a request up.
PICKUP_TIMEOUT_S = 30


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
    the base commit (for the import probe), the run directory (for the full
    package check on one sample), the smoke settings the run was given, and the
    run's model home.

    The model home is resolved here, in the run's own process, because the
    builder's shell cannot resolve it: its ``DSH_HOME`` is the workspace's own
    empty tool home (`workspace.tool_dsh_home`) and its ``tool-env.sh`` unsets
    every ``REFACTORY_*`` variable. The full package check's smoke then starts
    DSH with the same profiles and model choice the post-stop check uses.
    """
    from refactory_dsh.dsh_profile import model_home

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
        "model_dsh_home": str(model_home()),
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
    """The full package check: ``package_check.check`` with the default samples.

    Runs exactly the same code path as the post-stop self-check: structure,
    smoke on all samples, empty-input run, adversarial cases, input probe,
    including the reach scan.  Reports failures with ``stage_says`` — the same
    message the fix-up would carry — so a builder who sees PASSED here will not
    be sent back after stop.
    """
    import os
    import shutil
    import tempfile
    import traceback

    name = str(context.get("name") or "")
    clone = Path(context["path"])
    project_str = str(context.get("project") or "")
    run_dir = Path(context.get("run_dir") or "")
    timeout_s = int(context.get("smoke_timeout_s") or 300)

    if not name:
        print(f"{COMMAND}: no package name in the context.")
        return 2
    if not project_str:
        from refactory_dsh import package_check
        ws_root = Path(context.get("workspace_root") or "")
        pc_ctx = ws_root / package_check.CONTEXT
        if pc_ctx.exists():
            pc = json.loads(pc_ctx.read_text())
            project_str = str(pc.get("project") or "")
    if not project_str:
        print(f"{COMMAND}: cannot determine the project path.")
        return 2

    started = time.monotonic()
    print(f"{COMMAND}: running the full package check "
          f"(timeout {timeout_s}s)...", flush=True)

    _tmp = tempfile.mkdtemp(prefix="refactory-self-check-")
    try:
        from refactory_dsh import package_check
        from refactory_dsh.nn.executor.context import RunContext

        os.environ["REFACTORY_PROJECT"] = project_str
        # The run's model home (`install`), so the smoke's DSH launch and model
        # choice resolve as in the post-stop check instead of from this shell's
        # empty tool home (`dsh_profile.model_home`).
        model_dsh_home = str(context.get("model_dsh_home") or "").strip()
        if model_dsh_home:
            os.environ["REFACTORY_MODEL_DSH_HOME"] = model_dsh_home
        check_dir = Path(_tmp)
        brief_src = run_dir / "brief.json" if run_dir.is_dir() else None
        if brief_src and brief_src.is_file():
            shutil.copy2(brief_src, check_dir / "brief.json")
        ctx = RunContext(
            check_dir,
            facts={"name": name, "artifact": str(clone)},
            knobs={"smoke_timeout_s": timeout_s},
            enforce_writes=False,
        )
        result = package_check.check(ctx)

        elapsed = round(time.monotonic() - started, 1)
        stage = str((result.payload or {}).get("stage") or "")
        if result.ok:
            score = (ctx.read_json("smoke.json", {}) or {}).get("score")
            print(f"\n{COMMAND}: PASSED ({elapsed}s, score {score})")
            return 0
        detail = package_check.stage_says(ctx, stage)
        print(f"\n{COMMAND}: FAILED ({elapsed}s):")
        print(f"  {detail}")
        receipt = ctx.read_json(
            package_check._RECEIPTS.get(stage, ""), {}) or {}
        stderr_tail = str(receipt.get("stderr") or "")[-2000:]
        if stderr_tail.strip():
            print(f"\nStderr:\n{stderr_tail}")
        tail = str(result.stdout or "")[-2000:]
        if tail.strip() and tail.strip() != detail.strip():
            print(f"\nOutput tail:\n{tail}")
        print(f"\n{COMMAND}: fix the above and run `{COMMAND}` again.")
        return 1
    except Exception:
        elapsed = round(time.monotonic() - started, 1)
        print(f"\n{COMMAND}: CRASHED ({elapsed}s):")
        traceback.print_exc()
        return 1
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


# ── the full check runs in the run's own process, not the builder's shell ──
#
# The full check's smoke starts DSH with a model, which needs the run's profiles, model
# choice and provider credentials. The builder's shell must need none of them: it runs
# the agent's commands, so whatever it can reach the agent can read (wave 18: builders
# chasing a missing profile read the credential store into their transcripts). The shell
# leaves a request; the run's process, which already holds the model route, runs the
# check and writes the result back.


def _package_context(root: Path) -> dict[str, Any] | None:
    try:
        context = json.loads((Path(root) / CONTEXT).read_text())
    except (OSError, ValueError):
        return None
    return context if context.get("acceptance") == "package" else None


@contextlib.contextmanager
def serve(root: Path) -> Iterator[None]:
    """Answer the builder's full-check requests while its agent works (`workspace.ask`).

    A no-op unless ``root`` (a workspace root) has the package self-check installed.
    Each request runs ``refactory-self-check --full-check-here`` in a subprocess with
    this process's environment, so the check sees the run's DSH home exactly as the
    post-stop check does.
    """
    root = Path(root)
    if _package_context(root) is None:
        yield
        return
    requests = root / REQUESTS
    requests.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            for request in sorted(requests.glob("*.request")):
                if stop.is_set():
                    break
                _answer(root, request)
            stop.wait(0.5)

    thread = threading.Thread(target=loop, name="self-check-service", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def _answer(root: Path, request: Path) -> None:
    running = request.with_suffix(".running")
    try:
        request.rename(running)
    except OSError:
        return
    context = _package_context(root) or {}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-m", "refactory_dsh.self_check_command",
             str(root / CONTEXT), "--full-check-here"],
            cwd=str(context.get("path") or root), env=dict(os.environ),
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=FULL_CHECK_TIMEOUT_S)
        result = {"code": proc.returncode, "output": (proc.stdout or "") + (proc.stderr or "")}
    except subprocess.TimeoutExpired:
        result = {"code": 1, "output": f"{COMMAND}: the full package check did not finish "
                                        f"within {FULL_CHECK_TIMEOUT_S}s."}
    except Exception as exc:  # noqa: BLE001 - reported to the builder, never raised into the run
        result = {"code": 2, "output": f"{COMMAND}: the build could not run the full package "
                                        f"check: {type(exc).__name__}: {exc}"}
    done = running.with_suffix(".result")
    partial = running.with_suffix(".partial")
    partial.write_text(json.dumps(result))
    partial.replace(done)
    running.unlink(missing_ok=True)


def _request_full_check(ws_root: Path) -> int:
    """From the builder's shell: have the run's process run the full check (`serve`)."""
    requests = Path(ws_root) / REQUESTS
    if not requests.is_dir():
        print(f"{COMMAND}: the full package check runs in the build's own process, which is "
              "not available to this shell. The structural check above passed; the build runs "
              "the full check itself after you finish.")
        return 2
    name = uuid.uuid4().hex
    request, running, done = (requests / f"{name}{suffix}"
                              for suffix in (".request", ".running", ".result"))
    partial = requests / f"{name}.partial-request"
    partial.write_text(json.dumps({"requested": time.time()}))
    partial.replace(request)
    print(f"{COMMAND}: running the full package check in the build's own process "
          f"(up to {FULL_CHECK_TIMEOUT_S // 60} min)...", flush=True)
    started = time.monotonic()
    while request.exists() and time.monotonic() - started < PICKUP_TIMEOUT_S:
        time.sleep(0.5)
    if request.exists():
        request.unlink(missing_ok=True)
        print(f"{COMMAND}: the build's own process did not pick up the full check. The "
              "structural check above passed; the build runs the full check itself after you "
              "finish.")
        return 2
    next_note = 60.0
    while not done.exists():
        if time.monotonic() - started > FULL_CHECK_TIMEOUT_S + 120:
            print(f"{COMMAND}: no result from the build's own process after "
                  f"{FULL_CHECK_TIMEOUT_S // 60} min.")
            return 2
        if time.monotonic() - started >= next_note:
            print(f"{COMMAND}: still running ({int(next_note // 60)} min)...", flush=True)
            next_note += 60.0
        time.sleep(1.0)
    result = json.loads(done.read_text())
    done.unlink(missing_ok=True)
    print(str(result.get("output") or "").rstrip())
    return int(result.get("code", 2))


def main(argv: list[str] | None = None) -> int:
    """Run the import probe, then the mode's check.

    Package mode: structural check (``refactory-package-check``), then the full
    package check (``package_check.check``) with the default samples: structure,
    smoke, empty-input, adversarial cases, input probe.  A failure exits
    non-zero with the same fix-up message the post-stop check would produce.

    Design mode: ``refactory-targeted-tests`` (test selection, run with
    proper output showing test names and assertions, exit 2 when
    untargetable).
    """
    parser = argparse.ArgumentParser(
        prog=COMMAND, description="Run the import probe, the structural check "
        "and the full package check (package mode), or the "
        "targeted tests (design mode).")
    parser.add_argument("context", help=argparse.SUPPRESS)
    # The run's own process (`serve`) runs only the full check, in its environment.
    parser.add_argument("--full-check-here", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    context = json.loads(Path(args.context).read_text())

    # The workspace root is where clones.prepare writes each command's context
    # file; the clone (context["path"]) is one level below it.
    ws_root = Path(context.get("workspace_root") or Path(args.context).parent)
    if args.full_check_here:
        from refactory_dsh import package_check
        pc_file = ws_root / package_check.CONTEXT
        pc_context = json.loads(pc_file.read_text()) if pc_file.exists() else {}
        return _run_sample({**context, "project": pc_context.get("project", "")})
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

        # Stage 3: the full package check, run by the build's own process (`serve`).
        return _request_full_check(ws_root)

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
