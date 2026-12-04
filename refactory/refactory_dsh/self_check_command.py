"""``refactory-self-check``: the builder's in-session self-check command.

Runs the same checks ``prepare_check`` runs — the script import probe and
the targeted test prepass (design mode) or the full package check (package
mode) — from inside the builder's session, before it finishes. The builder
runs it, fixes what it finds, and repeats until it passes. When the builder
stops, ``prepare_check`` confirms the result: the two share one code path
(`run_checks`), so a passing in-session check passes there too.

Sealed adversarial and authored cases stay sealed: the command reports
pass/fail plus the one-line description ``prepare_check`` already shows,
never the case file's content.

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


# ── shared check logic: used by both this command and prepare_check ──────────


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


def run_checks(context: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Run the self-check: the same checks ``prepare_check`` runs.

    Returns ``(passed, detail, record)`` where ``record`` holds the check's
    metadata for the run log.

    For package mode: runs `package_check.check` (structural + smoke +
    adversarial + empty-input). Sealed cases report pass/fail and the
    one-line description; the case file is never shown.

    For design mode: runs the script import probe and the targeted test
    selection, as `refactory-targeted-tests` does.
    """
    acceptance = str(context.get("acceptance") or "tests")
    started = time.monotonic()

    if acceptance == "package":
        return _check_package(context, started)
    return _check_tests(context, started)


def _check_package(context: dict[str, Any], started: float) -> tuple[bool, str, dict[str, Any]]:
    """The package self-check: structural + smoke + adversarial + empty-input."""
    from refactory_dsh import package_check

    root = Path(context["path"])
    # Script import probe first.
    changed = _changed_files(root, context.get("base", ""))
    import_problem = probe_script_imports(root, changed)
    if import_problem is not None:
        return False, import_problem, {"stage": "import_probe", "duration_s": _elapsed(started)}

    # Run the same full package check that _package_self_check runs.
    # Build a minimal ctx for package_check.check.
    from types import SimpleNamespace
    workdir = Path(context.get("workdir") or ".")
    facts = dict(context.get("facts") or {})
    knobs = dict(context.get("knobs") or {})
    ctx = SimpleNamespace(
        workdir=workdir,
        facts=facts,
        knob=lambda name, default=None: knobs.get(name, default),
        read_json=lambda name, default=None: _read_json(workdir / name, default),
        read_text=lambda name: (workdir / name).read_text(),
        write_json=lambda name, data: (workdir / name).write_text(json.dumps(data, indent=2) + "\n"),
        write_text=lambda name, text: (workdir / name).write_text(text),
        exists=lambda name: (workdir / name).exists(),
        path=lambda name="": workdir / name if name else workdir,
        set_fact=lambda name, value: facts.__setitem__(name, value),
        append_text=lambda name, text: _append_text(workdir / name, text),
    )
    import uuid
    attempt = uuid.uuid4().hex + ".self"
    result = package_check.check(ctx, attempt=attempt)
    elapsed = _elapsed(started)
    record = {"stage": str((result.payload or {}).get("stage") or ""),
              "duration_s": elapsed, "acceptance": "package"}

    if result.ok:
        return True, "package check passed", record

    detail = str(result.stdout or "the package check failed")
    # Seal adversarial case details: show only pass/fail + one-line description.
    stage = str((result.payload or {}).get("stage") or "")
    if stage in ("adversarial", "authored"):
        detail = _seal_case_detail(detail)
    return False, detail, {**record, "stage": stage}


def _check_tests(context: dict[str, Any], started: float) -> tuple[bool, str, dict[str, Any]]:
    """The design-mode self-check: import probe + targeted tests."""
    root = Path(context["path"])
    base = str(context.get("base") or "")
    changed = _changed_files(root, base)
    record: dict[str, Any] = {"acceptance": "tests", "duration_s": 0}

    # Script import probe.
    import_problem = probe_script_imports(root, changed)
    if import_problem is not None:
        record["duration_s"] = _elapsed(started)
        return False, import_problem, {**record, "stage": "import_probe"}

    # Targeted tests: delegate to refactory-targeted-tests's selection and run.
    from refactory_dsh import targeted_tests
    tt_context = dict(context.get("targeted_tests_context") or {})
    if not tt_context:
        record["duration_s"] = _elapsed(started)
        return True, "no targeted-test context; structural checks pass", record

    touched, chosen = targeted_tests.selection(tt_context)
    check = str(tt_context.get("check") or "")
    tests = list(chosen.tests)

    if not tests:
        record["duration_s"] = _elapsed(started)
        return True, "nothing selected: no test depends on this change", {
            **record, "selection": [], "ran": []}

    from refactory_dsh.design_ops import targeted_command
    line, refusal = targeted_command(check, tests, root) if tests else ("", None)
    if refusal or not line:
        record["duration_s"] = _elapsed(started)
        return True, f"cannot target tests ({refusal}); the full check runs after you finish", {
            **record, "selection": tests, "refusal": refusal}

    code = subprocess.run(
        line, shell=True, cwd=str(root),
        capture_output=True, text=True, timeout=600,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    ).returncode
    elapsed = _elapsed(started)
    record["duration_s"] = elapsed
    record["selection"] = tests
    record["command"] = line

    if code == 0:
        return True, f"{len(tests)} targeted test(s) passed", record
    return False, f"{len(tests)} targeted test(s): exit {code}", record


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
        # Include staged and untracked.
        staged = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", "--cached"],
            capture_output=True, text=True, timeout=30, check=False).stdout
        untracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
            capture_output=True, text=True, timeout=30, check=False).stdout
        return sorted({name for name in (out + staged + untracked).splitlines() if name.strip()})
    except (subprocess.TimeoutExpired, OSError):
        return []


def _seal_case_detail(detail: str) -> str:
    """Remove case file content from adversarial/authored case failures.

    Shows pass/fail and the one-line description the send-back already gives,
    never the case file itself.
    """
    lines = detail.splitlines()
    sealed: list[str] = []
    for line in lines:
        lower = line.lower()
        if any(word in lower for word in ("case content", "input:", "expected:", "actual output")):
            continue
        sealed.append(line)
    return "\n".join(sealed) if sealed else detail


def _elapsed(started: float) -> float:
    return round(time.monotonic() - started, 3)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default if default is not None else {}


def _append_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(text)


# ── install and main ────────────────────────────────────────────────────────


def install(workdir: Path, root: Path, prepared: dict[str, Any], facts: dict[str, Any]) -> None:
    """Put `COMMAND` on the PATH of the clone that ``prepared`` describes.

    Its inputs are what `run_checks` needs: the acceptance kind, the workspace
    path, the base commit, the run directory, the check command, facts and knobs.
    """
    root = Path(root)
    acceptance = str(facts.get("acceptance") or "tests")
    context: dict[str, Any] = {
        "acceptance": acceptance,
        "path": str(prepared["path"]),
        "base": str(prepared.get("base") or ""),
        "workdir": str(workdir),
        "facts": {k: v for k, v in facts.items()
                  if isinstance(v, (str, int, float, bool, type(None)))},
        "knobs": {},
    }
    # For design mode, include the targeted-tests context.
    if acceptance != "package":
        from refactory_dsh.invocations import SELF_CHECK_RECORD
        from refactory_dsh.targeted_tests import _json, _lines
        context["targeted_tests_context"] = {
            "check": str(facts.get("check") or ""),
            "path": str(prepared["path"]),
            "base": str(prepared.get("base") or ""),
            "conflicts": list(prepared.get("conflicts") or ()),
            "deletes": bool(prepared.get("deletes", True)),
            "skip": dict(prepared.get("skip") or {}),
            "generate_owned": dict(prepared.get("generate_owned") or {}),
            "prev_record": _json(Path(workdir) / "check-record.json"),
            "earlier": _lines(Path(workdir) / SELF_CHECK_RECORD),
        }
    (root / CONTEXT).write_text(json.dumps(context, default=str))
    from refactory_dsh.targeted_tests import BIN
    directory = root / BIN
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / COMMAND
    script.write_text(
        "#!/bin/sh\n"
        "# Written by refactory (self_check_command.py): runs the same checks\n"
        "# prepare_check runs, inside the builder's session.\n"
        f"PYTHONDONTWRITEBYTECODE=1 exec {shlex.quote(sys.executable)} -I -m "
        f"refactory_dsh.self_check_command {shlex.quote(str(root / CONTEXT))} \"$@\"\n")
    script.chmod(0o755)
    env = prepared.setdefault("env", {})
    ambient = env.get("PATH") or ""
    if str(directory) not in ambient.split(":"):
        env["PATH"] = f"{directory}:{ambient}" if ambient else str(directory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=COMMAND, description="Run the same checks prepare_check runs, "
        "inside the builder's session. Fix what it finds and run again until "
        "it passes.")
    parser.add_argument("context", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    context = json.loads(Path(args.context).read_text())

    acceptance = str(context.get("acceptance") or "tests")
    print(f"{COMMAND}: running {acceptance} self-check...", flush=True)
    passed, detail, record = run_checks(context)
    duration = record.get("duration_s", 0)

    if passed:
        print(f"{COMMAND}: PASSED ({duration:.1f}s): {detail}")
        return 0

    print(f"{COMMAND}: FAILED ({duration:.1f}s):")
    for line in detail.splitlines():
        print(f"  {line}")
    print(f"\n{COMMAND}: fix the above and run `{COMMAND}` again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
