#!/usr/bin/env python3
"""Is this outer-loop run clean? Exit 0 only when nothing from outside the run can affect it.

    clean_run_check.py --config <run>/config.json --root <folder of the whole run>
        --project <project> --original PKG/MODE --checkout <code> --commit <sha>
        [--settings <root>/settings.json]

--root holds every round, tuning and scoring of ONE run. Checked on the config the run
really wrote, not on the command that was meant, and in the environment the search ran
in (the driver, ``clean_run.py``, runs this with the search's own environment).

What is checked, each a way something from outside the run could reach a proposer, a
tuner or a score:

- the config, the project, the run folder and the parts manifest are under the root;
- no memory of another run: ``memory_from`` inside the root, no global memory, no prior
  runs, no saved scores of another run; the homes refactory keeps memory, registries and
  model scratch in (`ENV_INSIDE`) are set and under the root;
- test is not scored by a search;
- the start is the original mode, or was adopted by this run, all the way back, and its
  package is in the frozen checkout or under the root;
- train, val and test share no item and none is empty;
- the code is the frozen commit with no uncommitted change, no untracked code file, and
  is the code this process imports;
- no model route loads Claude Code settings, and Claude Code holds no memory folder
  for a folder of this run;
- no worker setting came from the environment, a project file or a stored choice;
- with ``--settings`` (the run's frozen settings): the search ran from the profile the
  run froze for its kind, unchanged, overriding nothing but its seed and ``memory_from``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

#: Environment names that must be set, to a path under the run's root.
ENV_INSIDE = ("REFACTORY_HOME", "REFACTORY_MEMORY_HOME", "REFACTORY_MODEL_SCRATCH",
              "REFACTORY_PROJECTS_DIR", "REFACTORY_PROJECT")
#: The other ``REFACTORY_*`` names a search may inherit: how its workers are reached and
#: confined, never what they are told. Any name beside these and `ENV_INSIDE` is a way in
#: (a worker context, a budget ledger, a workdir, an intent, knob values, a tool policy).
ENV_KEPT = ("REFACTORY_MODEL_DSH_HOME", "REFACTORY_WORKSPACE_SANDBOX", "REFACTORY_AGENT_SHELL",
            "REFACTORY_CLAUDE_EXECUTABLE")
#: What a search may override of its frozen profile.
OVERRIDES = frozenset({"seed", "strategy_option"})
#: Where a worker setting may come from (``resolved_profile.worker_configuration``).
SETTING_ORIGINS = frozenset({"default", "selected-profile"})
#: Untracked files of these kinds in the checkout are code the commit does not name.
CODE_SUFFIXES = (".py", ".pth", ".mjs", ".cjs", ".js", ".ts", ".mts", ".sh", ".patch")


def imported_from() -> Path:
    """Where this process imports ``refactory_dsh`` from."""
    import refactory_dsh

    return Path(refactory_dsh.__file__).resolve().parent


def package_place(mode: str, project: Path) -> Path | None:
    """The folder of the package ``mode`` names, as a search in ``project`` finds it."""
    from refactory_dsh import registry

    return registry.where(mode.split("/")[0], project)


def claude_config_dir(environ: Mapping[str, str]) -> Path:
    return Path(environ.get("CLAUDE_CONFIG_DIR") or Path(environ.get("HOME") or Path.home()) / ".claude")


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def problems(config: Path, root: Path, project: Path, original: str, checkout: Path,
             commit: str, settings: Path | None = None,
             environ: Mapping[str, str] | None = None) -> list[str]:
    """Every reason the search that wrote ``config`` is not clean; empty when it is."""
    environ = os.environ if environ is None else environ
    root, bad = Path(root).resolve(), []
    c = json.loads(Path(config).read_text())

    def inside(path: Any) -> bool:
        resolved = Path(path).resolve()
        return resolved == root or root in resolved.parents

    if not inside(config):
        bad.append(f"config {config} is not under the run's root {root}")
    if not inside(project):
        bad.append(f"the project {project} is not under the run's root")
    if c.get("runs_root") and not inside(c["runs_root"]):
        bad.append(f"the search's folder is not under the run's root: {c['runs_root']}")
    memory = str((c.get("strategy_options") or {}).get("memory_from") or "")
    for path in filter(None, (s.strip() for s in memory.split(","))):
        if not inside(path):
            bad.append(f"memory_from names another run: {path}")
    if c.get("memory_global_root"):
        bad.append(f"memory_global_root is set: {c['memory_global_root']}")
    if c.get("prior_runs", 3) != 0:
        bad.append(f"prior_runs is {c.get('prior_runs', 'unset (default 3)')}, not 0")
    if c.get("seed_results") and not inside(c["seed_results"]):
        bad.append(f"saved scores of another run: {c['seed_results']}")
    if c.get("final_test"):
        bad.append("final_test is on: test is scored once, after the last round")
    for name in ENV_INSIDE:
        if not environ.get(name):
            bad.append(f"{name} is not set: its default is outside the run's root")
        elif not inside(environ[name]):
            bad.append(f"{name} is outside the run's root: {environ[name]}")
    for name in sorted(environ):
        if name.startswith("REFACTORY_") and name not in (*ENV_INSIDE, *ENV_KEPT):
            bad.append(f"{name} is set: it hands the search state from outside the run")
    resolved = c.get("resolved_profile") or {}
    workers = (resolved.get("worker_configuration") or {}).get("provenance") or {}
    if (workers.get("file") or {}).get("loaded"):
        bad.append(f"worker settings were read from {workers['file'].get('path')}")
    for field, origin in sorted((workers.get("fields") or {}).items()):
        if origin not in SETTING_ORIGINS:
            bad.append(f"the worker setting {field} came from {origin}, not from the profile")
    routes = [("the run", c), *((f"route {kind} {name}", route)
                                for kind in ("role_routes", "node_routes")
                                for name, route in (c.get(kind) or {}).items()
                                if isinstance(route, Mapping))]
    for where, route in routes:
        if str(route.get("setting_sources") or "none") != "none":
            bad.append(f"{where} loads Claude Code settings: {route['setting_sources']}")
    held = claude_config_dir(environ) / "projects"
    for folder in sorted(held.glob(f"{claude_slug(root)}*")) if held.is_dir() else ():
        if (of_this_root(folder.name, root) and not sessions_elsewhere(folder, root)
                and (folder / "memory").is_dir() and any((folder / "memory").iterdir())):
            bad.append(f"Claude Code holds a memory folder for a folder of this run: {folder.name}")

    mode, seen = c["mode"], set()
    while mode != original:           # an adopted start must come from this run, all the way back
        record = Path(project) / ".factory" / "packages" / mode.split("/")[0] / ".adopted.json"
        if mode in seen or not record.is_file():
            bad.append(f"start {mode} is not {original} and has no adoption record")
            break
        seen.add(mode)
        r = json.loads(record.read_text())
        if not inside(r["run"]):
            bad.append(f"start {mode} was made by another run: {r['run']}")
            break
        mode = r["adopted_from"]
    checkout = Path(checkout).resolve()
    for name in {c["mode"], original}:
        place = package_place(name, Path(project))
        if place is None:
            bad.append(f"the package of {name} is not found")
        elif not inside(place) and checkout not in Path(place).resolve().parents:
            bad.append(f"the package of {name} is neither in the frozen checkout nor under "
                       f"the run's root: {place}")

    manifest = c.get("parts_manifest")
    if manifest and not inside(manifest):
        bad.append(f"the parts manifest is not under the run's root: {manifest}")
    parts = json.loads(Path(manifest).read_text()) if manifest and Path(manifest).is_file() else {}
    sets = {k: set(map(str, parts.get(k) or ())) for k in ("train", "val", "test")}
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[x] & sets[y]:
            bad.append(f"{x} and {y} share {len(sets[x] & sets[y])} items")
    if not all(sets.values()):
        bad.append(f"empty part: { {k: len(v) for k, v in sets.items()} }")

    bad += code_problems(checkout, commit)

    if settings is not None:
        frozen = json.loads(Path(settings).read_text())
        kind = "propose" if c.get("strategy") == "structure_step" else "tune"
        profile = (frozen.get("profiles") or {}).get(kind) or {}
        used = resolved.get("profile") or {}
        if (used.get("name"), used.get("version")) != (profile.get("name"), profile.get("version")):
            bad.append(f"the search ran from profile {used.get('name')} version "
                       f"{used.get('version')}, not the {kind} profile the run froze")
        stored = (Path(project) / ".factory" / "profiles" / str(profile.get("name"))
                  / f"{profile.get('version')}.json")
        if not stored.is_file() or file_hash(stored) != profile.get("hash"):
            bad.append(f"the {kind} profile is not the one the run froze: {stored}")
        overrides = resolved.get("overrides") or {}
        extra = sorted(set(overrides) - OVERRIDES) + sorted(
            str(pair) for pair in overrides.get("strategy_option") or ()
            if not str(pair).startswith("memory_from="))
        if extra:
            bad.append(f"the search overrode its frozen profile: {', '.join(extra)}")
        models = frozen.get("models") or {}
        for role, said, runs in (("steps", models.get("steps"), role_model(c, None)), (
                "proposer" if kind == "propose" else "tuner",
                models.get("proposer" if kind == "propose" else "tuner"),
                role_model(c, "optimizer"))):
            if runs != said:
                bad.append(f"the {role} ran on the model {runs}, not the frozen {said}")
        proposer = (frozen.get("proposers") or {}).get(kind)
        runs = {"name": c.get("optimizer"), "options": c.get("optimizer_options") or {}}
        if proposer is not None and runs != proposer:
            bad.append(f"the {kind} search ran with the proposer {runs['name']} "
                       f"({json.dumps(runs['options'], sort_keys=True)}), not the frozen "
                       f"{proposer.get('name')} ({json.dumps(proposer.get('options'), sort_keys=True)})")
        analysts = (frozen.get("analysts") or {}).get(kind)
        if analysts is not None and bool(c.get("analysts")) != analysts:
            bad.append(f"the {kind} search ran with analysts "
                       f"{'on' if c.get('analysts') else 'off'}, not as the run froze them")
        efforts = frozen.get("efforts")
        for role, runs in (("steps", role_effort(c, None)), (
                "proposer" if kind == "propose" else "tuner", role_effort(c, "optimizer"))):
            if efforts is not None and runs != efforts.get(role):
                bad.append(f"the {role} ran on the effort {runs or 'unset'}, not the frozen "
                           f"{efforts.get(role) or 'unset'}")
    return bad


def unsealed_tool_steps(state: Mapping[str, Any]) -> list[str]:
    """The agent steps of a pipeline that can act outside a sealed workspace: neither
    sealed (`workspace.is_sealed`) nor under a tool policy that leaves its model nothing
    that outlives the session (`tool_policy.no_effect`). Such a step works in the run's
    folder with the product's own tools and loads the agent guidance of the DSH home and
    of the folders above it (`workers.py`, "a task step sees its task"): a way in."""
    from refactory_dsh.tool_policy import no_effect
    from refactory_dsh.workspace import is_sealed

    nodes = ((state.get("graph") or {}).get("nodes") or {})
    return sorted(str(name) for name, node in nodes.items()
                  if isinstance(node, Mapping) and node.get("kind") == "agent"
                  and not is_sealed(dict(node)) and not no_effect(node.get("tool_policy")))


#: A name that reads like one of these can hold a key: its value is never hashed.
KEY_LIKE = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH", re.I)


def env_reads(package: Path) -> list[str]:
    """The environment names the code of ``package`` reads (``os.environ[...]``,
    ``os.environ.get``, ``os.getenv``, ``in os.environ``; the name written out, or held in
    a constant of a module), in its own files and in every module they import from the
    same top-level package (a package it is built on). Where a pipeline's data, grader
    and interpreters are found is among them. ``REFACTORY_*`` names are left out: a clean
    run sets or drops each (`ENV_INSIDE`). A name the code builds at run time is not seen."""
    import ast

    package = Path(package).resolve()
    top = package
    while (top.parent / "__init__.py").is_file():
        top = top.parent
    base = top.parent

    def module_files(dotted: list[str]) -> list[Path]:
        if not dotted or dotted[0] != top.name:
            return []
        target = base.joinpath(*dotted)
        return [path for path in (target.with_suffix(".py"), target / "__init__.py") if path.is_file()]

    constants: dict[str, set[str]] = {}
    read: list[tuple[str, bool]] = []  # (a name or a constant's name, whether it is a constant)

    def note(arg: Any) -> None:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            read.append((arg.value, False))
        elif isinstance(arg, (ast.Name, ast.Attribute)):
            read.append((arg.id if isinstance(arg, ast.Name) else arg.attr, True))

    todo, seen = sorted(package.rglob("*.py")), set()
    while todo:
        path = todo.pop()
        if path in seen or "__pycache__" in path.parts:
            continue
        seen.add(path)
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        here = list(path.relative_to(base).with_suffix("").parts)[:-1]
        for node in tree.body:  # a module's own constants
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants.setdefault(target.id, set()).add(node.value.value)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    todo += module_files(alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                stem = (here[:len(here) - node.level + 1] if node.level else []) + (
                    node.module.split(".") if node.module else [])
                todo += module_files(stem)
                for alias in node.names:
                    todo += module_files([*stem, alias.name])
            elif isinstance(node, ast.Call) and node.args:
                called = ast.unparse(node.func)
                if called in ("os.getenv", "getenv") or called.endswith(("environ.get", "environ.pop",
                                                                         "environ.setdefault")):
                    note(node.args[0])
            elif isinstance(node, ast.Subscript) and ast.unparse(node.value).endswith("environ"):
                note(node.slice)
            elif isinstance(node, ast.Compare) and len(node.comparators) == 1 \
                    and ast.unparse(node.comparators[0]).endswith("environ"):
                note(node.left)
    names = {name for name, constant in read if not constant}
    for name, constant in read:
        if constant:
            names |= constants.get(name, set())
    return sorted(name for name in names if re.fullmatch(r"[A-Z_][A-Z0-9_]*", name)
                  and not name.startswith("REFACTORY_"))


def claude_slug(path: Path) -> str:
    """The name Claude Code keeps a folder's project under: every character that is not a
    letter or digit becomes ``-`` (so several folders can share one name)."""
    return re.sub(r"[^a-zA-Z0-9]", "-", str(path))


def of_this_root(name: str, root: Path) -> bool:
    """Whether the Claude Code project ``name`` is of ``root`` or a folder in it, not of a
    folder beside it whose name merely starts the same (``v12``, or ``v1-b``, beside
    ``v1``). A name longer than the root's is this root's when a folder in the root has
    it; else it is a neighbour's when a folder beside the root explains it; else (the
    folder it was of is gone) it counts as this root's."""
    slug = claude_slug(root)
    if name == slug:
        return True
    if not name.startswith(slug + "-"):
        return False
    for folder, subfolders, _files in os.walk(root):
        if any(claude_slug(Path(folder) / sub) == name for sub in subfolders):
            return True
        # Only folders that can still lead to the name are walked.
        subfolders[:] = [sub for sub in subfolders
                         if name.startswith(claude_slug(Path(folder) / sub) + "-")]
    try:
        beside = [entry for entry in root.parent.iterdir() if entry != root]
    except OSError:
        beside = []
    return not any(name == claude_slug(entry) or name.startswith(claude_slug(entry) + "-")
                   for entry in beside)


def sessions_elsewhere(folder: Path, root: Path) -> bool:
    """Whether the sessions Claude Code kept in its project ``folder`` say where they
    worked (``cwd``) and none worked in ``root``: the project is of a folder beside the
    root that shares its name. Without a session that says, nothing is known."""
    seen = False
    for log in sorted(folder.glob("*.jsonl")):
        try:
            with log.open() as lines:
                for line in lines:
                    try:
                        cwd = json.loads(line).get("cwd")
                    except (ValueError, AttributeError):
                        continue
                    if cwd:
                        seen = True
                        where = Path(str(cwd)).resolve()
                        if where == root or root in where.parents:
                            return False
                        break
        except OSError:
            continue
    return seen


def role_model(settings: Mapping[str, Any], role: str | None) -> str:
    """The model id ``role`` runs on under ``settings`` (None: the run's own route, which
    the pipelines' steps use): its role route's model when that names one."""
    route = (settings.get("role_routes") or {}).get(role) or {} if role else {}
    return str((route if isinstance(route, Mapping) else {}).get("model")
               or settings.get("model") or "")


def role_effort(settings: Mapping[str, Any], role: str | None) -> str:
    """The effort ``role`` runs on under ``settings``, read as `role_model` reads the model."""
    route = (settings.get("role_routes") or {}).get(role) or {} if role else {}
    return str((route if isinstance(route, Mapping) else {}).get("effort")
               or settings.get("effort") or "")


def code_problems(checkout: Path, commit: str) -> list[str]:
    """Every reason the code that runs is not the frozen commit of ``checkout``."""
    checkout, bad = Path(checkout).resolve(), []

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True,
                              text=True, check=True).stdout.strip()

    if git("rev-parse", "HEAD") != commit:
        bad.append(f"code is at {git('rev-parse', 'HEAD')}, not the frozen {commit}")
    if git("status", "--porcelain", "--untracked-files=no"):
        bad.append("the code has uncommitted changes")
    untracked = [name for name in git("ls-files", "--others", "--exclude-standard").splitlines()
                 if name.endswith(CODE_SUFFIXES)]
    if untracked:
        bad.append(f"the checkout holds {len(untracked)} untracked code file(s), e.g. {untracked[0]}")
    if checkout not in imported_from().parents:
        bad.append(f"refactory_dsh is imported from {imported_from()}, not from the frozen "
                   f"checkout {checkout}")
    return bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("config", "root", "project", "checkout"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--original", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--settings", type=Path, default=None)
    a = p.parse_args(argv)
    bad = problems(a.config, a.root, a.project, a.original, a.checkout, a.commit, a.settings)
    for line in bad:
        print("NOT CLEAN:", line)
    print("VOID" if bad else "CLEAN", a.config)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
