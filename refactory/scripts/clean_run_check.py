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
    slug = re.sub(r"[^a-zA-Z0-9]", "-", str(root))
    held = claude_config_dir(environ) / "projects"
    for folder in sorted(held.glob(f"{slug}*")) if held.is_dir() else ():
        if (folder / "memory").is_dir() and any((folder / "memory").iterdir()):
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
