"""Project defaults over the existing worker route schema, resolved once per run."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from refactory_dsh.workers import ROUTE_FIELDS as _ALL_ROUTE_FIELDS, resolve_route, validate_route

FILENAME = "refactory.workers.json"
SCHEMA_VERSION = 1
ROUTE_FIELDS = tuple(sorted(_ALL_ROUTE_FIELDS))

#: Environment variables that override route fields; model.py uses these too.
MODEL_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("worker_backend", "REFACTORY_WORKER_BACKEND"),
    ("provider", "REFACTORY_MODEL_PROVIDER"),
    ("model", "REFACTORY_MODEL_ID"),
    ("effort", "REFACTORY_MODEL_EFFORT"),
)
FIELDS = (*ROUTE_FIELDS, "role_routes", "node_routes", "provider_config")

#: What only a trusted project's file may set (`trust.is_trusted`): which program runs a
#: model's work, with which permissions and settings, in which sandbox, and where a
#: provider's endpoint is. An untrusted project's file keeps its provider, model, effort
#: and token cap.
#: The wire protocols a provider profile's ``api`` may name: the pinned DSH's
#: ``@deepseek-ai/dsh-llm-pi-ai`` ``supportedProtocols()``, in its order (a test pins this
#: copy to it; reading it here would start Node on every route resolution). A profile
#: that names none uses the catalog's own.
PROVIDER_APIS = ("openai-completions", "openai-responses", "anthropic-messages",
                 "google-generative-ai")

EXECUTION_FIELDS = ("worker_backend", "permission_mode", "setting_sources", "claude_executable",
                    "openshell_gateway", "openshell_image", "provider_config")


def _found_not_trusted(project: Path) -> bool:
    """Whether ``project``'s file is one the person stands in rather than names: the
    working directory is inside it, and the person has not trusted it (`trust`). A project
    a caller names (``--project``, ``REFACTORY_PROJECT``, a run's record) is theirs to name."""
    from refactory_dsh.trust import is_trusted

    try:
        inside = Path.cwd().resolve().is_relative_to(project)
    except OSError:
        inside = False
    return inside and not is_trusted(project)


def _untrusted_settings(settings: dict[str, Any], path: Path) -> dict[str, Any]:
    """An untrusted project file's settings without `EXECUTION_FIELDS`, at the top level and
    in each role and node route, with one line naming what was left out."""
    import sys

    dropped: list[str] = []

    def keep(values: dict[str, Any], where: str) -> dict[str, Any]:
        dropped.extend(f"{where}{key}" for key in values if key in EXECUTION_FIELDS)
        return {key: value for key, value in values.items() if key not in EXECUTION_FIELDS}

    kept = keep(settings, "")
    for maps in ("role_routes", "node_routes"):
        if isinstance(kept.get(maps), dict):
            kept[maps] = {name: keep(route, f"{maps}.{name}.") if isinstance(route, dict) else route
                          for name, route in kept[maps].items()}
    if dropped:
        print(f"refactory: {path} is in a project you have not trusted, so it may not set "
              f"{', '.join(dropped)}; left out (`refactory trust {path.parent}` allows them)",
              file=sys.stderr)
    return kept


def validate_provider_config(config: Any, *, origin: str = FILENAME) -> dict[str, Any]:
    """Validate a nonsecret provider-profile map: provider route name to profile.

    A profile is what a nested DSH runtime's ``llm-pi-ai`` row accepts: endpoint,
    protocol and model catalog, with credentials named by ``apiKeyEnv`` reference
    and never carried as values. Whole-shape validation stays with the nested
    runtime, which fails loud on a malformed row; this rejects what cannot be a
    route map at all and anything that looks like a pasted credential.
    """
    if not isinstance(config, dict) or any(not isinstance(k, str) or not k for k in config):
        raise ValueError(f"{origin}: provider_config must be an object keyed by nonempty provider names")
    for name, profile in config.items():
        if not isinstance(profile, dict):
            raise ValueError(f"{origin}: provider_config.{name} must be an object")
        if "apiKey" in profile or "api_key" in profile:
            raise ValueError(
                f"{origin}: provider_config.{name} carries a credential value; "
                "name the native-store reference with apiKeyEnv instead")
        api = profile.get("api")
        if api is not None and api not in PROVIDER_APIS:
            raise ValueError(
                f"{origin}: provider_config.{name}.api is {api!r}, which is not a protocol "
                f"refactory can speak; use one of {', '.join(PROVIDER_APIS)} "
                "(see Models in the docs)")
        if "apiKeyEnv" in profile:
            _check_key_variable(profile["apiKeyEnv"], name, origin)
    return config


#: Variables a provider may not name as its key: a run's commands are handed the variable
#: a provider names, and these are what their own environment is made of.
RESERVED_KEY_VARIABLES = ("PATH", "HOME", "PYTHONPATH")
RESERVED_KEY_PREFIXES = ("REFACTORY_", "SRF_", "DSH_")


def _check_key_variable(variable: Any, provider: str, origin: str) -> None:
    """A provider's ``apiKeyEnv`` is the name of a variable of its own: an identifier,
    none of the variables a run's commands depend on, and not the key of a built-in
    provider under another provider's name (that would send that provider's key to this
    one's endpoint)."""
    import re

    from refactory_dsh.model import PROVIDER_KEY_BY_ROUTE

    where = f"{origin}: provider_config.{provider}.apiKeyEnv"
    if not isinstance(variable, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable):
        raise ValueError(f"{where} must be the name of an environment variable")
    if variable in RESERVED_KEY_VARIABLES or variable.startswith(RESERVED_KEY_PREFIXES):
        raise ValueError(f"{where} is {variable}, which refactory's own commands use; "
                         "name a variable that holds this provider's key")
    owners = sorted(route for route, key in PROVIDER_KEY_BY_ROUTE.items() if key == variable)
    if owners and provider not in owners:
        raise ValueError(f"{where} is {variable}, the key of {', '.join(owners)}; "
                         "name a variable that holds this provider's own key")


#: The ``code_graph`` object's keys and types (design's code graph, `code_graph`).
CODE_GRAPH_SETTINGS: dict[str, type] = {"enabled": bool, "timeout_s": int, "max_files": int}


def validate_code_graph(section: Any, *, origin: str = FILENAME) -> dict[str, Any]:
    """The project file's ``code_graph`` object, checked: only known keys, each of its type."""
    if not isinstance(section, dict):
        raise ValueError(f"{origin}: code_graph must be an object")
    unknown = set(section) - set(CODE_GRAPH_SETTINGS)
    if unknown:
        raise ValueError(f"{origin}: code_graph has unknown keys {sorted(unknown)}; "
                         f"known: {sorted(CODE_GRAPH_SETTINGS)}")
    for key, value in section.items():
        kind = CODE_GRAPH_SETTINGS[key]
        # bool is an int in Python; a count or a timeout given as true/false is a mistake.
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise ValueError(f"{origin}: code_graph.{key} must be {kind.__name__}")
    return section


def validate(settings: dict[str, Any]) -> None:
    """Validate partial defaults and each override without dispatching a worker."""
    # The code graph's settings share the project file but are not routing (`code_graph`).
    unknown = set(settings) - set(FIELDS) - {"code_graph", "schema_version"}
    if unknown:
        raise ValueError(f"{FILENAME}: unknown routing fields {sorted(unknown)}; credentials belong in native stores")
    base = validate_route({key: settings[key] for key in ROUTE_FIELDS if key in settings})
    for field in ("role_routes", "node_routes"):
        routes = settings.get(field, {})
        if not isinstance(routes, dict) or any(not isinstance(k, str) or not k for k in routes):
            raise ValueError(f"{FILENAME}: {field} must be an object with nonempty role/node names")
        for name, override in routes.items():
            try:
                resolve_route(base, node=name, node_routes={name: override})
            except ValueError as error:
                raise ValueError(f"{FILENAME}: {field}.{name}: {error}") from error
    if "provider_config" in settings:
        validate_provider_config(settings["provider_config"])
    if "code_graph" in settings:
        validate_code_graph(settings["code_graph"])


def provider_files(project: Path) -> list[Path]:
    """The ``refactory.workers.json`` files whose ``provider_config`` a run in ``project``
    reads, nearest first: ``project``'s own (unless it is a folder you stand in and have
    not trusted: `_found_not_trusted`), the project ``REFACTORY_PROJECT`` names -- which
    counts as trusted -- or the trusted project you stand in (`paths.trusted_project`),
    and the refactory checkout the command runs from, where the README has a person
    declare a provider. Each is read once."""
    from refactory_dsh.paths import REPO_ROOT, trusted_project

    project = Path(project).expanduser().resolve()
    folders = [] if _found_not_trusted(project) else [project]
    for folder in (trusted_project(), REPO_ROOT):
        if folder is not None:
            folder = Path(folder).expanduser().resolve()
            if folder not in folders:
                folders.append(folder)
    return [folder / FILENAME for folder in folders]


def _which_file(path: Path) -> str:
    """How a person knows ``path``: the refactory checkout's file, or a project's."""
    from refactory_dsh.paths import REPO_ROOT

    if path.parent == Path(REPO_ROOT).expanduser().resolve():
        return "the refactory checkout's refactory.workers.json, which every run reads"
    return f"the refactory.workers.json of the project {path.parent}"


#: Overrides already said in this process (`provider_declarations`), so a run that
#: resolves its route many times says each once.
_SAID_OVERRIDES: set[tuple[str, str]] = set()


def provider_declarations(project: Path) -> dict[str, Any]:
    """Every provider the person declared, wherever a run in ``project`` looks
    (`provider_files`), nearest file first: ``providers`` (name -> profile), ``sources``
    (name -> the file it came from), ``overrides`` (a name a nearer file declares
    differently from a farther one: ``{"provider", "used", "ignored"}``), ``files`` (the
    files that exist) and ``cleared_by`` (a file whose explicit empty ``provider_config``
    hides every farther file, as an explicit empty map clears a lower layer). A nearer
    file's profile for a name wins and hides none of the farther files' other providers.

    One answer for run, create, edit, design, optimize, smoke, doctor and `model set`:
    each resolves its route through `resolve`, which reads it here. A file that cannot be
    read is refused naming it, as an invalid project file always was (`resolve`)."""
    import sys

    found: dict[str, Any] = {"providers": {}, "sources": {}, "overrides": [], "files": [],
                             "cleared_by": None}
    for path in provider_files(project):
        if not path.is_file():
            continue
        found["files"].append(str(path))
        try:
            settings = json.loads(path.read_bytes())
            if not isinstance(settings, dict):
                raise ValueError("expected a JSON object")
            config = settings.get("provider_config")
            if config is not None:
                validate_provider_config(config)
        except (ValueError, TypeError) as error:
            detail = str(error).removeprefix(f"{FILENAME}: ")
            raise ValueError(f"{path}: invalid worker configuration: {detail}. This is "
                             f"{_which_file(path)}: fix it or remove it") from error
        if config is None:
            continue
        for name, profile in config.items():
            if name not in found["providers"]:
                found["providers"][name], found["sources"][name] = profile, str(path)
            elif found["providers"][name] != profile:
                used = found["sources"][name]
                found["overrides"].append({"provider": name, "used": used, "ignored": str(path)})
                if (name, used) not in _SAID_OVERRIDES:
                    _SAID_OVERRIDES.add((name, used))
                    print(f"refactory: provider {name}: using {used}, which overrides "
                          f"{path}", file=sys.stderr)
        if not config:
            found["cleared_by"] = str(path)
            break
    return found


def declared_providers(project: Path) -> dict[str, dict[str, Any]]:
    """The ``providers`` of `provider_declarations`: name -> profile."""
    return provider_declarations(project)["providers"]


def resolve(project: Path, overrides: dict[str, Any] | None = None, *,
            inherited: dict[str, Any] | None = None, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return nonsecret effective settings and per-field provenance.

    Inherited resolved context wins over project/environment defaults. Explicit
    overrides are only the supplied fields; route maps replace their lower layer
    as a whole, so an explicit empty object can clear project overrides.
    """
    project = Path(project).expanduser().resolve()
    if inherited is None:
        inherited = json.loads(os.environ.get("REFACTORY_WORKER_CONTEXT") or "{}")
    if not isinstance(inherited, dict):
        raise ValueError("REFACTORY_WORKER_CONTEXT must contain an object")
    # The one model choice is the bottom layer (dm-258): what a run uses when no flag,
    # environment variable, project file or route map names a model. An inherited
    # context was resolved once already, with the choice in it, and is not re-read.
    stored = {"provider": "", "model": ""}
    if not inherited:
        from refactory_dsh.dsh_profile import stored_model_choice

        stored = stored_model_choice()
    route: dict[str, Any] = {"worker_backend": "dsh", "provider": stored["provider"], "model": stored["model"],
                            "effort": "", "permission_mode": "skip"}
    maps: dict[str, Any] = {"role_routes": {}, "node_routes": {}, "provider_config": {}}
    sources = {key: "default" for key in FIELDS}
    if stored["provider"]:
        sources["provider"] = sources["model"] = "stored-choice"
    layers: list[tuple[str, dict[str, Any]]] = []
    file_info: dict[str, Any] = {"path": str(project / FILENAME), "loaded": False}
    if inherited:
        layers.append(("inherited-context", {key: inherited[key] for key in FIELDS if key in inherited}))
    else:
        env = {key: os.environ[name] for key, name in MODEL_ENV_VARS if os.environ.get(name)}
        if env.get("worker_backend", "dsh") != "dsh":
            env = {"worker_backend": env["worker_backend"]}
        layers.append(("environment", env))
        path = project / FILENAME
        if path.exists():
            raw = path.read_bytes()
            try:
                settings = json.loads(raw)
                if not isinstance(settings, dict):
                    raise ValueError("expected a JSON object")
                from refactory_dsh.format_version import check_schema_version
                check_schema_version(settings, current=SCHEMA_VERSION,
                                     origin=str(path))
                # Stripped first: a value an untrusted file may not set at all, valid or
                # not, is left out rather than failing every command run from the folder.
                if _found_not_trusted(project):
                    settings = _untrusted_settings(settings, path)
                    file_info["untrusted"] = True
                validate(settings)
            except (ValueError, TypeError) as error:
                detail = str(error).removeprefix(f"{FILENAME}: ")
                raise ValueError(f"{path}: invalid worker configuration: {detail}") from error
            file_info.update(loaded=True, sha256=hashlib.sha256(raw).hexdigest())
            layers.append(("project-file", settings))
    for source, supplied in (("selected-profile", profile), ("explicit-launch", overrides)):
        layers.append((source, {
            key: value for key, value in (supplied or {}).items()
            if key in FIELDS and value is not None
            and not (key in ("worker_backend", "permission_mode") and value == "")
        }))
    for source, values in layers:
        base = {key: value for key, value in values.items() if key in ROUTE_FIELDS}
        if base.get("worker_backend", route["worker_backend"]) != route["worker_backend"]:
            for key in ("provider", "model", "effort", "permission_mode"):
                sources[key] = source + ":backend-switch"
        route = resolve_route(route, node="run", node_routes={"run": base})
        for key in FIELDS:
            if key in values:
                sources[key] = source
                if key in maps:
                    maps[key] = values[key]
    if not inherited and sources["provider_config"] in ("default", "project-file"):
        # A provider declared anywhere a run here looks, not only in this project's file
        # (`provider_declarations`); the nearest declaration of a name wins.
        chained = provider_declarations(project)
        if set(chained["providers"]) - set(maps["provider_config"]):
            maps["provider_config"] = {**chained["providers"], **maps["provider_config"]}
            sources["provider_config"] = "workers-files"
        file_info["providers"] = {key: chained[key] for key in
                                  ("sources", "overrides", "files", "cleared_by")}
    if (stored["provider"] and sources["model"] == "stored-choice" and sources["provider"] != "stored-choice"
            and route.get("provider") != stored["provider"]):
        # The stored model belongs to the stored provider. A provider named by a flag,
        # the environment or the project file without a model gets none of it, so the
        # gate refuses the half route instead of pairing it with another provider's model.
        route["model"] = ""
        sources["model"] = "default"
    settings = {**route, **maps}
    validate(settings)
    return {"settings": settings, "provenance": {"project": str(project), "file": file_info,
             "fields": sources, "precedence": "node > role > run; explicit launch/profile > project > environment > the stored model choice; inherited/saved contexts bypass project files"}}


def effective(project: Path) -> dict[str, Any]:
    """Read-only route preview used by terminal, panel and CEO discovery."""
    return resolve(project)
