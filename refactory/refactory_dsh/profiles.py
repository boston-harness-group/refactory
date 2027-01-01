"""Versioned search recipes and immutable, resolved run snapshots.

Profiles choose existing search mechanisms. The mode still owns score(), Tasks,
ports and invariants; no profile can replace their implementation.
"""
from __future__ import annotations

import hashlib
import inspect
import importlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PROFILE_ROOT = Path(".factory/profiles")
SNAPSHOT = "resolved-profile.json"
SELECTION_RULE = "max_valid_mean_score"
#: ``LoopConfig`` fields that are not search settings: where and how a run is
#: driven, and ``val_gate``, which the run decides from its parts manifest (on when
#: it has val items, for a built-in strategy) and records in ``config.json``.
RUNTIME_FIELDS = {"runs_root", "resume", "progress", "print_events", "verbose",
                  "control_poll_s", "memory_global_root", "resolved_profile", "val_gate"}
#: Settings that no longer exist. A saved profile, a run's ``config.json`` or a
#: resolved snapshot that holds one still loads: the key is dropped, and the run
#: behaves as the setting's last default (``fresh_evidence`` on, at most
#: ``MAX_EDITS_PER_PROPOSAL`` edits per proposal, ``val_gate`` decided by the parts
#: manifest; a saved ``val_gate: false``, the default before #627, is read as unset;
#: a new step's tools always run sealed, so ``allow_new_node_tools`` has no switch;
#: whether a new step may have tools at all is ``new_step_tools``).
OBSOLETE_SETTINGS = frozenset({"fresh_evidence", "max_edits_per_proposal", "val_gate",
                               "allow_new_node_tools", "parsimony"})


class ProfileError(ValueError):
    """A profile cannot be resolved without changing its declared contract."""


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def integrity_judge_default(strategy: str = "default", optimizer: str = "autoresearch",
                            project: "Path | None" = None) -> str:
    """The integrity judge setting a run gets when nobody names one.

    On for the default strategy with a model optimizer; off for a non-default
    strategy, a non-model optimizer, SkillOpt or GEPA."""
    if strategy != "default":
        return "off"
    from refactory_dsh import optim
    try:
        optimizer_cls = optim.resolve(optimizer, project)
    except (ValueError, Exception):
        return "on"
    if not getattr(optimizer_cls, "uses_model", False):
        return "off"
    return "on"


def defaults() -> dict[str, Any]:
    from refactory_dsh.loop import LoopConfig
    return {k: v for k, v in LoopConfig().to_dict().items() if k not in RUNTIME_FIELDS}


def known_settings() -> list[str]:
    """Every search setting's key: the defaults', then those recorded only while set
    (``loop.config.RECORDED_WHEN_SET``), which have no default to show."""
    from refactory_dsh.loop.config import RECORDED_WHEN_SET
    known = list(defaults())
    return known + sorted(RECORDED_WHEN_SET - set(known))


#: The list-valued command-line options that add to a mapping setting, one
#: ``NAME=VALUE`` pair each, on top of what a saved profile already holds.
PAIR_OPTIONS = {"knob": "knobs", "strategy_option": "strategy_options"}


def cli_overrides(args: Any) -> dict[str, Any]:
    """The settings a command line gave explicitly, to override a profile's.

    Every launch surface reads its parsed arguments through this, so none of them
    drops a setting a profile holds or adds one the command line left out."""
    known = known_settings()
    return {key: value for key, value in vars(args).items()
            if (key in known or key in PAIR_OPTIONS) and value is not None}


def _type_problem(key: str, value: Any, hint: Any) -> str:
    """Why ``value`` cannot be the setting ``key`` of type ``hint``; empty when it can."""
    import types
    import typing

    origin, members = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        problems = [_type_problem(key, value, member) for member in members]
        return "" if any(not problem for problem in problems) else " or ".join(p for p in problems if p)
    if hint is type(None):
        return "" if value is None else "null"
    if hint is bool:
        # Switches arrive as 0 or 1 from the command line.
        return "" if value in (True, False, 0, 1) and not isinstance(value, float) else "true or false"
    if hint is int:
        return "" if isinstance(value, int) and not isinstance(value, bool) else "an integer"
    if hint is float:
        return "" if isinstance(value, (int, float)) and not isinstance(value, bool) else "a number"
    if hint is str:
        return "" if isinstance(value, str) else "a string"
    if origin is dict or hint is dict:
        return "" if isinstance(value, dict) else "an object"
    if origin is tuple or hint is tuple:
        return "" if isinstance(value, (list, tuple)) else "an array"
    return ""


def _check_types(settings: dict[str, Any]) -> None:
    """Refuse a setting whose value is not of its ``LoopConfig`` field's type, so a
    string seed or a ``true`` repeat count is refused rather than carried into a run.

    Values are checked, never rewritten: a switch given as 1 stays 1, because the
    settings digest of a run started that way must not change on resume."""
    import dataclasses
    import typing

    from refactory_dsh.loop import LoopConfig

    hints = typing.get_type_hints(LoopConfig)
    for field in dataclasses.fields(LoopConfig):
        if field.name not in settings or field.name in RUNTIME_FIELDS:
            continue
        problem = _type_problem(field.name, settings[field.name], hints[field.name])
        if problem:
            raise ProfileError(f"{field.name} must be {problem}, not {settings[field.name]!r}")


def normalize(settings: dict[str, Any], project: Path | None = None) -> dict[str, Any]:
    """Validate and complete ``settings``. Strategy, optimizer and parent picker names
    are looked up in ``project``'s usable packages too (``registry.usable_packages``:
    its package folder and the installed ones, a package switched off left out), as
    the run that uses them does; without a project, in the installed packages only."""
    from refactory_dsh import optim, strategies
    from refactory_dsh.nn.edits import PRESETS, _REMOVED_PRESETS, catalogue, removed

    settings = {key: value for key, value in settings.items() if key not in OBSOLETE_SETTINGS}
    if "preset" in settings:
        settings["edit_preset"] = settings.pop("preset")
    for option, target in PAIR_OPTIONS.items():
        # `--knob NAME=VALUE` and `--strategy-option KEY=VALUE` add to the mapping a
        # profile holds instead of replacing it.
        if option not in settings:
            continue
        pairs = settings.pop(option) or ()
        merged = dict(settings.get(target) or {})
        for pair in pairs:
            name, separator, value = str(pair).partition("=")
            if not separator or not name.strip():
                raise ProfileError(f"{option} must be NAME=VALUE, got {pair!r}")
            if option == "strategy_option":
                from refactory_dsh.loop import _coerce_strategy_value
                merged[name.strip()] = _coerce_strategy_value(value.strip())
            else:
                merged[name.strip()] = value.strip()
        settings[target] = merged
    result = defaults()
    unknown = set(settings) - set(known_settings())
    if unknown:
        raise ProfileError(f"unknown search settings: {', '.join(sorted(unknown))}")
    result.update({key: value for key, value in settings.items() if value is not None})
    if "integrity_judge" not in settings:
        result["integrity_judge"] = integrity_judge_default(
            result.get("strategy", "default"), result.get("optimizer", "autoresearch"), project)
    _check_types(result)
    # A new recipe records its effective policy, rather than depending on a
    # future worker default. Explicit native defaults remain a distinct choice.
    result["permission_mode"] = result["permission_mode"] or "skip"
    for key in ("epochs", "batch_size", "elite", "max_evaluations", "attempts", "max_steps", "dsh_timeout_s", "history_limit", "max_concurrent_evaluations"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ProfileError(f"{key} must be a positive integer")
    if not isinstance(result["repeats"], int) or not 1 <= result["repeats"] <= 10:
        raise ProfileError("repeats must be an integer from 1 to 10")
    if not isinstance(result.get("test_passes", 1), int) or not 1 <= result.get("test_passes", 1) <= 20:
        raise ProfileError("test_passes must be an integer from 1 to 20")
    if not isinstance(result.get("proposal_drafts", 1), int) or not 1 <= result.get("proposal_drafts", 1) <= 5:
        raise ProfileError("proposal_drafts must be an integer from 1 to 5")
    ranker = result.get("proposal_ranker") or "self"
    from refactory_dsh.nn.package import PackageError as _PE
    try:
        optim.resolve_ranker(ranker, project)
    except (ValueError, _PE) as error:
        raise ProfileError(str(error)) from error
    result["proposal_ranker"] = ranker
    for key in ("holdout", "max_elapsed_s", "max_tokens", "validation_reserve_s", "validation_reserve_tokens", "max_rollouts"):
        value = result.get(key)
        if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0):
            raise ProfileError(f"{key} must be a finite nonnegative number")
    cost = result.get("max_cost_usd")
    if cost is not None and (not isinstance(cost, (int, float)) or isinstance(cost, bool)
                             or not math.isfinite(cost) or cost <= 0):
        raise ProfileError("max_cost_usd must be a positive number of dollars")
    # The default loop's early stop (needs val_gate): a count of stale epochs, 0 off,
    # and a switch the command line passes as 0 or 1.
    patience = result.get("early_stop_patience")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
        raise ProfileError("early_stop_patience must be a nonnegative integer (0 is off)")
    if result.get("early_stop_at_full_val") not in (True, False, 0, 1):
        raise ProfileError("early_stop_at_full_val must be true or false (1 or 0 on the command line)")
    result["early_stop_at_full_val"] = bool(result.get("early_stop_at_full_val"))
    # allow_code_nodes: a switch, on unless turned off; the command line passes 0 or 1.
    if result.get("allow_code_nodes") not in (True, False, 0, 1, None):
        raise ProfileError("allow_code_nodes must be true or false (1 or 0 on the command line)")
    result["allow_code_nodes"] = result.get("allow_code_nodes") not in (False, 0)
    # new_step_tools: likewise a switch, on unless turned off.
    if result.get("new_step_tools") not in (True, False, 0, 1, None):
        raise ProfileError("new_step_tools must be true or false (1 or 0 on the command line)")
    result["new_step_tools"] = result.get("new_step_tools") not in (False, 0)
    # What the model proposer is shown (optim.feedback): switches, 0 or 1 on the command line.
    for key in ("run_ledger", "lessons", "step_review", "structure_guidance", "analysts"):
        if result.get(key) not in (True, False, 0, 1):
            raise ProfileError(f"{key} must be true or false (1 or 0 on the command line)")
        result[key] = bool(result.get(key))
    # The analyst stage's sizes (optim.analysts), SkillOpt's by default.
    for key, least in (("analyst_group_size", 1), ("analyst_merge_batch_size", 2),
                       ("analyst_max_batches", 0)):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ProfileError(f"{key} must be an integer of at least {least}")
    # integrity_judge: a bare value, or an object (JSON text on the command line) with
    # mode, default and a per-category policy (optim.integrity.parse_setting).
    from refactory_dsh.optim.integrity import parse_setting
    judge = result.get("integrity_judge")
    if isinstance(judge, str) and judge.strip().startswith("{"):
        try:
            judge = result["integrity_judge"] = json.loads(judge)
        except json.JSONDecodeError as error:
            raise ProfileError(f"integrity_judge is not valid JSON: {error}") from error
    try:
        parse_setting(judge)
    except ValueError as error:
        raise ProfileError(str(error)) from error
    minibatch = result.get("train_minibatch")
    if isinstance(minibatch, bool) or not isinstance(minibatch, int) or minibatch < 0:
        raise ProfileError("train_minibatch must be a nonnegative integer (0 is the whole train part)")
    from refactory_dsh.loop import SELECTIONS
    selection = result.get("selection") or ""
    if selection not in SELECTIONS:
        raise ProfileError(f"unknown selection: {selection}; known: "
                           f"{', '.join(s for s in SELECTIONS if s)}")
    result["selection"] = selection
    pool_size = result.get("pool_size")
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size < 1:
        raise ProfileError("pool_size must be a positive integer")
    # max_items_in_flight: None or positive int
    mif = result.get("max_items_in_flight")
    if mif is not None:
        if isinstance(mif, bool) or not isinstance(mif, int) or mif < 1:
            raise ProfileError("max_items_in_flight must be a positive integer or None")
    if not 0 <= result["holdout"] < 1:
        raise ProfileError("holdout must be at least 0 and less than 1")
    from refactory_dsh.budgets import ResourceLimits
    try:
        ResourceLimits.from_dict(result)
    except ValueError as error:
        raise ProfileError(str(error)) from error
    # A package-contributed strategy (``Package.strategies``) is looked up only
    # when the name is not one of the library's, so the common case imports nothing.
    strategy_choices = (strategies.names() if result["strategy"] in strategies.STRATEGIES
                        else strategies.available(project))
    # Likewise a package-contributed optimizer (``Package.optimizers``).
    optimizer_choices = (optim.names() if result["optimizer"] in optim.REGISTRY
                         else optim.available(project))
    from refactory_dsh.nn.package import PackageError
    for key, resolver in (("optimizer", optim.resolve), ("strategy", strategies.resolve)):
        # A name a refused package lists (a clash, a class of the wrong kind) is
        # refused with why; an unknown one falls to the check below.
        try:
            resolver(result[key], project)
        except PackageError as error:
            raise ProfileError(str(error)) from error
        except ValueError:
            pass
    for key, choices in (("optimizer", optimizer_choices), ("strategy", strategy_choices),
                         ("evaluator", ("walker", "dsh")), ("edit_preset", PRESETS),
                         ("worker_backend", ("dsh", "codex", "claude_code"))):
        if result[key] not in choices:
            if key == "edit_preset" and result[key] in _REMOVED_PRESETS:
                raise ProfileError(_REMOVED_PRESETS[result[key]])
            raise ProfileError(f"unknown {key} {result[key]!r}; the known ones are: "
                               f"{', '.join(sorted(map(str, choices)))}")
    picker = result.get("parent_picker") or ""
    if picker:
        try:
            is_picker = optim.is_picker(picker, project)
        except PackageError as error:
            raise ProfileError(str(error)) from error
        if not is_picker:
            raise ProfileError(f"unknown parent_picker: {picker}; known: "
                               f"{', '.join(optim.picker_names(project))}")
        if optim.is_picker(result["optimizer"], project):
            raise ProfileError(
                f"the {result['optimizer']} optimizer picks parents itself; pair the "
                f"{picker} parent picker with a proposer (autoresearch or random)")
    result["parent_picker"] = picker
    from refactory_dsh.loop import PORTFOLIOS
    portfolio = result.get("portfolio") or ""
    if portfolio not in PORTFOLIOS:
        raise ProfileError(f"unknown portfolio: {portfolio}; known: {', '.join(p for p in PORTFOLIOS if p)}")
    if portfolio and result["optimizer"] != "autoresearch":
        raise ProfileError(f"portfolio {portfolio} asks the model proposer for one candidate per "
                           "edit level; use optimizer autoresearch")
    result["portfolio"] = portfolio
    for key in ("knobs", "role_routes", "node_routes", "strategy_options"):
        if not isinstance(result[key], dict):
            raise ProfileError(f"{key} must be an object")
    try:
        strategies.check_options(result["strategy"], result["strategy_options"], project)
    except ValueError as error:
        raise ProfileError(str(error)) from error
    from refactory_dsh.worker_config import validate_provider_config
    try:
        validate_provider_config(result.get("provider_config") or {}, origin="profile")
    except ValueError as error:
        raise ProfileError(str(error)) from error
    from refactory_dsh.workers import resolve_route, validate_route
    route = {key: result[key] for key in ("worker_backend", "provider", "model", "effort")}
    route["permission_mode"] = result["permission_mode"]
    if result.get("setting_sources"):
        route["setting_sources"] = result["setting_sources"]
    if result.get("claude_executable"):
        route["claude_executable"] = result["claude_executable"]
    try:
        validate_route(route)
        for role in result["role_routes"]:
            resolve_route(route, role=role, role_routes=result["role_routes"])
        for node in result["node_routes"]:
            resolve_route(route, node=node, node_routes=result["node_routes"])
    except ValueError as error:
        raise ProfileError(str(error)) from error
    for key in ("frozen", "allowed_ops"):
        if not isinstance(result[key], (list, tuple)) or any(not isinstance(v, str) for v in result[key]):
            raise ProfileError(f"{key} must be an array of names")
        result[key] = list(result[key])
    for op in result["allowed_ops"]:
        if removed(op) is not None:
            raise ProfileError(f"allowed_ops names {op!r}, which no longer exists: {removed(op)}")
    outside = set(result["allowed_ops"]) - {op["op"] for op in catalogue(result["edit_preset"])}
    if outside:
        # The selected strategy's own required ops are permitted with any preset,
        # as ``Loop.permitted_ops`` adds them (#493 G34).
        outside -= set(getattr(strategies.resolve(result["strategy"], project),
                               "required_ops", ()))
    if outside:
        raise ProfileError("allowed_ops must belong to the selected edit preset "
                           "or the selected strategy's required ops")
    return result


def _name(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name):
        raise ProfileError("profile name must use letters, numbers, dots, underscores or hyphens")
    return name


def _read_profile(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    if result.get("schema_version", 1) != SCHEMA_VERSION:
        raise ProfileError("unsupported profile schema_version")
    # Earlier writers saved an empty policy to mean the native restricted
    # default. Resolve that historical meaning in memory without rewriting the
    # immutable version or broadening its next launch to the new default.
    if not result["settings"].get("permission_mode"):
        result["settings"]["permission_mode"] = "default"
    # Settings since removed are dropped in memory, the file left as it was.
    for key in OBSOLETE_SETTINGS & set(result["settings"]):
        del result["settings"][key]
    return result


def list_profiles(project: Path) -> list[dict[str, Any]]:
    return [_read_profile(path) for path in sorted((project / PROFILE_ROOT).glob("*/*.json"))]


def save(project: Path, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Save a new immutable version. Editing a recipe always creates a version."""
    root = project / PROFILE_ROOT / _name(name)
    if not isinstance(spec, dict):
        raise ProfileError("a profile spec is an object with settings and contract")
    unknown = set(spec) - {"settings", "contract"}
    if unknown:
        # A misspelled section would otherwise save a profile of defaults.
        raise ProfileError(f"unknown profile fields: {', '.join(sorted(unknown))}; "
                           "a profile has settings and contract")
    if not isinstance(spec.get("settings") or {}, dict) or not isinstance(spec.get("contract") or {}, dict):
        raise ProfileError("a profile's settings and contract are objects")
    contract = dict(spec.get("contract") or {})
    unknown = set(contract) - {"objective", "required_artifacts", "selection_rule"}
    if unknown:
        raise ProfileError(f"unsupported contract fields: {', '.join(sorted(unknown))}; the mode owns scoring and invariants")
    rule = contract.get("selection_rule", SELECTION_RULE)
    if rule != SELECTION_RULE:
        raise ProfileError(f"supported selection_rule is {SELECTION_RULE}; latency and cost are reported, not ranked")
    required = contract.get("required_artifacts") or []
    if not isinstance(required, list) or any(not isinstance(p, str) or Path(p).is_absolute() or ".." in Path(p).parts for p in required):
        raise ProfileError("required_artifacts must be relative paths within the candidate directory")
    from refactory_dsh.worker_config import resolve as resolve_workers
    supplied = spec.get("settings") or {}
    routing = resolve_workers(project, supplied)
    profile = {"schema_version": SCHEMA_VERSION, "name": name, "version": 0,
               "settings": normalize({**supplied, **routing["settings"]}, project),
               "contract": {"objective": str(contract.get("objective") or "Maximize the mode's immutable score"),
                            "required_artifacts": required, "selection_rule": SELECTION_RULE}}
    # Only a spec that validated creates the profile's directory, and a version is
    # never overwritten: a concurrent save that took the number takes the next one.
    root.mkdir(parents=True, exist_ok=True)
    while True:
        versions = [int(p.stem) for p in root.glob("*.json") if p.stem.isdigit()]
        profile["version"] = max(versions, default=0) + 1
        try:
            with (root / f"{profile['version']}.json").open("x") as handle:
                json.dump(profile, handle, indent=2)
        except FileExistsError:
            continue
        return profile


def load(project: Path, name: str, version: int | None = None) -> dict[str, Any]:
    root = project / PROFILE_ROOT / _name(name)
    versions = [int(p.stem) for p in root.glob("*.json") if p.stem.isdigit()]
    if not versions or version is not None and version not in versions:
        raise ProfileError(f"profile {name!r} version {version or 'latest'} does not exist")
    return _read_profile(root / f"{version or max(versions)}.json")


def _card_digest(card_path: Path) -> str:
    """Hash a TOML card file and its data source for fingerprinting."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[no-redef]
    card_bytes = card_path.read_bytes()
    h = hashlib.sha256(card_bytes)
    card_data = tomllib.loads(card_bytes.decode())
    source_rel = card_data.get("source", "")
    if source_rel:
        source_abs = Path(source_rel)
        if not source_abs.is_absolute():
            source_abs = card_path.parent / source_abs
        if source_abs.is_file():
            h.update(source_abs.read_bytes())
    return h.hexdigest()


def _evaluation_fields(settings: dict[str, Any]) -> dict[str, Any]:
    """The settings a run's evidence is bound to (its context's ``settings`` digest)."""
    # Bounds can be explicitly extended on resume without reusing evidence under
    # another scoring/input/model contract. They still live in the exact snapshot.
    fields = {k: v for k, v in settings.items() if k not in (
        "epochs", "batch_size", "elite", "max_evaluations", "max_elapsed_s", "max_tokens",
        "max_cost_usd", "validation_reserve_s", "validation_reserve_tokens", "validation_reserve_usd",
        "attempts", "history_limit", "prior_runs",
        "max_concurrent_evaluations", "max_items_in_flight",
        "early_stop_patience", "early_stop_at_full_val", "train_minibatch",
        "selection", "pool_size",
        "paired_alpha", "test_passes",
        # What the proposer is shown, not how anything is scored (optim.feedback,
        # optim.analysts).
        "run_ledger", "lessons", "step_review", "structure_guidance",
        "analysts", "analyst_group_size", "analyst_merge_batch_size", "analyst_max_batches",
        # Judges proposals and shows or refuses them; it scores nothing (optim.integrity).
        "integrity_judge",
        # How many drafts the proposer writes per call; it scores nothing.
        "proposal_drafts",
        # Which ranker picks among drafts; it scores nothing.
        "proposal_ranker")}
    # A run that sets no settings sources digests as it did before the field existed,
    # so a run started then still resumes; one that sets them binds its evidence to them.
    if not fields.get("setting_sources"):
        fields.pop("setting_sources", None)
    # And one that keeps the bundled Claude Code as one started before it could be chosen.
    if not fields.get("claude_executable"):
        fields.pop("claude_executable", None)
    # Likewise a run that leaves code nodes on (the default) digests as one started
    # before the switch existed, so it still resumes.
    if fields.get("allow_code_nodes", True) is True:
        fields.pop("allow_code_nodes", None)
    # And one that leaves tools on new steps on (the default).
    if fields.get("new_step_tools", True) is True:
        fields.pop("new_step_tools", None)
    # And a run with no parent picker (the default) as one started before the setting.
    if not fields.get("parent_picker"):
        fields.pop("parent_picker", None)
    if not fields.get("portfolio"):
        fields.pop("portfolio", None)
    return fields


def resumable(previous: dict[str, Any], snapshot: dict[str, Any]) -> bool:
    """Whether a run whose launch snapshot is ``previous`` may resume under ``snapshot``:
    the same evaluation context, or the same one but for ``edit_route: "code"``, which
    a run started before the setting was removed recorded (its default). A run on the
    code route searched the same code with the same scoring, so its evidence carries
    over; one recorded on the old "graph" route is not resumed."""
    if previous.get("context_hash") == snapshot.get("context_hash"):
        return True
    if (previous.get("settings") or {}).get("edit_route") != "code":
        return False
    context = dict(snapshot.get("evaluation_context") or {})
    fields = _evaluation_fields(snapshot.get("settings") or {})
    context["settings"] = digest({**fields, "edit_route": "code"})
    return digest(context) == previous.get("context_hash")


def resolve(project: Path, mode_id: str, *, name: str = "", version: int | None = None,
            overrides: dict[str, Any] | None = None, validate_settings: bool = True,
            recipe: dict[str, Any] | None = None, model_client: Any = None) -> dict[str, Any]:
    from refactory_dsh import feedback, node_retry, registry
    from refactory_dsh.nn import edits
    profile = recipe if recipe is not None else load(project, name, version) if name else {"settings": {}, "contract": {}}
    from refactory_dsh.worker_config import FIELDS, resolve as resolve_workers
    overrides = dict(overrides or {})
    if (name and overrides.get("strategy") not in (None, profile["settings"].get("strategy"))
            and "strategy_options" not in overrides and profile["settings"].get("strategy_options")):
        # The profile's strategy options belong to the profile's strategy: a launch that
        # names another strategy starts from none, and the snapshot records the drop.
        overrides["strategy_options"] = {}
    chosen = {key: value for key, value in {**profile["settings"], **overrides}.items()
              if key not in OBSOLETE_SETTINGS}
    routing = None
    route_only: dict[str, Any] = {}
    if recipe is None and validate_settings:
        routing = resolve_workers(project, {key: value for key, value in (overrides or {}).items() if key in FIELDS},
                                  profile={key: value for key, value in profile["settings"].items() if key in FIELDS})
        search_keys = set(defaults())
        route_only = {k: v for k, v in routing["settings"].items() if k not in search_keys}
        chosen.update({k: v for k, v in routing["settings"].items() if k in search_keys})
    settings = normalize(chosen, project) if validate_settings else {**defaults(), **chosen}
    settings.update(route_only)
    if "integrity_judge" not in overrides and validate_settings:
        settings["integrity_judge"] = integrity_judge_default(
            settings.get("strategy", "default"), settings.get("optimizer", "autoresearch"), project)
    _package, klass = registry.resolve(project, mode_id)
    mode = klass()
    if settings["knobs"]:
        mode._apply_knob_values(settings["knobs"])
    state = mode.state_dict()
    # A built package's mode is a stand-in here (`shielded_package`): its source is read
    # from its package's folder, and so is each module of it a node names, never imported.
    from refactory_dsh import shielded_package
    source = shielded_package.source_file(klass)
    inputs = {}
    implementations = {}
    nodes = (state.get("graph") or {}).get("nodes") or []
    for node in nodes.values() if isinstance(nodes, dict) else nodes:
        if not isinstance(node, dict):
            continue
        for key in ("call", "task_ref", "evaluator"):
            ref = node.get(key)
            if not isinstance(ref, str) or not ref:
                continue
            if key == "task_ref" and ref.endswith(".toml"):
                card_path = Path(ref)
                if not card_path.is_absolute() and project is not None:
                    card_path = project / card_path
                stable_key = str(card_path.resolve())
            else:
                stable_key = ref
            try:
                behind = None if ref.endswith(".toml") else shielded_package.module_file(ref.split(":", 1)[0])
                if behind is not None:
                    implementations[stable_key] = hashlib.sha256(behind.read_bytes()).hexdigest()
                elif key == "task_ref":
                    from refactory_dsh.task import load_task
                    task = load_task(ref, project)
                    if ref.endswith(".toml"):
                        implementations[stable_key] = _card_digest(Path(stable_key))
                    else:
                        implementations[stable_key] = hashlib.sha256(Path(inspect.getfile(type(task))).read_bytes()).hexdigest()
                    inputs[f"task:{stable_key}"] = digest(task.instances())
                elif ":" in ref:
                    module = importlib.import_module(ref.split(":", 1)[0])
                    implementations[ref] = hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
            except (ValueError, TypeError, OSError, ImportError):
                implementations[stable_key] = "unavailable"
        path = node.get("source_path") if isinstance(node, dict) else None
        if path:
            absolute = Path(path) if Path(path).is_absolute() else project / path
            inputs[str(path)] = hashlib.sha256(absolute.read_bytes()).hexdigest() if absolute.is_file() else digest({str(p.relative_to(absolute)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(absolute.rglob("*")) if p.is_file()}) if absolute.is_dir() else "unavailable"
    contract = {"version": profile.get("version", 1),
                "objective": (profile.get("contract") or {}).get("objective") or settings["intent"] or "Maximize the mode's immutable score",
                "required_artifacts": sorted(set([p.path for p in mode.port_declarations()] + (profile.get("contract") or {}).get("required_artifacts", []))),
                "invariants": [{"name": i.name, "description": i.description} for i in mode.invariants()],
                "selection_rule": SELECTION_RULE,
                "fixed": "Task definitions, scoring implementation, item selection and mode invariants",
                "allowed_ops": settings["allowed_ops"] or [op["op"] for op in edits.catalogue(settings["edit_preset"])],
                "frozen": sorted(set(settings["frozen"]) | {k for k, v in state.get("knobs", {}).items() if (v.get("spec") or {}).get("frozen")}),
                "training": {"holdout": settings["holdout"], "proposal_access": "training only"},
                "termination": {k: settings[k] for k in ("epochs", "max_evaluations", "max_elapsed_s", "max_tokens", "repeats")}
                               | ({"max_cost_usd": settings["max_cost_usd"]}
                                  if settings.get("max_cost_usd") is not None else {})}
    evaluation_fields = _evaluation_fields(settings)
    route_context = runtime_identity(settings, project, model_client=model_client, uses_models=settings["optimizer"] == "autoresearch" or any(n.get("kind") == "agent" for n in (nodes.values() if isinstance(nodes, dict) else nodes) if isinstance(n, dict)))
    context = {"mode": mode_id, "seed_state": digest(state), "implementation": hashlib.sha256(source.read_bytes()).hexdigest(), "dependencies": implementations, "routing": route_context,
               "inputs": inputs, "contract": digest({k: v for k, v in contract.items() if k != "termination"}),
               "settings": digest(evaluation_fields),
               # How the runtime treats a crashed agent step: evidence from before a change
               # to it is refused on resume rather than mixed in (`node_retry.SEMANTICS`).
               "runtime_semantics": node_retry.SEMANTICS,
               # How a gold-feedback train evaluation scores an item (`feedback.SCORING`).
               "train_feedback_scoring": feedback.SCORING}
    return {"schema_version": SCHEMA_VERSION, "profile": {"name": name, "version": profile.get("version")} if name else None,
            # What the launch changed on top of the saved profile, as given.
            "overrides": dict(overrides or {}) if name else None,
            "mode": mode_id, "settings": settings, "contract": contract,
            "worker_configuration": routing,
            "evaluation_context": context, "context_hash": digest(context)}


def refresh(project: Path, mode_id: str, settings: dict[str, Any], previous: dict[str, Any], *,
            model_client: Any = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Recheck source/input identity without relying on a still-existing recipe.

    ``overrides`` are the flags given on resume; they join the recorded overrides."""
    recipe = {"settings": {}, "contract": previous.get("contract") or {},
              "version": (previous.get("contract") or {}).get("version", 1)}
    result = resolve(project, mode_id, overrides=settings, recipe=recipe, validate_settings=False, model_client=model_client)
    result["profile"] = previous.get("profile")
    result["overrides"] = ({**(previous.get("overrides") or {}), **overrides}
                           if overrides else previous.get("overrides"))
    result["worker_configuration"] = previous.get("worker_configuration")
    return result


def runtime_identity(settings: dict[str, Any], project: Path, *, uses_models: bool, model_client: Any = None) -> dict[str, Any]:
    """Read nonsecret effective configuration; this is not authentication evidence."""
    if not uses_models:
        return {"status": "no_model_required_by_current_graph_or_optimizer"}
    from refactory_dsh.model import DshModelClient
    model = model_client if callable(getattr(model_client, "route", None)) and callable(getattr(model_client, "readiness", None)) else DshModelClient(routes_resolved=True, **{key: settings[key] for key in
        ("worker_backend", "provider", "model", "effort", "permission_mode", "role_routes", "node_routes")
        }, setting_sources=settings.get("setting_sources") or "",
        claude_executable=settings.get("claude_executable") or "")
    # The route is the one the client holds: a flag, a route map or the one stored
    # choice. A provider or model a readiness probe reports is never taken into it —
    # that was the profile default, the source a run must not use (dm-258).
    route = model.route()
    resolved = bool(route.get("model")) and (route["worker_backend"] != "dsh" or bool(route.get("provider")))
    context = model.context() if callable(getattr(model, "context", None)) else {}
    # Runtime/credential-store location can change a default route or executable.
    # Keep this nonsecret context, but never bind evidence to a per-run ledger path.
    context = {key: context[key] for key in ("dsh_home", "runtime_root", "dsh_cli", "python_bin", "timeout_s", "attempts", "backoff_s",
                                     "retry_window_s") if key in context}
    return {"status": "configured_unverified" if resolved else "runtime_defaults_unresolved", "route": route,
            "client_context": context}


#: ``--help`` text for the settings that have it.
SETTING_HELP = {
    "claude_executable": "claude_code workers only: the Claude Code executable they run, an "
                         "absolute path (default: the one bundled with the Agent SDK)",
    "parent_picker": "pair a parent picker (archive, evolutionary, islands, hill_climb, "
                     "map_elites, pareto, or one a package contributes) with --optimizer: "
                     "the picker chooses the candidate each step edits, the optimizer "
                     "writes the edits; pareto keeps GEPA's per-item frontier of val "
                     "(with selection pool, its default) and draws parents weighted by "
                     "the val items each is best on (default: none)",
    "selection": "with val items (the validation gate): checkpoint applies every change "
                 "whose graph is not broken, scores each applied one on val once and picks "
                 "the best of them; pool keeps the --pool-size best candidates on validation "
                 "as parents, the incumbent (the winner) changing only on a strictly higher "
                 "val score; single is SkillOpt's line, the incumbent the only parent; "
                 "paired re-scores the incumbent each round and accepts a candidate only "
                 "when a one-sided paired test (McNemar or sign-flip permutation) on "
                 "same-round per-item val scores beats the incumbent at --paired-alpha, "
                 "with Holm-Bonferroni correction across siblings (default: checkpoint "
                 "for the default loop with a single-parent optimizer, pool otherwise)",
    "paired_alpha": "with --selection paired: the family-wise error rate for the paired "
                    "test, after Holm-Bonferroni correction (default: 0.10)",
    "pool_size": "with --selection pool: how many candidates the pool keeps by val score, "
                 "ties at the edge kept (default: 8)",
    "run_ledger": "1 (default) shows the model proposer every candidate of the run with "
                  "what its edits did, train fixed/broken counts and the gate's word; 0 off",
    "lessons": "1 (default) runs the memory pass: once per epoch from epoch 2 one "
               "optimizer-model call compares the previous and current candidate on 20 "
               "train items and writes the memory note every analyst, merge and proposal "
               "call reads (SkillOpt's meta skill); 0 off",
    "step_review": "1 (default) reviews each step the last round added (train counts and one "
                   "optimizer-model call per step) and shows the verdicts; 0 off",
    "structure_guidance": "1 adds what makes a new step pay off to the request's "
                          "'How nodes compose' (default: 0, off)",
    "analysts": "1 runs SkillOpt's per-round analysis before each model proposal: failure "
                "and success analysts over the edited candidate's train items in full, one "
                "optimizer-model call per batch, merged into one ranked list of findings "
                "that replaces the readers' summaries (default: 0, off)",
    "analyst_group_size": "with --analysts 1: train items per analyst call (default: 8, "
                          "SkillOpt's)",
    "analyst_merge_batch_size": "with --analysts 1: finding lists per merge call (default: "
                                "8, SkillOpt's; at least 2)",
    "analyst_max_batches": "with --analysts 1: the most analyst calls per round, failure "
                           "batches first (default: 0, no limit, as SkillOpt)",
    "integrity_judge": "on (default), off, flag or a JSON object: one optimizer-model call per "
                       "proposal asks whether its benefit depends on how the data, grader "
                       "or environment happen to be built. on (or veto): an exploit or "
                       "suspect verdict about what the change adds is refused before "
                       "evaluation (E-integrity) in every category by default (an "
                       "inherited finding, a judge error or a salvaged reply never is); "
                       "flag (or warn): verdicts are only shown. "
                       "'{\"mode\": \"on\", \"policy\": {\"answer_leak\": \"off\", "
                       "\"train_overfit\": \"warn\"}}' sets categories one by one (off, "
                       "warn, veto); a bare value covers every category the object does "
                       "not name and overrides a Task's integrity_policy; a Task's "
                       "integrity_allowances still turn their categories off",
    "portfolio": "prompt+pipeline: each round asks the model proposer for one "
                 "prompt/knob-level and one pipeline-level candidate and evaluates both, "
                 "gated in that order (default: off)",
    "max_cost_usd": "US dollars the run may spend at list prices (refactory_dsh/prices.py), "
                    "checked where max_tokens is; under it a route with no price is "
                    "refused before it spends (default: unset, nothing is priced)",
    "validation_reserve_usd": "US dollars of max_cost_usd the search leaves to the end-of-run "
                              "val/test scoring: at max_cost_usd less this no new model call "
                              "starts, calls already running finish on it, and the scoring may "
                              "spend the rest; size it for the scoring plus up to one task per "
                              "agent; less than max_cost_usd, and only with it (default: unset, "
                              "no reserve)",
    "proposal_ranker": "which ranker chooses among K drafts when --proposal-drafts > 1: "
                       "self (the proposer's own choice), judge (a separate judge compares "
                       "them two at a time against a rubric), or one a package contributes "
                       "(default: self)",
}


def add_arguments(parser: Any) -> None:
    """Every setting as a flag, for the console's ``start`` and ``profile-resolve``: the
    machine interface the Web panel and the CEO tool pass settings through. A person's
    command line, ``refactory optimize``, takes the short list instead
    (:func:`add_cli_arguments`)."""
    known = defaults()
    for key in known_settings():
        value = known.get(key)
        flag = "--" + ("preset" if key == "edit_preset" else key.replace("_", "-"))
        # provider_config travels in the project file and saved profile
        # snapshots, not as a command-line object.
        if key in ("knobs", "frozen", "allowed_ops", "role_routes", "node_routes", "provider_config", "strategy_options"):
            continue
        # A path given as ~/... is stored expanded: a route's executable is absolute.
        kind = os.path.expanduser if key == "claude_executable" else float if key in ("holdout", "max_elapsed_s", "max_cost_usd", "validation_reserve_s", "validation_reserve_usd") else int if isinstance(value, int) or key in ("max_tokens", "max_rollouts", "max_items_in_flight") else str
        parser.add_argument(flag, dest=key, type=kind, default=None, help=SETTING_HELP.get(key))
    parser.add_argument("--knob", action="append", default=None, metavar="NAME=VALUE")
    parser.add_argument("--frozen", action="append", default=None, metavar="KNOB")
    parser.add_argument("--allowed-ops", action="append", default=None, metavar="OP")
    parser.add_argument("--strategy-option", action="append", default=None, metavar="KEY=VALUE",
                        help="strategy-specific option as KEY=VALUE; may be repeated, and adds to "
                             "a profile's strategy_options")
    for key in ("role_routes", "node_routes"):
        parser.add_argument("--" + key.replace("_", "-"), type=json.loads, default=None)
    parser.add_argument("--profile", default="")
    parser.add_argument("--profile-version", type=int, default=None)


#: The settings ``refactory optimize`` (and ``python -m refactory_dsh.loop``, which it
#: forwards to) takes as flags, with their ``--help``. Every other setting is set in a
#: profile (``refactory profile-save --spec``, then ``--profile NAME``): a flag per
#: ``LoopConfig`` field made a command line of sixty options nobody could read. These are
#: the ones a person types to start or vary one search: the README's first search, the
#: per-run values lab launchers vary between seeds, and the model route.
CLI_SETTINGS: dict[str, str] = {
    "seed": "seed the search, and the seed every evaluation passes its Task (default: 0)",
    "epochs": "rounds of propose, validate, evaluate, select (default: 2)",
    "batch_size": "candidates proposed per epoch (default: 4)",
    "max_evaluations": "a hard ceiling on evaluated candidates (default: 64)",
    "optimizer": "how candidates are proposed: random, hill_climb, evolutionary, archive, "
                 "islands, map_elites, pareto, autoresearch or one a package contributes "
                 "(default: autoresearch)",
    "edit_preset": "which edits are allowed: broad, conservative or knob_only "
                   "(default: broad)",
    "evaluator": "which runtime scores a candidate: walker (fast) or dsh (the spine) "
                 "(default: walker)",
    "strategy": "which outer loop drives the search, e.g. default, gepa, skillopt or team "
                "(a team of agents researching, planning, building and reviewing a mode's "
                "text and code knobs; `refactory help` lists every strategy) "
                "(default: default)",
    "intent": "what the run is for, in your words; seeds the ledger the agents read",
    "seed_results": "seed results exported from an earlier run "
                    "(python -m refactory_dsh.seed_cache export)",
    "max_items_in_flight": "run-wide ceiling on items evaluated at once (default: the mode's "
                           "data_parallelism); the adaptive gate can only lower concurrency "
                           "below this value (on rate-limit/overloaded errors or per-item "
                           "latency rise), never raise it — set it to the most your backend "
                           "can hold and let the gate find the level",
    "provider": "the provider route for the run's model (default: the stored choice)",
    "model": "the model id for proposals and agent nodes (default: the stored choice)",
    "effort": "the workers' reasoning effort (default: the backend's)",
}

def _flag(key: str) -> str:
    return "--" + ("preset" if key == "edit_preset" else key.replace("_", "-"))


def removed_flag_message(flag: str, key: str, value: Any) -> str:
    """What a command line that gives a setting only a profile takes is told: the
    profile key, and a ``profile-save`` spec that sets it."""
    shown: Any = value
    if isinstance(value, str):
        try:
            shown = json.loads(value)
        except ValueError:
            shown = value
    if key in ("frozen", "allowed_ops") and not isinstance(shown, list):
        shown = [shown]
    if value is None:
        # A bare switch means "on"; a bare value-taking flag shows the default's form.
        default = defaults().get(key)
        shown = True if isinstance(default, bool) else default
    spec = json.dumps({"settings": {key: shown}}, default=str)
    return (f"{flag} is not a command-line flag; it is the profile setting {key!r}. Save it in "
            f"a profile and run with that: refactory profile-save --name NAME --spec '{spec}', "
            f"then --profile NAME (`refactory profile-resolve <mode> --profile NAME` shows "
            f"every setting the run would use)")


def add_cli_arguments(parser: Any) -> None:
    """The short command line of ``refactory optimize`` and ``python -m
    refactory_dsh.loop``: :data:`CLI_SETTINGS`, ``--knob``, ``--strategy-option``,
    ``--profile``, and where and how the run is driven. Any other setting's flag is
    refused with the profile key that sets it (:func:`removed_flag_message`)."""
    import argparse

    integers = ("seed", "epochs", "batch_size", "max_evaluations", "max_items_in_flight")
    for key, text in CLI_SETTINGS.items():
        parser.add_argument(_flag(key), dest=key, type=int if key in integers else str,
                            default=None, help=text)
    parser.add_argument("--knob", action="append", default=None, metavar="NAME=VALUE",
                        help="a starting value for one of the mode's knobs; may be repeated, "
                             "and adds to a profile's knobs")
    parser.add_argument("--strategy-option", action="append", default=None, metavar="KEY=VALUE",
                        help="strategy-specific option as KEY=VALUE; may be repeated, and adds to "
                             "a profile's strategy_options")
    parser.add_argument("--profile", default="", help="a saved profile: every setting this "
                        "command line does not give comes from it")
    parser.add_argument("--profile-version", type=int, default=None,
                        help="the profile's version (default: its latest)")
    parser.add_argument("--project", default=None,
                        help="the project root packages resolve against (default: the checkout)")
    parser.add_argument("--runs-root", default=None,
                        help="the run directory itself (default: .factory/loop)")
    parser.add_argument("--resume", action="store_true", help="continue the saved search in --runs-root")
    parser.add_argument("--verbose", action="store_true",
                        help="print every event, and each candidate's own run output, not only "
                             "the meaningful ones")

    def profile_only(key: str) -> type:
        class ProfileOnly(argparse.Action):
            def __call__(self, parser: Any, namespace: Any, values: Any, option_string: Any = None) -> None:
                # The message alone: the usage lists the flags it does take.
                parser.exit(2, f"{parser.prog}: error: "
                               f"{removed_flag_message(option_string or self.option_strings[0], key, values)}\n")
        return ProfileOnly

    # Hidden, and never set: giving one stops the parse with the profile key to use. The
    # loop's old ``--parts`` reaches ``--parts-manifest`` as argparse's abbreviation of it.
    removed = {_flag(key): key for key in known_settings() if key not in CLI_SETTINGS}
    for flag, key in removed.items():
        parser.add_argument(flag, action=profile_only(key), nargs="?", dest="_profile_only_" + key,
                            default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.epilog = ("Every other setting is set in a profile: refactory profile-save --name NAME "
                     "--spec '{\"settings\": {...}}', then --profile NAME. "
                     "See docs/optimization-profiles.md.")
